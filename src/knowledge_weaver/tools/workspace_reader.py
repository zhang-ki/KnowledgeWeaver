"""Read-only scoped workspace reader backing all extended Agent tools (PostgreSQL + in-memory)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from sqlalchemy import select

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.evolution.models import (
    GitHubRepoMetadata,
    SourceRevisionRecord,
    SourceSummary,
)
from knowledge_weaver.models import (
    Block,
    Chunk,
    Document,
    Entity,
    Evidence,
    QueryContext,
    Relation,
)
from knowledge_weaver.storage.database import Database
from knowledge_weaver.storage.schema import (
    ChunkRow,
    CorpusRow,
    DocumentRow,
    EntityRow,
    EvidenceRow,
    GenerationChunkRow,
    GenerationDocumentRow,
    GenerationEntityRow,
    GenerationEvidenceRow,
    GenerationRelationRow,
    GenerationRow,
    GenerationSourceRevisionRow,
    GenerationSourceVersionRow,
    GitHubSourceRow,
    RelationRow,
    SourceRevisionRow,
    SourceRow,
    SourceVersionDocumentRow,
    SourceVersionRow,
)


@dataclass(slots=True)
class DocumentBundle:
    """Normalized document with its chunks and evidence in a specific generation or revision."""

    source_id: str
    source_name: str
    source_kind: str
    document: Document
    chunks: list[Chunk] = field(default_factory=list)
    evidences: list[Evidence] = field(default_factory=list)
    revision_id: str | None = None
    commit_sha: str | None = None
    is_historical: bool = False


@dataclass(slots=True)
class RevisionSnapshotData:
    """Resolved documents, evidence, and relations belonging to one SourceRevision."""

    revision: SourceRevisionRecord
    source_name: str
    source_kind: str
    documents: list[DocumentBundle] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    is_historical: bool = False


@runtime_checkable
class WorkspaceReader(Protocol):
    """Scoped read-only facade for discovery, outline, read_context, grep, diff, and call graph."""

    async def list_sources(
        self,
        context: QueryContext,
        *,
        kind: str | None = None,
        status: str | None = None,
        origin_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[SourceSummary], int, str | None]: ...

    async def load_documents(
        self,
        context: QueryContext,
        *,
        source_id: str | None = None,
        path: str | None = None,
        revision_id: str | None = None,
    ) -> list[DocumentBundle]: ...

    async def resolve_evidence_bundle(
        self,
        context: QueryContext,
        evidence_id: str,
    ) -> tuple[DocumentBundle, Chunk, Evidence] | None: ...

    async def list_revisions(
        self,
        context: QueryContext,
        *,
        source_id: str,
        branch: str | None = None,
        commit_prefix: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[str, list[SourceRevisionRecord]]: ...

    async def list_revisions_page(
        self,
        context: QueryContext,
        *,
        source_id: str,
        branch: str | None = None,
        commit_prefix: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[str, list[SourceRevisionRecord], int, str | None]: ...

    async def load_revision_snapshot(
        self,
        context: QueryContext,
        *,
        source_id: str,
        revision_id: str,
    ) -> RevisionSnapshotData: ...

    async def load_relations(
        self,
        context: QueryContext,
        *,
        source_id: str | None = None,
        revision_id: str | None = None,
    ) -> tuple[list[Entity], list[Relation], dict[str, Evidence], dict[str, DocumentBundle]]: ...


def _doc_from_row(row: DocumentRow) -> Document:
    blocks = [Block.model_validate(item) for item in (row.blocks or [])]
    return Document(
        id=row.id,
        source_id=row.source_id,
        relative_path=row.relative_path,
        raw_hash=row.raw_hash,
        parser_fingerprint=row.parser_fingerprint,
        normalized_text=row.normalized_text,
        blocks=blocks,
        warnings=list(row.warnings or []),
    )


def _match_path(candidate: str, wanted: str | None) -> bool:
    if not wanted:
        return True
    norm_cand = candidate.replace("\\", "/").casefold()
    norm_want = wanted.strip().replace("\\", "/").casefold()
    return norm_cand == norm_want or norm_cand.endswith(f"/{norm_want}") or norm_want in norm_cand


def _sort_chunks(chunks: list[Chunk]) -> list[Chunk]:
    return sorted(
        chunks,
        key=lambda c: (min((s.document_start for s in c.spans), default=0), c.is_leaf, c.id),
    )


def _sort_evidences(evidences: list[Evidence]) -> list[Evidence]:
    return sorted(evidences, key=lambda e: (e.chunk_id, e.start, e.id))


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def parse_revision_time_bound(
    value: datetime | str | None,
    *,
    end_of_day: bool = False,
    request_id: str | None = None,
) -> datetime | None:
    """Parse an ISO-8601 date or timestamp into a UTC datetime bound."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return _normalize_utc(value)
    cleaned = str(value).strip()
    if not cleaned:
        return None
    date_only = len(cleaned) == 10 and cleaned[4:5] == "-" and cleaned[7:8] == "-"
    iso_candidate = f"{cleaned[:-1]}+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        parsed = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise KnowledgeWeaverError(
            ErrorCode.INVALID_INPUT,
            f"Invalid ISO-8601 date/time filter '{cleaned}'. "
            "Use YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ.",
            request_id=request_id,
        ) from exc
    normalized = _normalize_utc(parsed)
    if date_only and end_of_day:
        return normalized.replace(hour=23, minute=59, second=59, microsecond=999999)
    return normalized


def _matches_time_bounds(
    imported_at: datetime,
    since_dt: datetime | None,
    until_dt: datetime | None,
) -> bool:
    ts = _normalize_utc(imported_at)
    if since_dt is not None and ts < since_dt:
        return False
    return not (until_dt is not None and ts > until_dt)


def _escape_like_prefix(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class PostgresWorkspaceReader:
    """PostgreSQL implementation of WorkspaceReader backed by SQLAlchemy async sessions."""

    def __init__(self, database: Database) -> None:
        self.database = database

    async def _resolve_source_id_for_revision(
        self,
        session: Any,
        context: QueryContext,
        revision_id: str,
    ) -> str:
        allowed_sources = set(context.source_ids) if context.source_ids is not None else None

        def _is_authorized_source(src: SourceRow | None) -> bool:
            if src is None or src.corpus_id != context.corpus_id or src.deleted_at is not None:
                return False
            return not (allowed_sources is not None and src.id not in allowed_sources)

        rev = await session.get(SourceRevisionRow, revision_id)
        if rev is not None:
            src = await session.get(SourceRow, rev.source_id)
            if _is_authorized_source(src):
                return str(rev.source_id)
            raise KnowledgeWeaverError(
                ErrorCode.MISSING_REFERENCE,
                f"Revision '{revision_id}' is outside the authorized query scope.",
                request_id=context.request_id,
            )

        ver = await session.get(SourceVersionRow, revision_id)
        if ver is not None:
            src = await session.get(SourceRow, ver.source_id)
            if _is_authorized_source(src):
                return str(ver.source_id)
            raise KnowledgeWeaverError(
                ErrorCode.MISSING_REFERENCE,
                f"Revision '{revision_id}' is outside the authorized query scope.",
                request_id=context.request_id,
            )

        # Allow matching by commit_sha prefix scoped to authorized sources in this corpus.
        prefix_stmt = (
            select(SourceRevisionRow)
            .join(SourceRow, SourceRow.id == SourceRevisionRow.source_id)
            .where(
                SourceRow.corpus_id == context.corpus_id,
                SourceRow.deleted_at.is_(None),
                SourceRevisionRow.commit_sha.is_not(None),
                SourceRevisionRow.commit_sha.like(
                    f"{_escape_like_prefix(revision_id)}%", escape="\\"
                ),
            )
            .order_by(SourceRevisionRow.imported_at.desc(), SourceRevisionRow.id.desc())
        )
        if allowed_sources is not None:
            if not allowed_sources:
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    f"Revision '{revision_id}' does not exist.",
                    request_id=context.request_id,
                )
            prefix_stmt = prefix_stmt.where(SourceRow.id.in_(allowed_sources))
        matched = (await session.scalars(prefix_stmt)).first()
        if matched is not None:
            return str(matched.source_id)

        raise KnowledgeWeaverError(
            ErrorCode.MISSING_REFERENCE,
            f"Revision '{revision_id}' does not exist.",
            request_id=context.request_id,
        )

    async def list_sources(
        self,
        context: QueryContext,
        *,
        kind: str | None = None,
        status: str | None = None,
        origin_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[SourceSummary], int, str | None]:
        safe_offset = max(0, offset)
        safe_limit = max(1, limit)
        async with self.database.session() as session:
            corpus = await session.get(CorpusRow, context.corpus_id)
            active_gen_id = corpus.active_generation_id if corpus else context.generation_id
            stmt = select(SourceRow).where(SourceRow.corpus_id == context.corpus_id)
            if context.source_ids is not None:
                if not context.source_ids:
                    return [], 0, active_gen_id
                stmt = stmt.where(SourceRow.id.in_(context.source_ids))
            rows = (await session.scalars(stmt.order_by(SourceRow.created_at, SourceRow.id))).all()
            if not rows:
                return [], 0, active_gen_id

            source_ids = [r.id for r in rows]
            gh_rows = {
                r.source_id: r
                for r in (
                    await session.scalars(
                        select(GitHubSourceRow).where(GitHubSourceRow.source_id.in_(source_ids))
                    )
                ).all()
            }
            rev_rows = (
                await session.scalars(
                    select(SourceRevisionRow)
                    .where(SourceRevisionRow.source_id.in_(source_ids))
                    .order_by(SourceRevisionRow.imported_at.desc(), SourceRevisionRow.id.desc())
                )
            ).all()
            revs_by_source: dict[str, list[SourceRevisionRow]] = {}
            for rev in rev_rows:
                revs_by_source.setdefault(rev.source_id, []).append(rev)

            ver_rows = (
                await session.scalars(
                    select(SourceVersionRow)
                    .where(SourceVersionRow.source_id.in_(source_ids))
                    .order_by(SourceVersionRow.id)
                )
            ).all()
            vers_by_source: dict[str, list[SourceVersionRow]] = {}
            for ver in ver_rows:
                vers_by_source.setdefault(ver.source_id, []).append(ver)

            active_doc_counts: dict[str, int] = {}
            indexed_sources: set[str] = set()
            active_ver_ids: set[str] = set()
            gen_to_check = active_gen_id or context.generation_id
            if gen_to_check:
                gen_doc_rows = (
                    await session.scalars(
                        select(DocumentRow)
                        .join(
                            GenerationDocumentRow,
                            GenerationDocumentRow.document_id == DocumentRow.id,
                        )
                        .where(
                            GenerationDocumentRow.generation_id == gen_to_check,
                            DocumentRow.source_id.in_(source_ids),
                        )
                    )
                ).all()
                for doc in gen_doc_rows:
                    indexed_sources.add(doc.source_id)
                    active_doc_counts[doc.source_id] = active_doc_counts.get(doc.source_id, 0) + 1
                active_ver_ids = set(
                    (
                        await session.scalars(
                            select(GenerationSourceVersionRow.source_version_id).where(
                                GenerationSourceVersionRow.generation_id == gen_to_check
                            )
                        )
                    ).all()
                )

            summaries: list[SourceSummary] = []
            for row in rows:
                gh = gh_rows.get(row.id)
                row_origin: Any = "github" if gh is not None else "local"
                if row.deleted_at is not None:
                    row_status: Any = "deleted"
                elif row.id in indexed_sources:
                    row_status = "indexed"
                else:
                    row_status = "pending"

                if kind and row.kind != kind:
                    continue
                if status and status != "all" and row_status != status:
                    continue
                if status is None and row_status == "deleted":
                    continue
                if origin_type and row_origin != origin_type:
                    continue

                source_revs = revs_by_source.get(row.id, [])
                latest_rev = source_revs[0] if source_revs else None
                source_vers = vers_by_source.get(row.id, [])
                latest_ver = next(
                    (v for v in source_vers if v.id in active_ver_ids),
                    source_vers[-1] if source_vers else None,
                )
                file_count = (
                    latest_rev.file_count
                    if latest_rev is not None
                    else (
                        len(latest_ver.files or [])
                        if latest_ver is not None
                        else active_doc_counts.get(row.id, 0)
                    )
                )
                gh_meta = (
                    GitHubRepoMetadata(
                        repo_url=gh.repo_url,
                        owner=gh.owner,
                        repo_name=gh.repo_name,
                        ref_kind=gh.ref_kind,
                        ref_name=gh.ref_name,
                        default_branch=gh.default_branch,
                        is_private=gh.is_private,
                        last_commit_sha=gh.last_commit_sha,
                        last_synced_at=gh.last_synced_at,
                    )
                    if gh is not None
                    else None
                )
                summaries.append(
                    SourceSummary(
                        source_id=row.id,
                        corpus_id=row.corpus_id,
                        display_name=row.display_name,
                        kind=row.kind,
                        origin_type=row_origin,
                        logical_uri=row.logical_uri,
                        index_status=row_status,
                        active_generation_id=gen_to_check if row_status == "indexed" else None,
                        document_count=active_doc_counts.get(row.id, 0),
                        file_count=file_count,
                        revision_count=len(source_revs) or len(source_vers),
                        latest_revision_id=latest_rev.id
                        if latest_rev
                        else (latest_ver.id if latest_ver else None),
                        latest_commit_sha=latest_rev.commit_sha
                        if latest_rev
                        else (gh.last_commit_sha if gh else None),
                        github=gh_meta,
                        created_at=row.created_at,
                    )
                )

            total = len(summaries)
            return summaries[safe_offset : safe_offset + safe_limit], total, active_gen_id

    async def load_documents(
        self,
        context: QueryContext,
        *,
        source_id: str | None = None,
        path: str | None = None,
        revision_id: str | None = None,
    ) -> list[DocumentBundle]:
        if revision_id is not None:
            resolved_source_id = source_id
            if resolved_source_id is None:
                async with self.database.session() as session:
                    resolved_source_id = await self._resolve_source_id_for_revision(
                        session, context, revision_id
                    )
            snap = await self.load_revision_snapshot(
                context, source_id=resolved_source_id, revision_id=revision_id
            )
            matched_snap = [
                replace(
                    b,
                    revision_id=b.revision_id or snap.revision.revision_id,
                    commit_sha=b.commit_sha or snap.revision.commit_sha,
                )
                for b in snap.documents
                if _match_path(b.document.relative_path, path)
            ]
            if not matched_snap and path and len(snap.documents) == 1:
                only_doc = snap.documents[0]
                if _match_path(only_doc.source_name, path):
                    matched_snap = [
                        replace(
                            only_doc,
                            revision_id=only_doc.revision_id or snap.revision.revision_id,
                            commit_sha=only_doc.commit_sha or snap.revision.commit_sha,
                        )
                    ]
            return matched_snap

        async with self.database.session() as session:
            allowed_sources = set(context.source_ids) if context.source_ids is not None else None
            if (
                source_id is not None
                and allowed_sources is not None
                and source_id not in allowed_sources
            ):
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    f"Source '{source_id}' is outside the authorized query scope.",
                    request_id=context.request_id,
                )

            doc_stmt = (
                select(DocumentRow)
                .join(GenerationDocumentRow, GenerationDocumentRow.document_id == DocumentRow.id)
                .where(GenerationDocumentRow.generation_id == context.generation_id)
            )
            if source_id is not None:
                doc_stmt = doc_stmt.where(DocumentRow.source_id == source_id)
            elif allowed_sources is not None:
                if not allowed_sources:
                    return []
                doc_stmt = doc_stmt.where(DocumentRow.source_id.in_(allowed_sources))
            all_doc_rows = (
                await session.scalars(doc_stmt.order_by(DocumentRow.relative_path, DocumentRow.id))
            ).all()
            if not all_doc_rows:
                return []

            all_src_ids = {d.source_id for d in all_doc_rows}
            src_map = {
                s.id: s
                for s in (
                    await session.scalars(
                        select(SourceRow).where(
                            SourceRow.id.in_(all_src_ids),
                            SourceRow.corpus_id == context.corpus_id,
                            SourceRow.deleted_at.is_(None),
                        )
                    )
                ).all()
            }
            doc_rows = [
                d
                for d in all_doc_rows
                if d.source_id in src_map and _match_path(d.relative_path, path)
            ]
            if not doc_rows and path:
                # When a single-file upload is stored under an internal staging name (e.g.
                # document.pdf for a non-ASCII PDF display_name like "计网笔记.pdf"), allow
                # matching by the authorized source's display_name.
                docs_per_source: dict[str, list[DocumentRow]] = {}
                for d in all_doc_rows:
                    if d.source_id in src_map:
                        docs_per_source.setdefault(d.source_id, []).append(d)
                doc_rows = [
                    docs[0]
                    for sid, docs in docs_per_source.items()
                    if len(docs) == 1 and _match_path(src_map[sid].display_name, path)
                ]
            if not doc_rows:
                return []
            doc_ids = [d.id for d in doc_rows]
            chunk_rows = (
                await session.scalars(
                    select(ChunkRow)
                    .join(GenerationChunkRow, GenerationChunkRow.chunk_id == ChunkRow.id)
                    .where(
                        GenerationChunkRow.generation_id == context.generation_id,
                        ChunkRow.document_id.in_(doc_ids),
                    )
                )
            ).all()
            chunks_by_doc: dict[str, list[Chunk]] = {}
            chunk_ids: list[str] = []
            for cr in chunk_rows:
                c = Chunk.model_validate(cr.payload)
                chunks_by_doc.setdefault(cr.document_id, []).append(c)
                chunk_ids.append(cr.id)

            ev_rows = (
                (
                    await session.scalars(
                        select(EvidenceRow)
                        .join(
                            GenerationEvidenceRow,
                            GenerationEvidenceRow.evidence_id == EvidenceRow.id,
                        )
                        .where(
                            GenerationEvidenceRow.generation_id == context.generation_id,
                            EvidenceRow.chunk_id.in_(chunk_ids),
                        )
                    )
                ).all()
                if chunk_ids
                else []
            )
            chunk_to_doc = {cr.id: cr.document_id for cr in chunk_rows}
            evs_by_doc: dict[str, list[Evidence]] = {}
            for er in ev_rows:
                doc_id = chunk_to_doc.get(er.chunk_id)
                if doc_id:
                    evs_by_doc.setdefault(doc_id, []).append(Evidence.model_validate(er.payload))

            bundles: list[DocumentBundle] = []
            for drow in doc_rows:
                src = src_map.get(drow.source_id)
                if src is None:
                    continue
                doc = _doc_from_row(drow)
                bundles.append(
                    DocumentBundle(
                        source_id=src.id,
                        source_name=src.display_name,
                        source_kind=src.kind,
                        document=doc,
                        chunks=_sort_chunks(chunks_by_doc.get(doc.id, [])),
                        evidences=_sort_evidences(evs_by_doc.get(doc.id, [])),
                        is_historical=False,
                    )
                )
            return bundles

    async def resolve_evidence_bundle(
        self,
        context: QueryContext,
        evidence_id: str,
    ) -> tuple[DocumentBundle, Chunk, Evidence] | None:
        async with self.database.session() as session:
            ev_row = await session.get(EvidenceRow, evidence_id)
            if ev_row is None:
                return None
            chunk_row = await session.get(ChunkRow, ev_row.chunk_id)
            if chunk_row is None:
                return None
            doc_row = await session.get(DocumentRow, chunk_row.document_id)
            if doc_row is None:
                return None
            src_row = await session.get(SourceRow, doc_row.source_id)
            if (
                src_row is None
                or src_row.corpus_id != context.corpus_id
                or src_row.deleted_at is not None
            ):
                return None
            if context.source_ids is not None and src_row.id not in set(context.source_ids):
                return None
            # Verify evidence belongs to active/corpus generation or persisted source version.
            gen_ev = (
                await session.get(GenerationEvidenceRow, (context.generation_id, evidence_id))
                if context.generation_id
                else None
            )
            is_historical = gen_ev is None
            if is_historical:
                in_corpus = (
                    await session.scalars(
                        select(GenerationEvidenceRow.generation_id)
                        .join(
                            GenerationRow, GenerationRow.id == GenerationEvidenceRow.generation_id
                        )
                        .where(
                            GenerationEvidenceRow.evidence_id == evidence_id,
                            GenerationRow.corpus_id == context.corpus_id,
                        )
                    )
                ).first()
                if in_corpus is None:
                    in_source_ver = (
                        await session.scalars(
                            select(SourceVersionDocumentRow.source_version_id)
                            .join(
                                SourceVersionRow,
                                SourceVersionRow.id == SourceVersionDocumentRow.source_version_id,
                            )
                            .where(
                                SourceVersionDocumentRow.document_id == doc_row.id,
                                SourceVersionRow.source_id == src_row.id,
                            )
                        )
                    ).first()
                    if in_source_ver is None:
                        return None

            rev_candidates = (
                await session.scalars(
                    select(SourceRevisionRow)
                    .join(
                        SourceVersionDocumentRow,
                        SourceVersionDocumentRow.source_version_id
                        == SourceRevisionRow.source_version_id,
                    )
                    .where(
                        SourceVersionDocumentRow.document_id == doc_row.id,
                        SourceRevisionRow.source_id == src_row.id,
                    )
                    .order_by(SourceRevisionRow.imported_at.desc(), SourceRevisionRow.id.desc())
                )
            ).all()
            matched_rev = rev_candidates[0] if rev_candidates else None
            if not is_historical and context.generation_id and len(rev_candidates) > 1:
                gen_rev_ids = set(
                    (
                        await session.scalars(
                            select(GenerationSourceRevisionRow.revision_id).where(
                                GenerationSourceRevisionRow.generation_id == context.generation_id
                            )
                        )
                    ).all()
                )
                matched_rev = next(
                    (r for r in rev_candidates if r.id in gen_rev_ids),
                    matched_rev,
                )

            all_chunks = _sort_chunks(
                [
                    Chunk.model_validate(r.payload)
                    for r in (
                        await session.scalars(
                            select(ChunkRow).where(ChunkRow.document_id == doc_row.id)
                        )
                    ).all()
                ]
            )
            cids = [c.id for c in all_chunks]
            all_evs = (
                _sort_evidences(
                    [
                        Evidence.model_validate(r.payload)
                        for r in (
                            await session.scalars(
                                select(EvidenceRow).where(EvidenceRow.chunk_id.in_(cids))
                            )
                        ).all()
                    ]
                )
                if cids
                else []
            )
            bundle = DocumentBundle(
                source_id=src_row.id,
                source_name=src_row.display_name,
                source_kind=src_row.kind,
                document=_doc_from_row(doc_row),
                chunks=all_chunks,
                evidences=all_evs,
                revision_id=matched_rev.id if matched_rev is not None else None,
                commit_sha=matched_rev.commit_sha if matched_rev is not None else None,
                is_historical=is_historical,
            )
            return (
                bundle,
                Chunk.model_validate(chunk_row.payload),
                Evidence.model_validate(ev_row.payload),
            )

    async def list_revisions(
        self,
        context: QueryContext,
        *,
        source_id: str,
        branch: str | None = None,
        commit_prefix: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[str, list[SourceRevisionRecord]]:
        source_name, page, _total, _current = await self.list_revisions_page(
            context,
            source_id=source_id,
            branch=branch,
            commit_prefix=commit_prefix,
            since=since,
            until=until,
            offset=offset,
            limit=limit,
        )
        return source_name, page

    async def list_revisions_page(
        self,
        context: QueryContext,
        *,
        source_id: str,
        branch: str | None = None,
        commit_prefix: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[str, list[SourceRevisionRecord], int, str | None]:
        safe_offset = max(0, offset)
        safe_limit = max(1, limit)
        since_dt = parse_revision_time_bound(since, end_of_day=False, request_id=context.request_id)
        until_dt = parse_revision_time_bound(until, end_of_day=True, request_id=context.request_id)
        if since_dt is not None and until_dt is not None and since_dt > until_dt:
            raise KnowledgeWeaverError(
                ErrorCode.INVALID_INPUT,
                "Revision filter 'since' must not be later than 'until'.",
                request_id=context.request_id,
            )
        async with self.database.session() as session:
            src = await session.get(SourceRow, source_id)
            if src is None or src.corpus_id != context.corpus_id or src.deleted_at is not None:
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    f"Source '{source_id}' does not exist in this corpus.",
                    request_id=context.request_id,
                )
            if context.source_ids is not None and source_id not in set(context.source_ids):
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    f"Source '{source_id}' is outside the authorized query scope.",
                    request_id=context.request_id,
                )

            corpus = await session.get(CorpusRow, context.corpus_id)
            active_gen_id = corpus.active_generation_id if corpus else context.generation_id

            rev_rows = (
                await session.scalars(
                    select(SourceRevisionRow)
                    .where(SourceRevisionRow.source_id == source_id)
                    .order_by(SourceRevisionRow.imported_at.desc(), SourceRevisionRow.id.desc())
                )
            ).all()

            records: list[SourceRevisionRecord] = []
            current_rev_id: str | None = None
            if rev_rows:
                rev_ids = [r.id for r in rev_rows]
                link_rows = (
                    await session.execute(
                        select(
                            GenerationSourceRevisionRow.revision_id,
                            GenerationSourceRevisionRow.generation_id,
                        )
                        .join(
                            GenerationRow,
                            GenerationRow.id == GenerationSourceRevisionRow.generation_id,
                        )
                        .where(GenerationSourceRevisionRow.revision_id.in_(rev_ids))
                        .order_by(GenerationRow.created_at, GenerationRow.id)
                    )
                ).all()
                gens_by_rev: dict[str, list[str]] = {}
                for r_id, g_id in link_rows:
                    gens_by_rev.setdefault(str(r_id), []).append(str(g_id))

                current_rev_id = (
                    next(
                        (r.id for r in rev_rows if active_gen_id in gens_by_rev.get(r.id, [])),
                        rev_rows[0].id,
                    )
                    if active_gen_id
                    else rev_rows[0].id
                )

                for row in rev_rows:
                    if branch and row.branch != branch:
                        continue
                    if commit_prefix and not (row.commit_sha or "").startswith(commit_prefix):
                        continue
                    if not _matches_time_bounds(row.imported_at, since_dt, until_dt):
                        continue
                    gen_ids = gens_by_rev.get(row.id, [])
                    records.append(
                        SourceRevisionRecord(
                            revision_id=row.id,
                            source_id=row.source_id,
                            source_version_id=row.source_version_id,
                            origin_type=row.origin_type,
                            commit_sha=row.commit_sha,
                            tree_sha=row.tree_sha,
                            branch=row.branch,
                            tag=row.tag,
                            parent_commit=row.parent_commit,
                            parent_revision_id=row.parent_revision_id,
                            manifest_hash=row.manifest_hash,
                            imported_at=row.imported_at,
                            revision_status=row.revision_status,
                            file_count=row.file_count,
                            is_current=(row.id == current_rev_id),
                            generation_ids=gen_ids,
                            metadata=dict(row.metadata_json or {}),
                        )
                    )
            else:
                # Backward-compatible projection from legacy SourceVersionRow entries.
                ver_rows = (
                    await session.scalars(
                        select(SourceVersionRow)
                        .where(SourceVersionRow.source_id == source_id)
                        .order_by(SourceVersionRow.id)
                    )
                ).all()
                ver_ids = [v.id for v in ver_rows]
                ver_link_rows = (
                    (
                        await session.execute(
                            select(
                                GenerationSourceVersionRow.source_version_id,
                                GenerationSourceVersionRow.generation_id,
                            )
                            .join(
                                GenerationRow,
                                GenerationRow.id == GenerationSourceVersionRow.generation_id,
                            )
                            .where(GenerationSourceVersionRow.source_version_id.in_(ver_ids))
                            .order_by(GenerationRow.created_at, GenerationRow.id)
                        )
                    ).all()
                    if ver_ids
                    else []
                )
                gens_by_ver: dict[str, list[str]] = {}
                for sv_id, g_id in ver_link_rows:
                    gens_by_ver.setdefault(str(sv_id), []).append(str(g_id))
                ordered_vers = list(reversed(ver_rows))
                current_ver_id = (
                    next(
                        (v.id for v in ordered_vers if active_gen_id in gens_by_ver.get(v.id, [])),
                        ordered_vers[0].id if ordered_vers else None,
                    )
                    if active_gen_id
                    else (ordered_vers[0].id if ordered_vers else None)
                )
                current_rev_id = current_ver_id
                for ver in ordered_vers:
                    if commit_prefix and not (ver.revision or "").startswith(commit_prefix):
                        continue
                    if not _matches_time_bounds(src.created_at, since_dt, until_dt):
                        continue
                    gen_ids = gens_by_ver.get(ver.id, [])
                    records.append(
                        SourceRevisionRecord(
                            revision_id=ver.id,
                            source_id=ver.source_id,
                            source_version_id=ver.id,
                            origin_type="local",
                            commit_sha=ver.revision,
                            manifest_hash=ver.manifest_hash,
                            imported_at=src.created_at,
                            revision_status="ready",
                            file_count=len(ver.files or []),
                            is_current=(ver.id == current_ver_id),
                            generation_ids=gen_ids,
                        )
                    )
            total = len(records)
            page = records[safe_offset : safe_offset + safe_limit]
            return src.display_name, page, total, current_rev_id

    async def load_revision_snapshot(
        self,
        context: QueryContext,
        *,
        source_id: str,
        revision_id: str,
    ) -> RevisionSnapshotData:
        async with self.database.session() as session:
            src = await session.get(SourceRow, source_id)
            if src is None or src.corpus_id != context.corpus_id or src.deleted_at is not None:
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    f"Source '{source_id}' does not exist in this corpus.",
                    request_id=context.request_id,
                )
            if context.source_ids is not None and source_id not in set(context.source_ids):
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    f"Source '{source_id}' is outside the authorized query scope.",
                    request_id=context.request_id,
                )

            corpus = await session.get(CorpusRow, context.corpus_id)
            active_gen_id = corpus.active_generation_id if corpus else context.generation_id

            # Direct DB lookup avoids any truncation cap on long revision histories.
            rev_row = await session.get(SourceRevisionRow, revision_id)
            if rev_row is not None and rev_row.source_id != source_id:
                rev_row = None
            if rev_row is None:
                rev_row = (
                    await session.scalars(
                        select(SourceRevisionRow)
                        .where(
                            SourceRevisionRow.source_id == source_id,
                            SourceRevisionRow.commit_sha.is_not(None),
                            SourceRevisionRow.commit_sha.like(
                                f"{_escape_like_prefix(revision_id)}%", escape="\\"
                            ),
                        )
                        .order_by(SourceRevisionRow.imported_at.desc(), SourceRevisionRow.id.desc())
                    )
                ).first()

            target: SourceRevisionRecord | None = None
            if rev_row is not None:
                gen_ids = [
                    str(gid)
                    for gid in (
                        await session.scalars(
                            select(GenerationSourceRevisionRow.generation_id)
                            .join(
                                GenerationRow,
                                GenerationRow.id == GenerationSourceRevisionRow.generation_id,
                            )
                            .where(GenerationSourceRevisionRow.revision_id == rev_row.id)
                            .order_by(GenerationRow.created_at, GenerationRow.id)
                        )
                    ).all()
                ]
                target = SourceRevisionRecord(
                    revision_id=rev_row.id,
                    source_id=rev_row.source_id,
                    source_version_id=rev_row.source_version_id,
                    origin_type=rev_row.origin_type,
                    commit_sha=rev_row.commit_sha,
                    tree_sha=rev_row.tree_sha,
                    branch=rev_row.branch,
                    tag=rev_row.tag,
                    parent_commit=rev_row.parent_commit,
                    parent_revision_id=rev_row.parent_revision_id,
                    manifest_hash=rev_row.manifest_hash,
                    imported_at=rev_row.imported_at,
                    revision_status=rev_row.revision_status,
                    file_count=rev_row.file_count,
                    is_current=(active_gen_id in gen_ids if active_gen_id else False),
                    generation_ids=gen_ids,
                    metadata=dict(rev_row.metadata_json or {}),
                )
            else:
                ver_row = await session.get(SourceVersionRow, revision_id)
                if ver_row is not None and ver_row.source_id != source_id:
                    ver_row = None
                if ver_row is None:
                    ver_row = (
                        await session.scalars(
                            select(SourceVersionRow).where(
                                SourceVersionRow.source_id == source_id,
                                SourceVersionRow.revision.is_not(None),
                                SourceVersionRow.revision.like(
                                    f"{_escape_like_prefix(revision_id)}%", escape="\\"
                                ),
                            )
                        )
                    ).first()
                if ver_row is not None:
                    ver_gen_ids = [
                        str(gid)
                        for gid in (
                            await session.scalars(
                                select(GenerationSourceVersionRow.generation_id)
                                .join(
                                    GenerationRow,
                                    GenerationRow.id == GenerationSourceVersionRow.generation_id,
                                )
                                .where(GenerationSourceVersionRow.source_version_id == ver_row.id)
                                .order_by(GenerationRow.created_at, GenerationRow.id)
                            )
                        ).all()
                    ]
                    target = SourceRevisionRecord(
                        revision_id=ver_row.id,
                        source_id=ver_row.source_id,
                        source_version_id=ver_row.id,
                        origin_type="local",
                        commit_sha=ver_row.revision,
                        manifest_hash=ver_row.manifest_hash,
                        imported_at=src.created_at,
                        revision_status="ready",
                        file_count=len(ver_row.files or []),
                        is_current=(active_gen_id in ver_gen_ids if active_gen_id else False),
                        generation_ids=ver_gen_ids,
                    )

            if target is None:
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    f"Revision '{revision_id}' not found for source '{source_id}'.",
                    request_id=context.request_id,
                )

            sv_id = target.source_version_id or target.revision_id
            doc_ids = list(
                (
                    await session.scalars(
                        select(SourceVersionDocumentRow.document_id).where(
                            SourceVersionDocumentRow.source_version_id == sv_id
                        )
                    )
                ).all()
            )
            if not doc_ids and target.generation_ids:
                doc_ids = list(
                    (
                        await session.scalars(
                            select(GenerationDocumentRow.document_id)
                            .join(DocumentRow, DocumentRow.id == GenerationDocumentRow.document_id)
                            .where(
                                GenerationDocumentRow.generation_id == target.generation_ids[-1],
                                DocumentRow.source_id == source_id,
                            )
                        )
                    ).all()
                )
            doc_rows = (
                (
                    await session.scalars(
                        select(DocumentRow)
                        .where(DocumentRow.id.in_(doc_ids))
                        .order_by(DocumentRow.relative_path, DocumentRow.id)
                    )
                ).all()
                if doc_ids
                else []
            )
            chunk_rows = (
                (
                    await session.scalars(select(ChunkRow).where(ChunkRow.document_id.in_(doc_ids)))
                ).all()
                if doc_ids
                else []
            )
            chunks_by_doc: dict[str, list[Chunk]] = {}
            chunk_to_doc: dict[str, str] = {}
            for cr in chunk_rows:
                chunks_by_doc.setdefault(cr.document_id, []).append(
                    Chunk.model_validate(cr.payload)
                )
                chunk_to_doc[cr.id] = cr.document_id
            ev_rows = (
                (
                    await session.scalars(
                        select(EvidenceRow).where(EvidenceRow.chunk_id.in_(list(chunk_to_doc)))
                    )
                ).all()
                if chunk_to_doc
                else []
            )
            evs_by_doc: dict[str, list[Evidence]] = {}
            for er in ev_rows:
                did = chunk_to_doc.get(er.chunk_id)
                if did:
                    evs_by_doc.setdefault(did, []).append(Evidence.model_validate(er.payload))

            is_historical = context.generation_id not in target.generation_ids
            bundles = [
                DocumentBundle(
                    source_id=source_id,
                    source_name=src.display_name,
                    source_kind=src.kind,
                    document=_doc_from_row(dr),
                    chunks=_sort_chunks(chunks_by_doc.get(dr.id, [])),
                    evidences=_sort_evidences(evs_by_doc.get(dr.id, [])),
                    revision_id=target.revision_id,
                    commit_sha=target.commit_sha,
                    is_historical=is_historical,
                )
                for dr in doc_rows
            ]

            snapshot_ev_ids = {e.id for b in bundles for e in b.evidences}
            entities: list[Entity] = []
            relations: list[Relation] = []
            if target.generation_ids:
                gen_id = target.generation_ids[-1]
                ent_rows = (
                    await session.scalars(
                        select(EntityRow)
                        .join(GenerationEntityRow, GenerationEntityRow.entity_id == EntityRow.id)
                        .where(GenerationEntityRow.generation_id == gen_id)
                    )
                ).all()
                rel_rows = (
                    await session.scalars(
                        select(RelationRow)
                        .join(
                            GenerationRelationRow,
                            GenerationRelationRow.relation_id == RelationRow.id,
                        )
                        .where(GenerationRelationRow.generation_id == gen_id)
                    )
                ).all()
                entities = [Entity.model_validate(e.payload) for e in ent_rows]
                for r in rel_rows:
                    rel_model = Relation.model_validate(r.payload)
                    if any(eid in snapshot_ev_ids for eid in rel_model.evidence_ids):
                        relations.append(rel_model)

            return RevisionSnapshotData(
                revision=target,
                source_name=src.display_name,
                source_kind=src.kind,
                documents=bundles,
                entities=entities,
                relations=relations,
                is_historical=is_historical,
            )

    async def load_relations(
        self,
        context: QueryContext,
        *,
        source_id: str | None = None,
        revision_id: str | None = None,
    ) -> tuple[list[Entity], list[Relation], dict[str, Evidence], dict[str, DocumentBundle]]:
        if revision_id is not None:
            resolved_source_id = source_id
            if resolved_source_id is None:
                async with self.database.session() as session:
                    resolved_source_id = await self._resolve_source_id_for_revision(
                        session, context, revision_id
                    )
            snap = await self.load_revision_snapshot(
                context, source_id=resolved_source_id, revision_id=revision_id
            )
            ev_map = {e.id: e for b in snap.documents for e in b.evidences}
            bundle_map = {b.document.id: b for b in snap.documents}
            return snap.entities, snap.relations, ev_map, bundle_map

        bundles = await self.load_documents(context, source_id=source_id)
        ev_map = {e.id: e for b in bundles for e in b.evidences}
        bundle_map = {b.document.id: b for b in bundles}
        async with self.database.session() as session:
            ent_rows = (
                await session.scalars(
                    select(EntityRow)
                    .join(GenerationEntityRow, GenerationEntityRow.entity_id == EntityRow.id)
                    .where(GenerationEntityRow.generation_id == context.generation_id)
                )
            ).all()
            rel_rows = (
                await session.scalars(
                    select(RelationRow)
                    .join(
                        GenerationRelationRow, GenerationRelationRow.relation_id == RelationRow.id
                    )
                    .where(GenerationRelationRow.generation_id == context.generation_id)
                )
            ).all()
            entities = [Entity.model_validate(e.payload) for e in ent_rows]
            relations: list[Relation] = []
            for r in rel_rows:
                rel_model = Relation.model_validate(r.payload)
                if any(eid in ev_map for eid in rel_model.evidence_ids):
                    relations.append(rel_model)
            return entities, relations, ev_map, bundle_map


class InMemoryWorkspaceReader:
    """In-memory WorkspaceReader for deterministic offline unit & end-to-end scenario tests."""

    def __init__(
        self,
        *,
        corpus_id: str,
        active_generation_id: str | None = None,
        sources: list[SourceSummary] | None = None,
        documents: list[DocumentBundle] | None = None,
        revisions: dict[str, list[SourceRevisionRecord]] | None = None,
        revision_snapshots: dict[tuple[str, str], RevisionSnapshotData] | None = None,
        entities: list[Entity] | None = None,
        relations: list[Relation] | None = None,
    ) -> None:
        self.corpus_id = corpus_id
        self.active_generation_id = active_generation_id
        self.sources: list[SourceSummary] = list(sources or [])
        self.documents: list[DocumentBundle] = list(documents or [])
        self.revisions: dict[str, list[SourceRevisionRecord]] = dict(revisions or {})
        self.revision_snapshots: dict[tuple[str, str], RevisionSnapshotData] = dict(
            revision_snapshots or {}
        )
        self.entities: list[Entity] = list(entities or [])
        self.relations: list[Relation] = list(relations or [])

    def _allowed(self, context: QueryContext, source_id: str) -> bool:
        if context.corpus_id != self.corpus_id:
            return False
        if context.source_ids is None:
            return True
        return source_id in set(context.source_ids)

    def _is_deleted(self, source_id: str) -> bool:
        return any(s.source_id == source_id and s.index_status == "deleted" for s in self.sources)

    def _allowed_active(self, context: QueryContext, source_id: str) -> bool:
        return self._allowed(context, source_id) and not self._is_deleted(source_id)

    def _resolve_source_id_for_revision(self, context: QueryContext, revision_id: str) -> str:
        for sid, rev_list in self.revisions.items():
            if not self._allowed_active(context, sid):
                continue
            if any(
                r.revision_id == revision_id
                or (r.commit_sha is not None and r.commit_sha.startswith(revision_id))
                for r in rev_list
            ):
                return sid
        for (sid, rid), snap in self.revision_snapshots.items():
            if not self._allowed_active(context, sid):
                continue
            if rid == revision_id or (
                snap.revision.commit_sha is not None
                and snap.revision.commit_sha.startswith(revision_id)
            ):
                return sid
        raise KnowledgeWeaverError(
            ErrorCode.MISSING_REFERENCE,
            f"Revision '{revision_id}' does not exist.",
            request_id=context.request_id,
        )

    async def list_sources(
        self,
        context: QueryContext,
        *,
        kind: str | None = None,
        status: str | None = None,
        origin_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[SourceSummary], int, str | None]:
        safe_offset = max(0, offset)
        safe_limit = max(1, limit)
        items: list[SourceSummary] = []
        for s in self.sources:
            if s.corpus_id != context.corpus_id:
                continue
            if not self._allowed(context, s.source_id):
                continue
            if kind and s.kind != kind:
                continue
            if status and status != "all" and s.index_status != status:
                continue
            if status is None and s.index_status == "deleted":
                continue
            if origin_type and s.origin_type != origin_type:
                continue
            items.append(s)
        return items[safe_offset : safe_offset + safe_limit], len(items), self.active_generation_id

    async def load_documents(
        self,
        context: QueryContext,
        *,
        source_id: str | None = None,
        path: str | None = None,
        revision_id: str | None = None,
    ) -> list[DocumentBundle]:
        if revision_id is not None:
            resolved_sid = source_id or self._resolve_source_id_for_revision(context, revision_id)
            snap = await self.load_revision_snapshot(
                context, source_id=resolved_sid, revision_id=revision_id
            )
            matched_snap = [
                replace(
                    b,
                    revision_id=b.revision_id or snap.revision.revision_id,
                    commit_sha=b.commit_sha or snap.revision.commit_sha,
                )
                for b in snap.documents
                if _match_path(b.document.relative_path, path)
            ]
            if not matched_snap and path and len(snap.documents) == 1:
                only_doc = snap.documents[0]
                if _match_path(only_doc.source_name, path):
                    matched_snap = [
                        replace(
                            only_doc,
                            revision_id=only_doc.revision_id or snap.revision.revision_id,
                            commit_sha=only_doc.commit_sha or snap.revision.commit_sha,
                        )
                    ]
            return matched_snap

        if source_id is not None and not self._allowed(context, source_id):
            raise KnowledgeWeaverError(
                ErrorCode.MISSING_REFERENCE,
                f"Source '{source_id}' is outside the authorized query scope.",
                request_id=context.request_id,
            )
        if source_id is not None and self._is_deleted(source_id):
            return []
        out: list[DocumentBundle] = []
        for b in self.documents:
            if not self._allowed_active(context, b.source_id):
                continue
            if source_id is not None and b.source_id != source_id:
                continue
            if not _match_path(b.document.relative_path, path):
                continue
            out.append(b)
        return out

    async def resolve_evidence_bundle(
        self,
        context: QueryContext,
        evidence_id: str,
    ) -> tuple[DocumentBundle, Chunk, Evidence] | None:
        all_bundles: list[DocumentBundle] = list(self.documents)
        for snap in self.revision_snapshots.values():
            all_bundles.extend(snap.documents)
        for bundle in all_bundles:
            if not self._allowed_active(context, bundle.source_id):
                continue
            chunk_map = {c.id: c for c in bundle.chunks}
            for ev in bundle.evidences:
                if ev.id == evidence_id and ev.chunk_id in chunk_map:
                    return bundle, chunk_map[ev.chunk_id], ev
        return None

    async def list_revisions(
        self,
        context: QueryContext,
        *,
        source_id: str,
        branch: str | None = None,
        commit_prefix: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[str, list[SourceRevisionRecord]]:
        source_name, page, _total, _current = await self.list_revisions_page(
            context,
            source_id=source_id,
            branch=branch,
            commit_prefix=commit_prefix,
            since=since,
            until=until,
            offset=offset,
            limit=limit,
        )
        return source_name, page

    async def list_revisions_page(
        self,
        context: QueryContext,
        *,
        source_id: str,
        branch: str | None = None,
        commit_prefix: str | None = None,
        since: datetime | str | None = None,
        until: datetime | str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[str, list[SourceRevisionRecord], int, str | None]:
        safe_offset = max(0, offset)
        safe_limit = max(1, limit)
        since_dt = parse_revision_time_bound(since, end_of_day=False, request_id=context.request_id)
        until_dt = parse_revision_time_bound(until, end_of_day=True, request_id=context.request_id)
        if since_dt is not None and until_dt is not None and since_dt > until_dt:
            raise KnowledgeWeaverError(
                ErrorCode.INVALID_INPUT,
                "Revision filter 'since' must not be later than 'until'.",
                request_id=context.request_id,
            )
        if not self._allowed(context, source_id):
            raise KnowledgeWeaverError(
                ErrorCode.MISSING_REFERENCE,
                f"Source '{source_id}' is outside the authorized query scope.",
                request_id=context.request_id,
            )
        src = next(
            (
                s
                for s in self.sources
                if s.source_id == source_id
                and s.corpus_id == context.corpus_id
                and s.index_status != "deleted"
            ),
            None,
        )
        if src is None:
            raise KnowledgeWeaverError(
                ErrorCode.MISSING_REFERENCE,
                f"Source '{source_id}' does not exist.",
                request_id=context.request_id,
            )
        revs = list(self.revisions.get(source_id, []))
        revs.sort(key=lambda r: (r.imported_at, r.revision_id), reverse=True)
        current_rev_id = next((r.revision_id for r in revs if r.is_current), None)
        filtered = [
            r
            for r in revs
            if (not branch or r.branch == branch)
            and (not commit_prefix or (r.commit_sha or "").startswith(commit_prefix))
            and _matches_time_bounds(r.imported_at, since_dt, until_dt)
        ]
        page = filtered[safe_offset : safe_offset + safe_limit]
        return src.display_name, page, len(filtered), current_rev_id

    async def load_revision_snapshot(
        self,
        context: QueryContext,
        *,
        source_id: str,
        revision_id: str,
    ) -> RevisionSnapshotData:
        if not self._allowed_active(context, source_id):
            raise KnowledgeWeaverError(
                ErrorCode.MISSING_REFERENCE,
                f"Source '{source_id}' is outside the authorized query scope.",
                request_id=context.request_id,
            )
        snap = self.revision_snapshots.get((source_id, revision_id))
        if snap is None:
            for (sid, _rid), candidate in self.revision_snapshots.items():
                if (
                    sid == source_id
                    and candidate.revision.commit_sha
                    and candidate.revision.commit_sha.startswith(revision_id)
                ):
                    snap = candidate
                    break
        if snap is None:
            raise KnowledgeWeaverError(
                ErrorCode.MISSING_REFERENCE,
                f"Revision '{revision_id}' not found for source '{source_id}'.",
                request_id=context.request_id,
            )
        return snap

    async def load_relations(
        self,
        context: QueryContext,
        *,
        source_id: str | None = None,
        revision_id: str | None = None,
    ) -> tuple[list[Entity], list[Relation], dict[str, Evidence], dict[str, DocumentBundle]]:
        if revision_id is not None:
            resolved_sid = source_id or self._resolve_source_id_for_revision(context, revision_id)
            snap = await self.load_revision_snapshot(
                context, source_id=resolved_sid, revision_id=revision_id
            )
            ev_map = {e.id: e for b in snap.documents for e in b.evidences}
            bundle_map = {b.document.id: b for b in snap.documents}
            return snap.entities, snap.relations, ev_map, bundle_map
        bundles = await self.load_documents(context, source_id=source_id)
        ev_map = {e.id: e for b in bundles for e in b.evidences}
        bundle_map = {b.document.id: b for b in bundles}
        rels = [r for r in self.relations if any(eid in ev_map for eid in r.evidence_ids)]
        return list(self.entities), rels, ev_map, bundle_map


def utc_now() -> datetime:
    return datetime.now(UTC)
