from __future__ import annotations

from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, select

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.models import (
    Chunk,
    CitationCheck,
    CitationCheckItem,
    Evidence,
    Generation,
    QueryContext,
    StructureType,
)

from .database import Database
from .schema import (
    ChunkRow,
    CorpusRow,
    DocumentRow,
    EvidenceRow,
    GenerationChunkRow,
    GenerationDocumentRow,
    GenerationEntityRow,
    GenerationEvidenceRow,
    GenerationMentionRow,
    GenerationProvenanceRow,
    GenerationRelationRow,
    GenerationRow,
    GenerationSourceVersionRow,
    QueryLeaseRow,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

_MEMBER_TABLES: dict[str, tuple[Any, str]] = {
    "source_version": (GenerationSourceVersionRow, "source_version_id"),
    "document": (GenerationDocumentRow, "document_id"),
    "chunk": (GenerationChunkRow, "chunk_id"),
    "evidence": (GenerationEvidenceRow, "evidence_id"),
    "provenance": (GenerationProvenanceRow, "provenance_id"),
    "entity": (GenerationEntityRow, "entity_id"),
    "mention": (GenerationMentionRow, "mention_id"),
    "relation": (GenerationRelationRow, "relation_id"),
}


class PostgresKnowledgeStore:
    def __init__(self, database: Database, *, lease_seconds: int = 300) -> None:
        self.database = database
        self.lease_seconds = lease_seconds
        # Only immutable generation members. Authorization is rechecked on every read.
        self._context_docs: OrderedDict[tuple[str, str, str], list[Chunk]] = OrderedDict()

    async def _members(
        self, session: AsyncSession, generation_id: str, kind: str, ids: list[str] | None = None
    ) -> set[str]:
        model, member_column = _MEMBER_TABLES[kind]
        column = getattr(model, member_column)
        query = select(column).where(model.generation_id == generation_id)
        if ids is not None:
            query = query.where(column.in_(ids))
        result: Any = await session.scalars(query)
        return set(result.all())

    async def _assert_context(self, session: AsyncSession, context: QueryContext) -> None:
        generation = await session.get(GenerationRow, context.generation_id)
        if (
            generation is None
            or generation.state not in {"READY", "RETIRED"}
            or generation.corpus_id != context.corpus_id
        ):
            raise KnowledgeWeaverError(
                ErrorCode.NO_READY_GENERATION,
                "Query context does not identify a ready generation in this corpus.",
                request_id=context.request_id,
            )

    async def resolve_context(self, corpus_id: str, request_id: str) -> QueryContext:
        async with self.database.session() as session:
            corpus = await session.get(CorpusRow, corpus_id)
            if corpus is None or corpus.active_generation_id is None:
                raise KnowledgeWeaverError(
                    ErrorCode.NO_READY_GENERATION,
                    "Corpus has no published generation.",
                    request_id=request_id,
                )
            generation = await session.get(GenerationRow, corpus.active_generation_id)
            if generation is None or generation.state not in {"READY", "RETIRED"}:
                raise KnowledgeWeaverError(
                    ErrorCode.NO_READY_GENERATION,
                    "Corpus has no published generation.",
                    request_id=request_id,
                )
            expiry = datetime.now(UTC) + timedelta(seconds=self.lease_seconds)
            await session.merge(
                QueryLeaseRow(request_id=request_id, generation_id=generation.id, expires_at=expiry)
            )
            await session.commit()
            return QueryContext(
                corpus_id=corpus_id,
                generation_id=generation.id,
                request_id=request_id,
                deadline_utc=expiry,
            )

    async def get_index_candidates(
        self, ids: list[str], context: QueryContext
    ) -> tuple[list[Chunk], list[Evidence]]:
        """Read candidate payloads in one session, with both membership checks in SQL."""
        if not ids:
            return [], []
        async with self.database.session() as session:
            await self._assert_context(session, context)
            members = select(GenerationChunkRow.chunk_id).where(
                GenerationChunkRow.generation_id == context.generation_id
            )
            stmt = (
                select(ChunkRow.payload)
                .join(DocumentRow, DocumentRow.id == ChunkRow.document_id)
                .where(ChunkRow.id.in_(ids), ChunkRow.id.in_(members))
            )
            if context.source_ids is not None:
                stmt = stmt.where(DocumentRow.source_id.in_(context.source_ids))
            chunks = [Chunk.model_validate(p) for p in await session.scalars(stmt)]
            if {c.id for c in chunks} != set(ids):
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    "Index candidates outside the authorized generation.",
                    request_id=context.request_id,
                )
            evidence_stmt = (
                select(EvidenceRow.payload)
                .join(GenerationEvidenceRow, GenerationEvidenceRow.evidence_id == EvidenceRow.id)
                .where(
                    GenerationEvidenceRow.generation_id == context.generation_id,
                    EvidenceRow.chunk_id.in_(ids),
                )
            )
            return chunks, [Evidence.model_validate(p) for p in await session.scalars(evidence_stmt)]

    async def get_chunks(self, ids: list[str], context: QueryContext) -> list[Chunk]:
        if not ids:
            return []
        async with self.database.session() as session:
            await self._assert_context(session, context)
            members = await self._members(session, context.generation_id, "chunk", ids)
            requested = set(ids)
            missing = requested - members
            if missing:
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    "One or more chunks are outside the query generation.",
                    request_id=context.request_id,
                )
            query = (
                select(ChunkRow)
                .join(DocumentRow, ChunkRow.document_id == DocumentRow.id)
                .where(ChunkRow.id.in_(requested))
            )
            if context.source_ids is not None:
                if not context.source_ids:
                    raise KnowledgeWeaverError(
                        ErrorCode.MISSING_REFERENCE,
                        "Chunks are excluded by the empty source filter.",
                        request_id=context.request_id,
                    )
                query = query.where(DocumentRow.source_id.in_(context.source_ids))
            rows = (await session.scalars(query)).all()
            if {row.id for row in rows} != requested:
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    "One or more chunks are excluded by the source filter.",
                    request_id=context.request_id,
                )
            return [Chunk.model_validate(row.payload) for row in rows]

    async def get_evidence(self, ids: list[str], context: QueryContext) -> list[Evidence]:
        return await self._evidence(ids, context, by_chunk=False)

    async def get_chunk_evidence(self, ids: list[str], context: QueryContext) -> list[Evidence]:
        return await self._evidence(ids, context, by_chunk=True)

    async def _evidence(
        self, ids: list[str], context: QueryContext, *, by_chunk: bool
    ) -> list[Evidence]:
        if not ids:
            return []
        async with self.database.session() as session:
            await self._assert_context(session, context)
            ev_members = await self._members(session, context.generation_id, "evidence", ids)
            chunk_members = await self._members(session, context.generation_id, "chunk", ids)
            if by_chunk:
                requested = set(ids)
                direct_chunks = requested & chunk_members
                direct_evidence = requested & ev_members
                if requested - direct_chunks - direct_evidence:
                    raise KnowledgeWeaverError(
                        ErrorCode.MISSING_REFERENCE,
                        "One or more chunk/evidence references are outside the query generation.",
                        request_id=context.request_id,
                    )
                chunk_ids = set(direct_chunks)
                if direct_evidence:
                    chunk_ids.update(
                        (
                            await session.scalars(
                                select(EvidenceRow.chunk_id).where(
                                    EvidenceRow.id.in_(direct_evidence)
                                )
                            )
                        ).all()
                    )
                if direct_evidence and not direct_chunks:
                    rows = (
                        await session.scalars(
                            select(EvidenceRow).where(
                                EvidenceRow.id.in_(direct_evidence), EvidenceRow.id.in_(ev_members)
                            )
                        )
                    ).all()
                else:
                    rows = (
                        (
                            await session.scalars(
                                select(EvidenceRow).where(
                                    EvidenceRow.id.in_(
                                        select(GenerationEvidenceRow.evidence_id).where(
                                            GenerationEvidenceRow.generation_id == context.generation_id
                                        )
                                    ),
                                    EvidenceRow.chunk_id.in_(chunk_ids),
                                )
                            )
                        ).all()
                        if chunk_ids
                        else []
                    )
            else:
                if set(ids) - ev_members:
                    raise KnowledgeWeaverError(
                        ErrorCode.MISSING_REFERENCE,
                        "One or more evidence references are outside the query generation.",
                        request_id=context.request_id,
                    )
                rows = (
                    await session.scalars(select(EvidenceRow).where(EvidenceRow.id.in_(ids)))
                ).all()
            if context.source_ids is not None and rows:
                allowed = await session.scalars(
                    select(ChunkRow.id)
                    .join(DocumentRow, ChunkRow.document_id == DocumentRow.id)
                    .where(
                        ChunkRow.id.in_({row.chunk_id for row in rows}),
                        DocumentRow.source_id.in_(context.source_ids),
                    )
                )
                allowed_ids = set(allowed.all())
                rows = [row for row in rows if row.chunk_id in allowed_ids]
            if not by_chunk and {row.id for row in rows} != set(ids):
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE,
                    "One or more evidence records are missing or filtered from this context.",
                    request_id=context.request_id,
                )
            return [Evidence.model_validate(row.payload) for row in rows]

    async def validate_citations(self, ids: list[str], context: QueryContext) -> CitationCheck:
        async with self.database.session() as session:
            await self._assert_context(session, context)
            members = await self._members(session, context.generation_id, "evidence", ids)
            valid = sorted(set(ids) & members)
            invalid = [
                CitationCheckItem(id=item, reason="MISSING_REFERENCE")
                for item in sorted(set(ids) - members)
            ]
            if context.source_ids is not None and valid:
                accepted = {item.id for item in await self.get_evidence(valid, context)}
                invalid.extend(
                    CitationCheckItem(id=item, reason="SOURCE_FILTERED")
                    for item in valid
                    if item not in accepted
                )
                valid = sorted(accepted)
            return CitationCheck(valid_ids=valid, invalid=invalid)

    async def expand_context_evidence(
        self,
        anchor_chunk_ids: list[str],
        context: QueryContext,
        *,
        max_anchors: int = 3,
        neighbor_window: int = 1,
        max_neighbors_per_anchor: int = 2,
    ) -> dict[str, list[tuple[Chunk, Evidence]]]:
        """Expand top hit chunks with section heading & sibling/neighbor leaf evidence (P1-5).

        Every returned Evidence record is an existing persisted generation-verified member
        matching its leaf chunk verbatim; PDF neighbors stay strictly on the anchor's page.
        """
        if not anchor_chunk_ids or max_anchors < 1:
            return {}
        selected_anchors = list(dict.fromkeys(anchor_chunk_ids))[:max_anchors]
        async with self.database.session() as session:
            await self._assert_context(session, context)
            chunk_members = select(GenerationChunkRow.chunk_id).where(
                GenerationChunkRow.generation_id == context.generation_id
            )
            ev_members = select(GenerationEvidenceRow.evidence_id).where(
                GenerationEvidenceRow.generation_id == context.generation_id
            )
            valid_anchors = list((await session.scalars(
                chunk_members.where(GenerationChunkRow.chunk_id.in_(selected_anchors))
            )).all())
            if not valid_anchors:
                return {}

            doc_stmt = (
                select(DocumentRow.id)
                .join(ChunkRow, DocumentRow.id == ChunkRow.document_id)
                .where(ChunkRow.id.in_(valid_anchors))
            )
            if context.source_ids is not None:
                doc_stmt = doc_stmt.where(DocumentRow.source_id.in_(context.source_ids))
            allowed_docs = set(await session.scalars(doc_stmt))
            if not allowed_docs:
                return {}

            docs: dict[str, list[Chunk]] = {}
            for doc_id in allowed_docs:
                key = (context.corpus_id, context.generation_id, doc_id)
                if key in self._context_docs:
                    docs[doc_id] = self._context_docs[key]
                    self._context_docs.move_to_end(key)
            missing = allowed_docs.difference(docs)
            if missing:
                payloads = await session.scalars(
                    select(ChunkRow.payload).where(
                        ChunkRow.document_id.in_(missing), ChunkRow.id.in_(chunk_members)
                    )
                )
                for payload in payloads:
                    chunk_obj = Chunk.model_validate(payload)
                    docs.setdefault(chunk_obj.document_id, []).append(chunk_obj)
                for doc_id in missing:
                    chunks = docs.get(doc_id, [])
                    if 0 < len(chunks) <= 2048:
                        self._context_docs[(context.corpus_id, context.generation_id, doc_id)] = chunks
                while len(self._context_docs) > 32 or sum(map(len, self._context_docs.values())) > 2048:
                    self._context_docs.popitem(last=False)
            all_chunks_by_id = {c.id: c for chunks in docs.values() for c in chunks}
            leaves_by_doc = {
                doc_id: [c for c in chunks if c.is_leaf] for doc_id, chunks in docs.items()
            }

            for doc_leaves in leaves_by_doc.values():
                doc_leaves.sort(
                    key=lambda c: (
                        min((s.document_start for s in c.spans), default=0),
                        max((s.document_end for s in c.spans), default=0),
                        c.id,
                    )
                )

            def _ancestors(chunk: Chunk) -> set[str]:
                anc: set[str] = set()
                cur_pid = chunk.parent_id
                hops = 0
                while cur_pid and hops < 3:
                    anc.add(cur_pid)
                    parent_obj = all_chunks_by_id.get(cur_pid)
                    cur_pid = parent_obj.parent_id if parent_obj is not None else None
                    hops += 1
                return anc

            def _pdf_page(chunk: Chunk) -> int | None:
                for sp in chunk.spans:
                    if getattr(sp.locator, "kind", None) == "pdf":
                        return int(getattr(sp.locator, "page", 0)) or None
                return None

            candidate_by_anchor: dict[str, list[Chunk]] = {}
            needed_chunk_ids: set[str] = set()
            anchor_set = set(anchor_chunk_ids)

            for anchor_id in valid_anchors:
                anchor = all_chunks_by_id.get(anchor_id)
                if anchor is None or not anchor.is_leaf:
                    continue
                doc_leaves = leaves_by_doc.get(anchor.document_id, [])
                if len(doc_leaves) < 2:
                    continue
                try:
                    pos = next(i for i, item in enumerate(doc_leaves) if item.id == anchor_id)
                except StopIteration:
                    continue

                anchor_anc = _ancestors(anchor)
                anchor_page = _pdf_page(anchor)
                picked: list[Chunk] = []
                seen_pick: set[str] = {anchor_id}

                def _compatible(cand: Chunk, *, _seen_pick: set[str] = seen_pick, _anchor_page: int | None = anchor_page) -> bool:
                    if cand.id in _seen_pick or cand.id in anchor_set:
                        return False
                    return not (_anchor_page is not None and _pdf_page(cand) != _anchor_page)

                # 1. Section heading leaf sharing parent/section hierarchy or heading_path.
                if anchor.structure_type is not StructureType.heading:
                    for cand in doc_leaves[:pos]:
                        if not _compatible(cand) or cand.structure_type is not StructureType.heading:
                            continue
                        same_sec = bool(anchor_anc & _ancestors(cand)) or (
                            bool(anchor.heading_path)
                            and cand.heading_path == anchor.heading_path
                        )
                        if same_sec:
                            picked.append(cand)
                            seen_pick.add(cand.id)
                            break

                # 2. Adjacent ±neighbor_window leaf chunks in the same section / parent / page.
                offsets: list[int] = []
                for step in range(1, neighbor_window + 1):
                    offsets.extend((pos + step, pos - step))
                for idx in offsets:
                    if len(picked) >= max_neighbors_per_anchor:
                        break
                    if idx < 0 or idx >= len(doc_leaves):
                        continue
                    cand = doc_leaves[idx]
                    if not _compatible(cand):
                        continue
                    same_group = (
                        bool(anchor_anc and (anchor_anc & _ancestors(cand)))
                        or (bool(anchor.heading_path) and cand.heading_path == anchor.heading_path)
                        or (anchor.qualname is not None and cand.qualname == anchor.qualname)
                        or anchor_page is not None
                    )
                    if same_group:
                        picked.append(cand)
                        seen_pick.add(cand.id)

                if picked:
                    candidate_by_anchor[anchor_id] = picked[:max_neighbors_per_anchor]
                    needed_chunk_ids.update(c.id for c in candidate_by_anchor[anchor_id])

            if not needed_chunk_ids:
                return {}

            ev_rows = (
                await session.scalars(
                    select(EvidenceRow).where(
                        EvidenceRow.chunk_id.in_(needed_chunk_ids),
                        EvidenceRow.id.in_(ev_members),
                    )
                )
            ).all()
            best_ev_by_chunk: dict[str, Evidence] = {}
            for ev_row in ev_rows:
                ev_obj = Evidence.model_validate(ev_row.payload)
                prev = best_ev_by_chunk.get(ev_obj.chunk_id)
                if prev is None or len(ev_obj.quote) > len(prev.quote):
                    best_ev_by_chunk[ev_obj.chunk_id] = ev_obj

            expanded: dict[str, list[tuple[Chunk, Evidence]]] = {}
            for anchor_id, cands in candidate_by_anchor.items():
                pairs = [
                    (cand.model_copy(deep=True), best_ev_by_chunk[cand.id])
                    for cand in cands
                    if cand.id in best_ev_by_chunk
                ]
                if pairs:
                    expanded[anchor_id] = pairs
            return expanded

    async def release_lease(self, request_id: str) -> None:
        async with self.database.session() as session:
            await session.execute(
                delete(QueryLeaseRow).where(QueryLeaseRow.request_id == request_id)
            )
            await session.commit()

    async def generation(self, generation_id: str) -> Generation:
        async with self.database.session() as session:
            row = await session.get(GenerationRow, generation_id)
            if row is None:
                raise KnowledgeWeaverError(
                    ErrorCode.MISSING_REFERENCE, "Generation reference does not exist."
                )
            members: dict[str, list[str]] = {}
            for kind in ("chunk", "entity", "relation"):
                members[kind] = sorted(await self._members(session, generation_id, kind))
            return Generation(
                id=row.id,
                corpus_id=row.corpus_id,
                state=row.state,
                source_version_ids=row.source_version_ids,
                chunk_ids=members["chunk"],
                entity_ids=members["entity"],
                relation_ids=members["relation"],
                index_manifest=row.index_manifest,
                embedding_fingerprint=row.embedding_fingerprint,
                published_at=row.published_at,
            )
