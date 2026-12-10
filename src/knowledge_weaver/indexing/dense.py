from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import sqlite3
import uuid
from array import array
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from knowledge_weaver.models import (
    IndexCandidate,
    IndexChannel,
    IndexQuery,
    ScoreDirection,
)
from knowledge_weaver.ports import EmbeddingProvider
from knowledge_weaver.providers._common import config_fingerprint
from knowledge_weaver.providers.embedding import (
    CloudEmbeddingProvider,
    LocalQwenEmbeddingProvider,
)
from knowledge_weaver.providers.fake import FakeEmbeddingProvider
from knowledge_weaver.providers.profiles import LocalQwenProfile, OpenAIEmbeddingProfile

_EMBED_BATCH_SIZE = 16
_UPSERT_BATCH_SIZE = 256
_SCROLL_PAGE_SIZE = 256
_SQLITE_QUERY_BATCH_SIZE = 400
_DECLARED_MODE_PAIR = ["document", "query"]
_UNIT_NORM_TOLERANCE = 0.05


@dataclass(frozen=True)
class _DenseEmbeddingMeta:
    dimension: int
    model: str
    revision: str
    fingerprint: str
    configuration_fingerprint: str
    normalized: bool


@dataclass(frozen=True)
class _CachedVector:
    chunk_id: str
    text_hash: str | None
    vector: list[float]
    meta: _DenseEmbeddingMeta
    from_disk_cache: bool = False


def _text_hash_for_row(row: Mapping[str, Any]) -> str:
    raw = row.get("text_hash")
    if isinstance(raw, str) and raw:
        return raw
    return hashlib.sha256(str(row["text"]).encode("utf-8")).hexdigest()


def _extract_dense_vector(raw: Any) -> list[float] | None:
    candidate = raw.get("") if isinstance(raw, Mapping) else raw
    if not isinstance(candidate, (list, tuple)) or not candidate:
        return None
    values: list[float] = []
    for item in candidate:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        value = float(item)
        if not math.isfinite(value):
            return None
        values.append(value)
    return values


def _is_valid_vector(vector: list[float], *, dimension: int, normalized: bool) -> bool:
    if dimension < 1 or len(vector) != dimension:
        return False
    if any(not math.isfinite(value) for value in vector):
        return False
    if normalized:
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isfinite(norm) or abs(norm - 1.0) > _UNIT_NORM_TOLERANCE:
            return False
    return True


def _profile_matches_meta(
    profile: LocalQwenProfile | OpenAIEmbeddingProfile,
    *,
    provider_identity: str,
    meta: _DenseEmbeddingMeta,
) -> bool:
    if meta.model != profile.model:
        return False
    if profile.dimensions is not None and meta.dimension != profile.dimensions:
        return False
    norm_label = "l2" if meta.normalized else "raw"
    expected_fp = config_fingerprint(
        profile.profile_id,
        profile.model,
        meta.revision,
        str(meta.dimension),
        "document",
        profile.endpoint_url,
        norm_label,
    )
    if meta.fingerprint != expected_fp:
        return False
    expected_cfg = config_fingerprint(
        "embedding-configuration-v1",
        provider_identity,
        profile.profile_id,
        profile.model,
        meta.revision,
        str(meta.dimension),
        norm_label,
        profile.endpoint_url,
        profile.model_field,
        profile.input_field,
        profile.dimensions_field or "",
        str(profile.dimensions) if profile.dimensions is not None else "",
        profile.query_prefix,
        profile.document_prefix,
    )
    return meta.configuration_fingerprint == expected_cfg


def _provider_allows_reuse(provider: EmbeddingProvider, meta: _DenseEmbeddingMeta) -> bool:
    if isinstance(provider, FakeEmbeddingProvider):
        return False
    if isinstance(provider, LocalQwenEmbeddingProvider):
        return _profile_matches_meta(
            provider.profile,
            provider_identity="local-qwen-embedding",
            meta=meta,
        )
    if isinstance(provider, CloudEmbeddingProvider):
        return _profile_matches_meta(
            provider.profile,
            provider_identity="cloud-openai-embedding",
            meta=meta,
        )
    profile = getattr(provider, "profile", None)
    if isinstance(profile, LocalQwenProfile):
        return _profile_matches_meta(
            profile,
            provider_identity="local-qwen-embedding",
            meta=meta,
        )
    if isinstance(profile, OpenAIEmbeddingProfile):
        return _profile_matches_meta(
            profile,
            provider_identity="cloud-openai-embedding",
            meta=meta,
        )
    cfg_fp = getattr(provider, "configuration_fingerprint", None)
    if isinstance(cfg_fp, str) and cfg_fp and meta.configuration_fingerprint != cfg_fp:
        return False
    model_attr = getattr(provider, "model", None)
    if isinstance(model_attr, str) and model_attr and meta.model != model_attr:
        return False
    revision_attr = getattr(provider, "revision", None)
    if isinstance(revision_attr, str) and revision_attr and meta.revision != revision_attr:
        return False
    dimension_attr = getattr(provider, "dimension", None)
    if type(dimension_attr) is int and meta.dimension != dimension_attr:
        return False
    normalized_attr = getattr(provider, "normalized", None)
    return not (type(normalized_attr) is bool and meta.normalized != normalized_attr)


def _validate_cached_payload(
    payload: Mapping[str, Any],
    vector_raw: Any,
    *,
    corpus_id: str,
    generation_id: str,
) -> _CachedVector | None:
    if (
        payload.get("corpus_id") != corpus_id
        or payload.get("generation_id") != generation_id
        or payload.get("embedding_mode") != "document"
        or payload.get("declared_mode_pair") != _DECLARED_MODE_PAIR
    ):
        return None
    chunk_id = payload.get("chunk_id")
    embedding_fingerprint = payload.get("embedding_fingerprint")
    configuration_fingerprint = payload.get("configuration_fingerprint")
    model = payload.get("model")
    revision = payload.get("revision")
    dimension = payload.get("dimension")
    normalized = payload.get("normalized")
    if (
        not isinstance(chunk_id, str)
        or not chunk_id
        or not isinstance(embedding_fingerprint, str)
        or not embedding_fingerprint
        or not isinstance(configuration_fingerprint, str)
        or not configuration_fingerprint
        or not isinstance(model, str)
        or not model
        or not isinstance(revision, str)
        or not revision
        or type(dimension) is not int
        or dimension < 1
        or type(normalized) is not bool
    ):
        return None
    raw_text_hash = payload.get("text_hash")
    if raw_text_hash is not None and (not isinstance(raw_text_hash, str) or not raw_text_hash):
        return None
    vector = _extract_dense_vector(vector_raw)
    if vector is None or not _is_valid_vector(vector, dimension=dimension, normalized=normalized):
        return None
    return _CachedVector(
        chunk_id=chunk_id,
        text_hash=raw_text_hash,
        vector=vector,
        meta=_DenseEmbeddingMeta(
            dimension=dimension,
            model=model,
            revision=revision,
            fingerprint=embedding_fingerprint,
            configuration_fingerprint=configuration_fingerprint,
            normalized=normalized,
        ),
    )


class _DenseVectorCache:
    """Persistent corpus-scoped vector cache keyed by (config_fp, chunk_id, text_hash)."""

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = cache_root

    def _db_path(self, corpus_id: str) -> Path:
        return self.cache_root / corpus_id / "dense_vectors.sqlite"

    def load(
        self,
        corpus_id: str,
        needed: Mapping[str, str],
        preferred_config_fp: str | None,
    ) -> list[_CachedVector]:
        if not needed:
            return []
        db_path = self._db_path(corpus_id)
        if not db_path.is_file():
            return []
        chunk_ids = list(needed)
        results: list[_CachedVector] = []
        try:
            with contextlib.closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
                for start in range(0, len(chunk_ids), _SQLITE_QUERY_BATCH_SIZE):
                    batch_ids = chunk_ids[start : start + _SQLITE_QUERY_BATCH_SIZE]
                    placeholders = ",".join("?" for _ in batch_ids)
                    params: list[Any] = list(batch_ids)
                    query = (
                        "SELECT configuration_fingerprint, chunk_id, text_hash, dimension, "
                        "model, revision, embedding_fingerprint, normalized, vector_blob "
                        f"FROM dense_vector_cache WHERE chunk_id IN ({placeholders})"
                    )
                    if preferred_config_fp:
                        query += " AND configuration_fingerprint = ?"
                        params.append(preferred_config_fp)
                    rows = conn.execute(query, params).fetchall()
                    for row in rows:
                        (
                            cfg_fp,
                            chunk_id,
                            text_hash,
                            dimension,
                            model,
                            revision,
                            embed_fp,
                            normalized_int,
                            blob,
                        ) = row
                        if needed.get(chunk_id) != text_hash:
                            continue
                        if (
                            not isinstance(cfg_fp, str)
                            or not cfg_fp
                            or not isinstance(embed_fp, str)
                            or not embed_fp
                            or not isinstance(model, str)
                            or not model
                            or not isinstance(revision, str)
                            or not revision
                            or type(dimension) is not int
                            or dimension < 1
                            or not isinstance(blob, (bytes, bytearray))
                        ):
                            continue
                        normalized = bool(normalized_int)
                        arr = array("d")
                        try:
                            arr.frombytes(bytes(blob))
                        except ValueError:
                            continue
                        vector = arr.tolist()
                        if not _is_valid_vector(
                            vector, dimension=dimension, normalized=normalized
                        ):
                            continue
                        results.append(
                            _CachedVector(
                                chunk_id=chunk_id,
                                text_hash=text_hash,
                                vector=vector,
                                meta=_DenseEmbeddingMeta(
                                    dimension=dimension,
                                    model=model,
                                    revision=revision,
                                    fingerprint=embed_fp,
                                    configuration_fingerprint=cfg_fp,
                                    normalized=normalized,
                                ),
                                from_disk_cache=True,
                            )
                        )
        except (sqlite3.Error, OSError, ValueError):
            return []
        return results

    def store(
        self,
        corpus_id: str,
        meta: _DenseEmbeddingMeta,
        items: list[tuple[str, str, list[float]]],
    ) -> None:
        if not items:
            return
        db_path = self._db_path(corpus_id)
        try:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS dense_vector_cache (
                        configuration_fingerprint TEXT NOT NULL,
                        chunk_id TEXT NOT NULL,
                        text_hash TEXT NOT NULL,
                        dimension INTEGER NOT NULL,
                        model TEXT NOT NULL,
                        revision TEXT NOT NULL,
                        embedding_fingerprint TEXT NOT NULL,
                        normalized INTEGER NOT NULL,
                        vector_blob BLOB NOT NULL,
                        PRIMARY KEY (configuration_fingerprint, chunk_id, text_hash)
                    )
                    """
                )
                payload = [
                    (
                        meta.configuration_fingerprint,
                        chunk_id,
                        text_hash,
                        meta.dimension,
                        meta.model,
                        meta.revision,
                        meta.fingerprint,
                        1 if meta.normalized else 0,
                        array("d", vector).tobytes(),
                    )
                    for chunk_id, text_hash, vector in items
                ]
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO dense_vector_cache (
                        configuration_fingerprint,
                        chunk_id,
                        text_hash,
                        dimension,
                        model,
                        revision,
                        embedding_fingerprint,
                        normalized,
                        vector_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    payload,
                )
                conn.commit()
        except (sqlite3.Error, OSError, ValueError):
            return


class QdrantDenseIndex:
    """Qdrant adapter. PostgreSQL remains authoritative; points are generation scoped."""

    def __init__(
        self,
        url: str,
        provider: EmbeddingProvider,
        *,
        api_key: str | None = None,
        collection_prefix: str = "kw",
        cache_dir: str | Path | None = None,
    ) -> None:
        self.client = AsyncQdrantClient(url=url, api_key=api_key)
        self.provider = provider
        self.collection_prefix = collection_prefix
        self._vector_cache = _DenseVectorCache(Path(cache_dir)) if cache_dir is not None else None
        self._metadata: dict[tuple[str, str], dict[str, Any]] = {}

    def collection(self, corpus_id: str) -> str:
        return f"{self.collection_prefix}_{hashlib.sha256(corpus_id.encode()).hexdigest()[:24]}"

    async def _load_previous_generation_vectors(
        self,
        collection: str,
        corpus_id: str,
        previous_generation_id: str,
        needed_by_chunk: Mapping[str, str],
        *,
        provider: EmbeddingProvider,
        previous_chunk_ids: set[str] | frozenset[str] | None,
    ) -> tuple[dict[tuple[str, str], _CachedVector], dict[str, _CachedVector]]:
        candidates_by_key: dict[tuple[str, str], _CachedVector] = {}
        legacy_by_chunk: dict[str, _CachedVector] = {}
        scroll_fn = getattr(self.client, "scroll", None)
        if not callable(scroll_fn):
            return candidates_by_key, legacy_by_chunk
        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="corpus_id", match=models.MatchValue(value=corpus_id)
                ),
                models.FieldCondition(
                    key="generation_id",
                    match=models.MatchValue(value=previous_generation_id),
                ),
            ]
        )
        offset: Any = None
        seen_needed: set[str] = set()
        while True:
            records, next_offset = await self.client.scroll(
                collection_name=collection,
                scroll_filter=scroll_filter,
                limit=_SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for record in records:
                entry = _validate_cached_payload(
                    record.payload or {},
                    record.vector,
                    corpus_id=corpus_id,
                    generation_id=previous_generation_id,
                )
                if entry is None:
                    continue
                expected_hash = needed_by_chunk.get(entry.chunk_id)
                if expected_hash is None or not _provider_allows_reuse(provider, entry.meta):
                    continue
                if entry.text_hash is not None:
                    if entry.text_hash == expected_hash:
                        candidates_by_key[(entry.chunk_id, entry.text_hash)] = entry
                        seen_needed.add(entry.chunk_id)
                elif previous_chunk_ids is not None and entry.chunk_id in previous_chunk_ids:
                    legacy_by_chunk[entry.chunk_id] = entry
                    seen_needed.add(entry.chunk_id)
            if next_offset is None or not records or len(seen_needed) >= len(needed_by_chunk):
                break
            offset = next_offset
        return candidates_by_key, legacy_by_chunk

    @staticmethod
    async def _embed_indices(
        provider: EmbeddingProvider,
        rows: list[dict[str, Any]],
        indices: list[int],
    ) -> tuple[list[list[float]], _DenseEmbeddingMeta]:
        texts = [str(rows[index]["text"]) for index in indices]
        batch = await provider.embed(texts[:_EMBED_BATCH_SIZE], "document")
        if len(batch.vectors) != min(len(texts), _EMBED_BATCH_SIZE):
            raise ValueError("embedding count does not match chunks")
        if not batch.configuration_fingerprint:
            raise ValueError("document embedding configuration fingerprint is required")
        all_vectors = list(batch.vectors)
        for start in range(_EMBED_BATCH_SIZE, len(texts), _EMBED_BATCH_SIZE):
            sub_texts = texts[start : start + _EMBED_BATCH_SIZE]
            sub_batch = await provider.embed(sub_texts, "document")
            if len(sub_batch.vectors) != len(sub_texts):
                raise ValueError("embedding count does not match chunks")
            if (
                sub_batch.dimension != batch.dimension
                or sub_batch.configuration_fingerprint != batch.configuration_fingerprint
                or sub_batch.model != batch.model
                or sub_batch.revision != batch.revision
                or sub_batch.normalized != batch.normalized
                or sub_batch.fingerprint != batch.fingerprint
            ):
                raise ValueError("embedding configuration changed mid-publish")
            all_vectors.extend(sub_batch.vectors)
        if len(all_vectors) != len(indices):
            raise ValueError("embedding count does not match chunks")
        return (
            all_vectors,
            _DenseEmbeddingMeta(
                dimension=batch.dimension,
                model=batch.model,
                revision=batch.revision,
                fingerprint=batch.fingerprint,
                configuration_fingerprint=batch.configuration_fingerprint,
                normalized=batch.normalized,
            ),
        )

    @staticmethod
    def _select_consistent_reused(
        raw_reused: dict[int, _CachedVector],
        previous_dense_meta: Mapping[str, Any] | None,
    ) -> tuple[dict[int, _CachedVector], _DenseEmbeddingMeta | None]:
        if not raw_reused:
            return {}, None
        counts = Counter(entry.meta for entry in raw_reused.values())
        preferred_meta: _DenseEmbeddingMeta | None = None
        if previous_dense_meta is not None:
            for meta in counts:
                if (
                    meta.configuration_fingerprint
                    == previous_dense_meta.get("configuration_fingerprint")
                    and meta.fingerprint == previous_dense_meta.get("fingerprint")
                    and meta.dimension == previous_dense_meta.get("dimension")
                    and meta.model == previous_dense_meta.get("model")
                    and meta.revision == previous_dense_meta.get("revision")
                ):
                    preferred_meta = meta
                    break
        target_meta = preferred_meta or counts.most_common(1)[0][0]
        consistent = {
            index: entry
            for index, entry in raw_reused.items()
            if entry.meta == target_meta
        }
        return consistent, target_meta

    async def publish(
        self,
        corpus_id: str,
        generation_id: str,
        rows: list[dict[str, Any]],
        *,
        previous_generation_id: str | None = None,
        previous_chunk_ids: set[str] | frozenset[str] | None = None,
        previous_dense_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        provider = self.provider
        if not rows:
            self._metadata[(corpus_id, generation_id)] = {
                "dimension": None,
                "model": None,
                "revision": None,
                "fingerprint": None,
                "configuration_fingerprint": None,
                "mode_pair": list(_DECLARED_MODE_PAIR),
                "reused_chunks": 0,
                "embedded_chunks": 0,
            }
            return self._metadata[(corpus_id, generation_id)]

        collection = self.collection(corpus_id)
        row_hashes = [_text_hash_for_row(row) for row in rows]
        needed_by_chunk = {
            str(row["chunk_id"]): row_hash
            for row, row_hash in zip(rows, row_hashes, strict=True)
        }
        cfg_attr = getattr(provider, "configuration_fingerprint", None)
        has_profile = isinstance(
            provider, (LocalQwenEmbeddingProvider, CloudEmbeddingProvider)
        ) or isinstance(
            getattr(provider, "profile", None),
            (LocalQwenProfile, OpenAIEmbeddingProfile),
        )
        preferred_cfg_fp: str | None = (
            cfg_attr
            if isinstance(cfg_attr, str) and cfg_attr
            else (
                str(previous_dense_meta["configuration_fingerprint"])
                if not has_profile
                and previous_dense_meta
                and isinstance(previous_dense_meta.get("configuration_fingerprint"), str)
                and previous_dense_meta["configuration_fingerprint"]
                else None
            )
        )

        candidates_by_key: dict[tuple[str, str], _CachedVector] = {}
        legacy_by_chunk: dict[str, _CachedVector] = {}
        collection_ready: bool | None = None

        if not isinstance(provider, FakeEmbeddingProvider):
            if previous_generation_id is not None and callable(
                getattr(self.client, "scroll", None)
            ):
                collection_ready = await self.client.collection_exists(collection)
                if collection_ready:
                    (
                        candidates_by_key,
                        legacy_by_chunk,
                    ) = await self._load_previous_generation_vectors(
                        collection,
                        corpus_id,
                        previous_generation_id,
                        needed_by_chunk,
                        provider=provider,
                        previous_chunk_ids=previous_chunk_ids,
                    )
            if self._vector_cache is not None:
                still_needed = {
                    chunk_id: text_hash
                    for chunk_id, text_hash in needed_by_chunk.items()
                    if (chunk_id, text_hash) not in candidates_by_key
                    and chunk_id not in legacy_by_chunk
                }
                if still_needed:
                    disk_entries = await asyncio.to_thread(
                        self._vector_cache.load,
                        corpus_id,
                        still_needed,
                        preferred_cfg_fp,
                    )
                    for entry in disk_entries:
                        if entry.text_hash is not None and _provider_allows_reuse(
                            provider, entry.meta
                        ):
                            candidates_by_key.setdefault((entry.chunk_id, entry.text_hash), entry)

        raw_reused: dict[int, _CachedVector] = {}
        for index, (row, row_hash) in enumerate(zip(rows, row_hashes, strict=True)):
            chunk_id = str(row["chunk_id"])
            cached_entry = candidates_by_key.get((chunk_id, row_hash)) or legacy_by_chunk.get(
                chunk_id
            )
            if cached_entry is not None:
                raw_reused[index] = cached_entry
        reused_by_index, reused_meta = self._select_consistent_reused(
            raw_reused, previous_dense_meta
        )
        missing_indices = [index for index in range(len(rows)) if index not in reused_by_index]

        vectors_by_index: list[list[float] | None] = [None] * len(rows)
        reused_from_disk_indices: set[int] = set()
        if missing_indices:
            embedded_vectors, active_meta = await self._embed_indices(
                provider, rows, missing_indices
            )
            for index, vector in zip(missing_indices, embedded_vectors, strict=True):
                vectors_by_index[index] = vector
            if reused_by_index:
                if reused_meta == active_meta:
                    for index, entry in reused_by_index.items():
                        vectors_by_index[index] = entry.vector
                        if entry.from_disk_cache:
                            reused_from_disk_indices.add(index)
                    reused_count = len(reused_by_index)
                    embedded_count = len(missing_indices)
                else:
                    reembed_indices = sorted(reused_by_index)
                    fallback_vectors, fallback_meta = await self._embed_indices(
                        provider, rows, reembed_indices
                    )
                    if fallback_meta != active_meta:
                        raise ValueError("embedding configuration changed mid-publish")
                    for index, vector in zip(reembed_indices, fallback_vectors, strict=True):
                        vectors_by_index[index] = vector
                    reused_count = 0
                    embedded_count = len(rows)
            else:
                reused_count = 0
                embedded_count = len(rows)
        elif reused_meta is not None:
            active_meta = reused_meta
            for index, entry in reused_by_index.items():
                vectors_by_index[index] = entry.vector
                if entry.from_disk_cache:
                    reused_from_disk_indices.add(index)
            reused_count = len(rows)
            embedded_count = 0
        else:
            all_indices = list(range(len(rows)))
            embedded_vectors, active_meta = await self._embed_indices(provider, rows, all_indices)
            for index, vector in zip(all_indices, embedded_vectors, strict=True):
                vectors_by_index[index] = vector
            reused_count = 0
            embedded_count = len(rows)

        all_vectors = [vector for vector in vectors_by_index if vector is not None]
        if len(all_vectors) != len(rows):
            raise ValueError("embedding count does not match chunks")
        if not active_meta.configuration_fingerprint:
            raise ValueError("document embedding configuration fingerprint is required")

        if collection_ready is None:
            collection_ready = await self.client.collection_exists(collection)
        if not collection_ready:
            await self.client.create_collection(
                collection,
                vectors_config=models.VectorParams(
                    size=active_meta.dimension, distance=models.Distance.COSINE
                ),
            )
        info = await self.client.get_collection(collection)
        vector_config = info.config.params.vectors
        if isinstance(vector_config, dict):
            vector_config = vector_config.get("")
        if vector_config is None or vector_config.size != active_meta.dimension:
            raise ValueError("Qdrant collection dimension mismatch")

        points = []
        cache_items: list[tuple[str, str, list[float]]] = []
        for index, (row, row_hash, vector) in enumerate(
            zip(rows, row_hashes, all_vectors, strict=True)
        ):
            chunk_id = str(row["chunk_id"])
            point_id = str(
                uuid.uuid5(
                    uuid.UUID(generation_id),
                    json.dumps([chunk_id, active_meta.fingerprint], separators=(",", ":")),
                )
            )
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "corpus_id": corpus_id,
                        "generation_id": generation_id,
                        "source_id": row["source_id"],
                        "chunk_id": chunk_id,
                        "text_hash": row_hash,
                        "embedding_fingerprint": active_meta.fingerprint,
                        "configuration_fingerprint": active_meta.configuration_fingerprint,
                        "embedding_mode": "document",
                        "declared_mode_pair": list(_DECLARED_MODE_PAIR),
                        "normalized": active_meta.normalized,
                        "model": active_meta.model,
                        "revision": active_meta.revision,
                        "dimension": active_meta.dimension,
                    },
                )
            )
            if self._vector_cache is not None and index not in reused_from_disk_indices:
                cache_items.append((chunk_id, row_hash, vector))

        for offset in range(0, len(points), _UPSERT_BATCH_SIZE):
            await self.client.upsert(
                collection, points[offset : offset + _UPSERT_BATCH_SIZE], wait=True
            )
        if self._vector_cache is not None and cache_items:
            await asyncio.to_thread(self._vector_cache.store, corpus_id, active_meta, cache_items)

        meta = {
            "dimension": active_meta.dimension,
            "model": active_meta.model,
            "revision": active_meta.revision,
            "fingerprint": active_meta.fingerprint,
            "configuration_fingerprint": active_meta.configuration_fingerprint,
            "mode_pair": list(_DECLARED_MODE_PAIR),
            "collection": collection,
            "reused_chunks": reused_count,
            "embedded_chunks": embedded_count,
        }
        self._metadata[(corpus_id, generation_id)] = meta
        return meta

    async def search(self, query: IndexQuery) -> list[IndexCandidate]:
        if query.channel != IndexChannel.dense:
            raise ValueError("dense index only accepts the dense channel")
        if query.context.source_ids == []:
            return []
        provider = self.provider
        batch = await provider.embed([query.text], "query")
        if not batch.configuration_fingerprint:
            raise ValueError("query embedding configuration fingerprint is required")
        collection = self.collection(query.context.corpus_id)
        if not await self.client.collection_exists(collection):
            return []
        conditions: list[Any] = [
            models.FieldCondition(
                key="corpus_id", match=models.MatchValue(value=query.context.corpus_id)
            ),
            models.FieldCondition(
                key="generation_id",
                match=models.MatchValue(value=query.context.generation_id),
            ),
        ]
        if query.context.source_ids is not None:
            conditions.append(
                models.FieldCondition(
                    key="source_id", match=models.MatchAny(any=query.context.source_ids)
                )
            )
        payload_filter = models.Filter(must=conditions)
        points = await self.client.query_points(
            collection,
            query=batch.vectors[0],
            query_filter=payload_filter,
            limit=query.top_k,
            with_payload=True,
        )
        scores = []
        for point in points.points:
            payload = point.payload or {}
            if (
                payload.get("embedding_mode") != "document"
                or payload.get("declared_mode_pair") != _DECLARED_MODE_PAIR
            ):
                raise ValueError(
                    "published document embedding does not declare"
                    " the document-to-query mode pair"
                )
            if not payload.get("embedding_fingerprint"):
                raise ValueError("published document embedding fingerprint is missing")
            if (
                payload.get("configuration_fingerprint") != batch.configuration_fingerprint
                or payload.get("dimension") != batch.dimension
                or payload.get("normalized") != batch.normalized
                or payload.get("model") != batch.model
                or payload.get("revision") != batch.revision
            ):
                raise ValueError(
                    "query embedding does not match published document embedding configuration"
                )
            scores.append((payload["chunk_id"], float(point.score)))
        if points.points:
            await self.client.set_payload(
                collection,
                payload={
                    "query_embedding_fingerprint": batch.fingerprint,
                    "query_embedding_mode": "query",
                },
                points=[point.id for point in points.points],
                wait=True,
            )
        return [
            IndexCandidate(
                chunk_id=chunk_id,
                rank=i,
                raw_score=score,
                score_direction=ScoreDirection.higher,
            )
            for i, (chunk_id, score) in enumerate(scores, 1)
        ]

    async def delete_generation(self, corpus_id: str, generation_id: str) -> None:
        collection = self.collection(corpus_id)
        if await self.client.collection_exists(collection):
            selector = models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="generation_id",
                            match=models.MatchValue(value=generation_id),
                        )
                    ]
                )
            )
            await self.client.delete(collection, points_selector=selector, wait=True)

    async def close(self) -> None:
        await self.client.close()
