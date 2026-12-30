from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from knowledge_weaver.core.budget import BudgetLedger
from knowledge_weaver.indexing.bm25 import TOKENIZER_VERSION, Bm25Index, tokenize
from knowledge_weaver.indexing.dense import QdrantDenseIndex
from knowledge_weaver.indexing.symbol import EntityIndex, SymbolIndex
from knowledge_weaver.models import (
    Budget,
    Chunk,
    ChunkSpan,
    IndexChannel,
    IndexQuery,
    MarkdownLocator,
    QueryContext,
    StructureType,
)
from knowledge_weaver.providers.embedding import LocalQwenEmbeddingProvider
from knowledge_weaver.providers.fake import FakeEmbeddingProvider
from knowledge_weaver.providers.profiles import LocalQwenProfile
from knowledge_weaver.storage.pipeline import PipelineService
from knowledge_weaver.storage.schema import ChunkRow, DocumentRow


@pytest.fixture
def short_tmp_path():
    with TemporaryDirectory(prefix="kwb03-", dir=Path.cwd()) as directory:
        yield Path(directory)


def test_local_qwen_profile_uses_instruction_prefix_by_default() -> None:
    profile = LocalQwenProfile.from_environment(
        {
            "KW_EMBEDDING_BASE_URL": "http://127.0.0.1:18638/v1",
            "KW_EMBEDDING_MODEL": "kw-acceptance-embedding",
        }
    )
    assert profile.query_prefix.startswith("Instruct: Given a web search query")
    assert profile.document_prefix == ""


def _context(
    corpus_id: str, generation_id: str, source_ids: list[str] | None = None
) -> QueryContext:
    return QueryContext(
        corpus_id=corpus_id,
        generation_id=generation_id,
        request_id=str(uuid4()),
        deadline_utc=datetime.now(UTC),
        source_ids=source_ids,
    )


def _run_pure_async(coroutine):
    """Run a coroutine whose implementation performs no awaitable I/O."""
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("local index operation unexpectedly awaited I/O")


class _ConfiguredFakeEmbeddingProvider:
    def __init__(self, dimension: int) -> None:
        self.provider = FakeEmbeddingProvider(dimension)
        self.configuration_fingerprint = f"fake-hash-config-{dimension}-l2"
        self.last_batch = None

    async def embed(self, texts, mode):
        batch = await self.provider.embed(texts, mode)
        self.last_batch = batch.model_copy(
            update={"configuration_fingerprint": self.configuration_fingerprint}
        )
        return self.last_batch


def test_bm25_tokenizer_is_fixed_for_latin_identifiers_and_cjk() -> None:
    assert TOKENIZER_VERSION == "kw-bm25-latin-camel-snake-cjk-char-v1"
    assert tokenize("parseHTTPResponse foo_bar 中文知识") == [
        "parse", "http", "response", "foo", "bar", "中", "文", "知", "识"
    ]


def test_bm25_generation_and_source_filter_precede_top_k(short_tmp_path) -> None:
    corpus, generation = str(uuid4()), str(uuid4())
    source_a, source_b = str(uuid4()), str(uuid4())
    index = Bm25Index(short_tmp_path)
    path = index.build(corpus, generation, [
        {"chunk_id": str(uuid4()), "source_id": source_a, "text": "generation publish facts"},
        {"chunk_id": str(uuid4()), "source_id": source_b, "text": "generation publish facts"},
    ])
    assert (short_tmp_path / corpus / generation / "bm25.json").is_file()
    assert path.endswith("bm25.json")
    results = _run_pure_async(
        index.search(
            IndexQuery(
                channel=IndexChannel.bm25,
                context=_context(corpus, generation, [source_b]),
                text="publish",
                top_k=1,
            )
        )
    )
    assert len(results) == 1
    empty = _run_pure_async(
        index.search(
            IndexQuery(
                channel=IndexChannel.bm25,
                context=_context(corpus, generation, []),
                text="publish",
                top_k=5,
            )
        )
    )
    assert empty == []


def test_symbol_exact_prefix_and_entity_alias_scoping(short_tmp_path) -> None:
    corpus, generation = str(uuid4()), str(uuid4())
    source = str(uuid4())
    chunk_exact, chunk_prefix, chunk_alias = (str(uuid4()) for _ in range(3))
    symbol = SymbolIndex(short_tmp_path)
    symbol.build(corpus, generation, [
        {"chunk_id": chunk_exact, "source_id": source, "name": "pkg.mod.parse"},
        {"chunk_id": chunk_prefix, "source_id": source, "name": "pkg.mod.parser"},
    ])
    results = _run_pure_async(
        symbol.search(
            IndexQuery(
                channel=IndexChannel.symbol,
                context=_context(corpus, generation, [source]),
                text="pkg.mod.par",
                top_k=5,
            )
        )
    )
    assert {item.chunk_id for item in results} == {chunk_exact, chunk_prefix}
    entity = EntityIndex(short_tmp_path)
    entity.build(
        corpus,
        generation,
        [
            {
                "chunk_id": chunk_alias,
                "source_id": source,
                "entity_id": str(uuid4()),
                "canonical_name": "Quartz",
                "namespace": "src-a",
                "identity_key": "a",
                "aliases": ["QZ"],
            },
            {
                "chunk_id": chunk_exact,
                "source_id": source,
                "entity_id": str(uuid4()),
                "canonical_name": "Quartz",
                "namespace": "src-b",
                "identity_key": "b",
                "aliases": ["QZ"],
            },
        ],
    )
    aliases = _run_pure_async(
        entity.search(
            IndexQuery(
                channel=IndexChannel.entity,
                context=_context(corpus, generation, [source]),
                text="qz",
                top_k=5,
            )
        )
    )
    assert {item.chunk_id for item in aliases} == {chunk_exact, chunk_alias}
    filtered = _run_pure_async(
        entity.search(
            IndexQuery(
                channel=IndexChannel.entity,
                context=_context(corpus, generation, []),
                text="qz",
                top_k=5,
            )
        )
    )
    assert filtered == []


@pytest.mark.parametrize(
    "payload_update",
    [
        pytest.param({"dimension": 3}, id="dimension"),
        pytest.param({"model": "different-model"}, id="metadata"),
        pytest.param({"revision": "different-revision"}, id="resolved-revision"),
        pytest.param({"normalized": False}, id="normalization"),
        pytest.param({"configuration_fingerprint": "other-configuration"}, id="configuration"),
        pytest.param({"configuration_fingerprint": None}, id="missing-document-configuration"),
    ],
)
@pytest.mark.asyncio
async def test_dense_search_rejects_published_configuration_mismatch(payload_update) -> None:
    class QueryClient:
        def __init__(self) -> None:
            self.queried = False

        async def collection_exists(self, _collection: str) -> bool:
            return True

        async def query_points(self, *_args, **_kwargs):
            self.queried = True
            payload = {
                "embedding_mode": "document",
                "declared_mode_pair": ["document", "query"],
                "embedding_fingerprint": "full-document-fingerprint",
                "configuration_fingerprint": "fake-hash-config-4-l2",
                "dimension": 4,
                "normalized": True,
                "model": "fake-hash-embedding-v1",
                "revision": "fixed-v1",
                "chunk_id": str(uuid4()),
            }
            payload.update(payload_update)
            return SimpleNamespace(points=[SimpleNamespace(payload=payload, score=0.9)])

        async def close(self) -> None:
            return None

    corpus, generation = str(uuid4()), str(uuid4())
    index = QdrantDenseIndex("http://127.0.0.1:1", _ConfiguredFakeEmbeddingProvider(4))
    client = QueryClient()
    index.client = client
    query = IndexQuery(
        channel=IndexChannel.dense,
        context=_context(corpus, generation),
        text="sample query",
        top_k=1,
    )

    with pytest.raises(
        ValueError, match="does not match published document embedding configuration"
    ):
        await index.search(query)

    assert client.queried
    await index.close()


@pytest.mark.asyncio
async def test_dense_search_rejects_missing_query_configuration_fingerprint() -> None:
    class QueryClient:
        def __init__(self) -> None:
            self.collection_checks = 0

        async def collection_exists(self, _collection: str) -> bool:
            self.collection_checks += 1
            return True

        async def close(self) -> None:
            return None

    index = QdrantDenseIndex("http://127.0.0.1:1", FakeEmbeddingProvider(4))
    client = QueryClient()
    index.client = client
    query = IndexQuery(
        channel=IndexChannel.dense,
        context=_context(str(uuid4()), str(uuid4())),
        text="sample query",
        top_k=1,
    )

    with pytest.raises(ValueError, match="query embedding configuration fingerprint is required"):
        await index.search(query)

    assert client.collection_checks == 0
    await index.close()


@pytest.mark.asyncio
async def test_dense_search_requires_declared_pair_and_persists_both_full_fingerprints() -> None:
    document_fingerprint = "full-document-fingerprint"

    class QueryClient:
        def __init__(self) -> None:
            self.payload_updates = []

        async def collection_exists(self, _collection: str) -> bool:
            return True

        async def query_points(self, *_args, **_kwargs):
            payload = {
                "embedding_mode": "document",
                "declared_mode_pair": ["document", "query"],
                "embedding_fingerprint": document_fingerprint,
                "configuration_fingerprint": "fake-hash-config-4-l2",
                "dimension": 4,
                "normalized": True,
                "model": "fake-hash-embedding-v1",
                "revision": "fixed-v1",
                "chunk_id": str(uuid4()),
            }
            return SimpleNamespace(
                points=[SimpleNamespace(id="point-1", payload=payload, score=0.9)]
            )

        async def set_payload(self, _collection, *, payload, points, wait):
            self.payload_updates.append((payload, points, wait))

        async def close(self) -> None:
            return None

    index = QdrantDenseIndex("http://127.0.0.1:1", _ConfiguredFakeEmbeddingProvider(4))
    client = QueryClient()
    index.client = client
    query = IndexQuery(
        channel=IndexChannel.dense,
        context=_context(str(uuid4()), str(uuid4())),
        text="sample query",
        top_k=1,
    )

    candidates = await index.search(query)

    assert len(candidates) == 1
    assert client.payload_updates == [
        (
            {
                "query_embedding_fingerprint": index.provider.last_batch.fingerprint,
                "query_embedding_mode": "query",
            },
            ["point-1"],
            True,
        )
    ]
    await index.close()


@pytest.mark.asyncio
async def test_dense_publish_persists_document_fingerprints_and_declared_pair() -> None:
    class PublishClient:
        def __init__(self) -> None:
            self.points = []

        async def collection_exists(self, _collection: str) -> bool:
            return False

        async def create_collection(self, *_args, **_kwargs) -> None:
            return None

        async def get_collection(self, _collection: str):
            vectors = SimpleNamespace(size=4)
            return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

        async def upsert(self, _collection, points, *, wait):
            assert wait
            self.points.extend(points)

        async def close(self) -> None:
            return None

    index = QdrantDenseIndex("http://127.0.0.1:1", _ConfiguredFakeEmbeddingProvider(4))
    client = PublishClient()
    index.client = client
    corpus_id, generation_id, chunk_id, source_id = (str(uuid4()) for _ in range(4))

    metadata = await index.publish(
        corpus_id,
        generation_id,
        [{"chunk_id": chunk_id, "source_id": source_id, "text": "published document"}],
    )

    payload = client.points[0].payload
    assert payload["embedding_fingerprint"] == metadata["fingerprint"]
    assert payload["configuration_fingerprint"] == metadata["configuration_fingerprint"]
    assert payload["declared_mode_pair"] == ["document", "query"]
    assert metadata["mode_pair"] == ["document", "query"]
    await index.close()


@pytest.mark.asyncio
async def test_dense_publish_rejects_missing_document_configuration_fingerprint() -> None:
    class PublishClient:
        def __init__(self) -> None:
            self.collection_checks = 0

        async def collection_exists(self, _collection: str) -> bool:
            self.collection_checks += 1
            return False

        async def close(self) -> None:
            return None

    index = QdrantDenseIndex("http://127.0.0.1:1", FakeEmbeddingProvider(4))
    client = PublishClient()
    index.client = client

    with pytest.raises(
        ValueError, match="document embedding configuration fingerprint is required"
    ):
        await index.publish(
            str(uuid4()),
            str(uuid4()),
            [{"chunk_id": str(uuid4()), "source_id": str(uuid4()), "text": "published document"}],
        )

    assert client.collection_checks == 0
    await index.close()


@pytest.mark.asyncio
async def test_dense_search_rejects_undeclared_document_to_query_pair() -> None:
    class QueryClient:
        async def collection_exists(self, _collection: str) -> bool:
            return True

        async def query_points(self, *_args, **_kwargs):
            return SimpleNamespace(points=[SimpleNamespace(payload={
                "embedding_mode": "document",
                "declared_mode_pair": ["document", "rerank"],
                "embedding_fingerprint": "full-document-fingerprint",
                "configuration_fingerprint": "fake-hash-config-4-l2",
                "dimension": 4,
                "normalized": True,
                "model": "fake-hash-embedding-v1",
                "revision": "fixed-v1",
                "chunk_id": str(uuid4()),
            }, score=0.9)])

        async def close(self) -> None:
            return None

    index = QdrantDenseIndex("http://127.0.0.1:1", _ConfiguredFakeEmbeddingProvider(4))
    index.client = QueryClient()
    query = IndexQuery(
        channel=IndexChannel.dense,
        context=_context(str(uuid4()), str(uuid4())),
        text="sample query",
        top_k=1,
    )

    with pytest.raises(ValueError, match="does not declare the document-to-query mode pair"):
        await index.search(query)
    await index.close()


class _InMemoryQdrantClient:
    """Minimal in-memory Qdrant stub supporting scroll, query_points, upsert, and delete."""

    def __init__(self) -> None:
        self.collections: dict[str, int] = {}
        self.points: dict[str, dict[str, SimpleNamespace]] = {}

    async def collection_exists(self, collection: str) -> bool:
        return collection in self.collections

    async def create_collection(self, collection: str, *, vectors_config: Any) -> None:
        self.collections[collection] = int(vectors_config.size)
        self.points.setdefault(collection, {})

    async def get_collection(self, collection: str) -> SimpleNamespace:
        vectors = SimpleNamespace(size=self.collections[collection])
        return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

    async def upsert(self, collection: str, points: list[Any], *, wait: bool) -> None:
        assert wait
        store = self.points.setdefault(collection, {})
        for point in points:
            store[str(point.id)] = SimpleNamespace(
                id=str(point.id),
                vector=list(point.vector),
                payload=dict(point.payload or {}),
            )

    @staticmethod
    def _matches_filter(payload: dict[str, Any], payload_filter: Any) -> bool:
        if payload_filter is None:
            return True
        for condition in payload_filter.must or []:
            value = payload.get(condition.key)
            match = condition.match
            if hasattr(match, "value") and value != match.value:
                return False
            if hasattr(match, "any") and value not in match.any:
                return False
        return True

    async def scroll(
        self,
        *,
        collection_name: str,
        scroll_filter: Any = None,
        limit: int = 10,
        offset: int | None = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> tuple[list[SimpleNamespace], int | None]:
        matched = [
            SimpleNamespace(
                id=point.id,
                payload=dict(point.payload) if with_payload else None,
                vector=list(point.vector) if with_vectors else None,
            )
            for point in self.points.get(collection_name, {}).values()
            if self._matches_filter(point.payload, scroll_filter)
        ]
        start = int(offset or 0)
        page = matched[start : start + limit]
        next_offset = start + limit if start + limit < len(matched) else None
        return page, next_offset

    async def query_points(
        self,
        collection: str,
        *,
        query: list[float],
        query_filter: Any = None,
        limit: int = 10,
        with_payload: bool = True,
    ) -> SimpleNamespace:
        scored: list[SimpleNamespace] = []
        q_norm = math.sqrt(sum(v * v for v in query)) or 1.0
        for point in self.points.get(collection, {}).values():
            if not self._matches_filter(point.payload, query_filter):
                continue
            p_norm = math.sqrt(sum(v * v for v in point.vector)) or 1.0
            dot = sum(a * b for a, b in zip(query, point.vector, strict=True))
            scored.append(
                SimpleNamespace(
                    id=point.id,
                    payload=dict(point.payload) if with_payload else None,
                    score=dot / (q_norm * p_norm),
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return SimpleNamespace(points=scored[:limit])

    async def set_payload(
        self,
        collection: str,
        *,
        payload: dict[str, Any],
        points: list[str],
        wait: bool,
    ) -> None:
        assert wait
        store = self.points.get(collection, {})
        for point_id in points:
            if point_id in store:
                store[point_id].payload.update(payload)

    async def delete(
        self, collection: str, *, points_selector: Any, wait: bool
    ) -> None:
        assert wait
        store = self.points.get(collection, {})
        payload_filter = points_selector.filter
        to_delete = [
            point_id
            for point_id, point in store.items()
            if self._matches_filter(point.payload, payload_filter)
        ]
        for point_id in to_delete:
            del store[point_id]

    async def close(self) -> None:
        return None


class _SpyEmbeddingProvider:
    def __init__(self, dimension: int, *, config_fp: str | None = None) -> None:
        self.provider = FakeEmbeddingProvider(dimension)
        self.configuration_fingerprint = config_fp or f"fake-hash-config-{dimension}-l2"
        self.calls: list[tuple[list[str], str]] = []

    async def embed(self, texts: list[str], mode: str):
        self.calls.append((list(texts), mode))
        batch = await self.provider.embed(texts, mode)
        return batch.model_copy(
            update={"configuration_fingerprint": self.configuration_fingerprint}
        )


@pytest.mark.asyncio
async def test_dense_publish_reuses_unchanged_chunks_and_zero_embeds_on_delete(
    short_tmp_path: Path,
) -> None:
    provider = _SpyEmbeddingProvider(8)
    client = _InMemoryQdrantClient()
    index = QdrantDenseIndex(
        "http://127.0.0.1:1",
        provider,
        cache_dir=short_tmp_path / "indexes",
    )
    index.client = client  # type: ignore[assignment]
    corpus_id = str(uuid4())
    source_a, source_b, source_c = (str(uuid4()) for _ in range(3))
    c1, c2, c3, c4 = (str(uuid4()) for _ in range(4))
    gen1, gen2, gen3 = (str(uuid4()) for _ in range(3))

    row1 = {"chunk_id": c1, "source_id": source_a, "text": "alpha network layer notes"}
    row2 = {"chunk_id": c2, "source_id": source_a, "text": "beta tcp congestion control"}
    row3 = {"chunk_id": c3, "source_id": source_b, "text": "gamma python ast extractor"}
    row4 = {"chunk_id": c4, "source_id": source_c, "text": "delta brand new tiny pdf"}

    meta1 = await index.publish(corpus_id, gen1, [row1, row2, row3])
    assert meta1["reused_chunks"] == 0
    assert meta1["embedded_chunks"] == 3
    assert len(provider.calls) == 1
    assert provider.calls[0][0] == [row1["text"], row2["text"], row3["text"]]

    meta2 = await index.publish(
        corpus_id,
        gen2,
        [row1, row2, row3, row4],
        previous_generation_id=gen1,
        previous_chunk_ids={c1, c2, c3},
        previous_dense_meta=meta1,
    )
    assert meta2["reused_chunks"] == 3
    assert meta2["embedded_chunks"] == 1
    assert len(provider.calls) == 2
    assert provider.calls[1] == ([row4["text"]], "document")

    gen2_hits = await index.search(
        IndexQuery(
            channel=IndexChannel.dense,
            context=_context(corpus_id, gen2),
            text="delta brand new tiny pdf",
            top_k=4,
        )
    )
    assert {item.chunk_id for item in gen2_hits} == {c1, c2, c3, c4}
    assert gen2_hits[0].chunk_id == c4
    embed_calls_before_delete = len(provider.calls)

    meta3 = await index.publish(
        corpus_id,
        gen3,
        [row1, row2, row4],
        previous_generation_id=gen2,
        previous_chunk_ids={c1, c2, c3, c4},
        previous_dense_meta=meta2,
    )
    assert meta3["reused_chunks"] == 3
    assert meta3["embedded_chunks"] == 0
    assert len(provider.calls) == embed_calls_before_delete

    gen3_hits = await index.search(
        IndexQuery(
            channel=IndexChannel.dense,
            context=_context(corpus_id, gen3),
            text="alpha network layer notes",
            top_k=5,
        )
    )
    assert {item.chunk_id for item in gen3_hits} == {c1, c2, c4}
    assert c3 not in {item.chunk_id for item in gen3_hits}

    collection = index.collection(corpus_id)
    gen1_before_cleanup = [
        p for p in client.points[collection].values() if p.payload["generation_id"] == gen1
    ]
    assert len(gen1_before_cleanup) == 3

    await index.delete_generation(corpus_id, gen3)
    remaining_gens = {p.payload["generation_id"] for p in client.points[collection].values()}
    assert remaining_gens == {gen1, gen2}
    await index.close()


@pytest.mark.asyncio
async def test_dense_publish_reuses_legacy_qdrant_points_without_text_hash() -> None:
    provider = _SpyEmbeddingProvider(6)
    client = _InMemoryQdrantClient()
    index = QdrantDenseIndex("http://127.0.0.1:1", provider)
    index.client = client  # type: ignore[assignment]
    corpus_id = str(uuid4())
    source_a, source_b = str(uuid4()), str(uuid4())
    c1, c2, c3 = (str(uuid4()) for _ in range(3))
    gen1, gen2, gen3 = (str(uuid4()) for _ in range(3))

    row1 = {"chunk_id": c1, "source_id": source_a, "text": "legacy indexed chunk one"}
    row2 = {"chunk_id": c2, "source_id": source_a, "text": "legacy indexed chunk two"}
    row3 = {"chunk_id": c3, "source_id": source_b, "text": "freshly added chunk three"}

    meta1 = await index.publish(corpus_id, gen1, [row1, row2])
    collection = index.collection(corpus_id)
    for point in client.points[collection].values():
        point.payload.pop("text_hash", None)

    meta2 = await index.publish(
        corpus_id,
        gen2,
        [row1, row2, row3],
        previous_generation_id=gen1,
        previous_chunk_ids={c1, c2},
        previous_dense_meta=meta1,
    )
    assert meta2["reused_chunks"] == 2
    assert meta2["embedded_chunks"] == 1
    assert provider.calls[-1] == ([row3["text"]], "document")
    gen2_points = [
        p for p in client.points[collection].values() if p.payload["generation_id"] == gen2
    ]
    assert all(
        isinstance(p.payload.get("text_hash"), str) and p.payload["text_hash"]
        for p in gen2_points
    )

    # Without previous_chunk_ids confirmation, legacy points lacking text_hash are re-embedded.
    meta3 = await index.publish(
        corpus_id,
        gen3,
        [row1, row2],
        previous_generation_id=gen1,
    )
    assert meta3["reused_chunks"] == 0
    assert meta3["embedded_chunks"] == 2
    await index.close()


@pytest.mark.asyncio
async def test_dense_publish_fallbacks_on_text_change_corruption_and_profile_switch() -> None:
    provider = _SpyEmbeddingProvider(4)
    client = _InMemoryQdrantClient()
    index = QdrantDenseIndex("http://127.0.0.1:1", provider)
    index.client = client  # type: ignore[assignment]
    corpus_id, source_id = str(uuid4()), str(uuid4())
    c1, c2 = str(uuid4()), str(uuid4())
    gen1, gen2, gen3 = (str(uuid4()) for _ in range(3))

    row1_v1 = {"chunk_id": c1, "source_id": source_id, "text": "original paragraph"}
    row2 = {"chunk_id": c2, "source_id": source_id, "text": "stable paragraph"}
    meta1 = await index.publish(corpus_id, gen1, [row1_v1, row2])
    assert meta1["embedded_chunks"] == 2

    # 1. Text mutation on same chunk_id forces re-embedding of changed chunk only.
    row1_v2 = {"chunk_id": c1, "source_id": source_id, "text": "edited paragraph"}
    meta2 = await index.publish(
        corpus_id,
        gen2,
        [row1_v2, row2],
        previous_generation_id=gen1,
        previous_chunk_ids={c1, c2},
    )
    assert meta2["reused_chunks"] == 1
    assert meta2["embedded_chunks"] == 1
    assert provider.calls[-1] == ([row1_v2["text"]], "document")

    # 2. Corrupted vectors (NaN / unnormalized) in Qdrant fall back to fresh embedding.
    collection = index.collection(corpus_id)
    for point in client.points[collection].values():
        if point.payload["generation_id"] != gen2:
            continue
        if point.payload["chunk_id"] == c1:
            point.vector = [float("nan"), 0.0, 0.0, 0.0]
        else:
            point.vector = [5.0, 0.0, 0.0, 0.0]

    meta3 = await index.publish(
        corpus_id,
        gen3,
        [row1_v2, row2],
        previous_generation_id=gen2,
        previous_chunk_ids={c1, c2},
    )
    assert meta3["reused_chunks"] == 0
    assert meta3["embedded_chunks"] == 2
    await index.close()

    # 3. Switching LocalQwenProfile model invalidates reuse even on 0-new-chunk publish.
    class _FakeEmbeddingTransport:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []

        async def post_json(
            self,
            endpoint_url: str,
            payload: dict[str, Any],
            headers: dict[str, str],
            *,
            timeout_seconds: float,
            local_only: bool = False,
        ) -> dict[str, Any]:
            _ = (endpoint_url, headers, timeout_seconds, local_only)
            self.requests.append(payload)
            inputs = payload["input"]
            return {
                "model": payload["model"],
                "data": [
                    {"index": idx, "embedding": [1.0, 0.0, 0.0, 0.0]}
                    for idx in range(len(inputs))
                ],
            }

    transport = _FakeEmbeddingTransport()
    budget = BudgetLedger(
        Budget(
            deadline_utc=datetime.now(UTC) + timedelta(minutes=5),
            max_steps=1,
            max_tool_calls=50,
            max_llm_calls=50,
            max_total_tokens=100_000,
        )
    )
    profile_v1 = LocalQwenProfile(
        endpoint_url="http://127.0.0.1:56338/v1/embeddings",
        model="qwen-embed-v1",
    )
    profile_v2 = LocalQwenProfile(
        endpoint_url="http://127.0.0.1:56338/v1/embeddings",
        model="qwen-embed-v2",
    )
    qwen_client = _InMemoryQdrantClient()
    qwen_index = QdrantDenseIndex(
        "http://127.0.0.1:1",
        LocalQwenEmbeddingProvider(profile_v1, budget, transport=transport),
    )
    qwen_index.client = qwen_client  # type: ignore[assignment]
    q_corpus, q_source, q_chunk = str(uuid4()), str(uuid4()), str(uuid4())
    q_gen1, q_gen2, q_gen3 = str(uuid4()), str(uuid4()), str(uuid4())
    q_row = {"chunk_id": q_chunk, "source_id": q_source, "text": "loopback embedding chunk"}

    q_meta1 = await qwen_index.publish(q_corpus, q_gen1, [q_row])
    assert len(transport.requests) == 1
    assert q_meta1["model"] == "qwen-embed-v1"

    # Simulate a generation published before the port-independent identity change.
    from knowledge_weaver.providers.embedding import embedding_fingerprints

    old_fp, old_cfg = embedding_fingerprints(
        profile_v1, q_meta1["revision"], q_meta1["dimension"], True,
        "document", legacy_port=56338,
    )
    assert old_cfg != q_meta1["configuration_fingerprint"]
    for point in qwen_client.points[qwen_index.collection(q_corpus)].values():
        point.payload.update(embedding_fingerprint=old_fp, configuration_fingerprint=old_cfg)
    moved = profile_v1.model_copy(update={"endpoint_url": "http://127.0.0.1:18638/v1/embeddings"})
    qwen_index.provider = LocalQwenEmbeddingProvider(moved, budget, transport=transport)
    # No transport requests on migration. New writes use the canonical pair.

    q_meta2 = await qwen_index.publish(
        q_corpus,
        q_gen2,
        [q_row],
        previous_generation_id=q_gen1,
        previous_chunk_ids={q_chunk},
        previous_dense_meta=q_meta1,
    )
    assert len(transport.requests) == 1
    assert q_meta2["fingerprint"] == q_meta1["fingerprint"]
    assert q_meta2["configuration_fingerprint"] == q_meta1["configuration_fingerprint"]
    assert q_meta2["reused_chunks"] == 1
    assert q_meta2["embedded_chunks"] == 0

    # Switched profile model => must re-embed instead of reusing v1 vectors!
    qwen_index.provider = LocalQwenEmbeddingProvider(profile_v2, budget, transport=transport)
    q_meta3 = await qwen_index.publish(
        q_corpus,
        q_gen3,
        [q_row],
        previous_generation_id=q_gen2,
        previous_chunk_ids={q_chunk},
        previous_dense_meta=q_meta2,
    )
    assert len(transport.requests) == 2
    assert q_meta3["model"] == "qwen-embed-v2"
    assert q_meta3["reused_chunks"] == 0
    assert q_meta3["embedded_chunks"] == 1
    await qwen_index.close()

    # 4. Opaque provider (no profile/config attr) switches config while adding a new chunk:
    # live batch metadata mismatch discards stale reused entries and re-embeds all chunks.
    class _OpaqueSwitchableProvider:
        def __init__(self, version_tag: str) -> None:
            self._inner = FakeEmbeddingProvider(4)
            self._version_tag = version_tag
            self.calls: list[list[str]] = []

        async def embed(self, texts: list[str], mode: str):
            self.calls.append(list(texts))
            batch = await self._inner.embed(texts, mode)
            return batch.model_copy(
                update={
                    "revision": self._version_tag,
                    "configuration_fingerprint": f"opaque-cfg-{self._version_tag}",
                }
            )

    opaque_client = _InMemoryQdrantClient()
    opaque_v1 = _OpaqueSwitchableProvider("rev-1")
    opaque_index = QdrantDenseIndex("http://127.0.0.1:1", opaque_v1)
    opaque_index.client = opaque_client  # type: ignore[assignment]
    o_corpus, o_source = str(uuid4()), str(uuid4())
    o_c1, o_c2, o_c3 = (str(uuid4()) for _ in range(3))
    o_gen1, o_gen2 = str(uuid4()), str(uuid4())
    o_r1 = {"chunk_id": o_c1, "source_id": o_source, "text": "opaque chunk one"}
    o_r2 = {"chunk_id": o_c2, "source_id": o_source, "text": "opaque chunk two"}
    o_r3 = {"chunk_id": o_c3, "source_id": o_source, "text": "opaque chunk three"}

    o_meta1 = await opaque_index.publish(o_corpus, o_gen1, [o_r1, o_r2])
    assert o_meta1["revision"] == "rev-1"

    opaque_v2 = _OpaqueSwitchableProvider("rev-2")
    opaque_index.provider = opaque_v2
    o_meta2 = await opaque_index.publish(
        o_corpus,
        o_gen2,
        [o_r1, o_r2, o_r3],
        previous_generation_id=o_gen1,
        previous_chunk_ids={o_c1, o_c2},
        previous_dense_meta=o_meta1,
    )
    assert o_meta2["revision"] == "rev-2"
    assert o_meta2["reused_chunks"] == 0
    assert o_meta2["embedded_chunks"] == 3
    assert sorted(text for batch_texts in opaque_v2.calls for text in batch_texts) == sorted(
        [o_r1["text"], o_r2["text"], o_r3["text"]]
    )
    await opaque_index.close()


@pytest.mark.asyncio
async def test_dense_publish_scrolls_multiple_pages_to_reuse_all_unchanged_chunks() -> None:
    class _PagedQdrantClient(_InMemoryQdrantClient):
        def __init__(self, max_page_size: int) -> None:
            super().__init__()
            self.max_page_size = max_page_size
            self.scroll_calls = 0

        async def scroll(
            self,
            *,
            collection_name: str,
            scroll_filter: Any = None,
            limit: int = 10,
            offset: int | None = None,
            with_payload: bool = True,
            with_vectors: bool = False,
        ) -> tuple[list[SimpleNamespace], int | None]:
            self.scroll_calls += 1
            return await super().scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=min(limit, self.max_page_size),
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors,
            )

    provider = _SpyEmbeddingProvider(4)
    client = _PagedQdrantClient(max_page_size=2)
    index = QdrantDenseIndex("http://127.0.0.1:1", provider)
    index.client = client  # type: ignore[assignment]
    corpus_id, source_id = str(uuid4()), str(uuid4())
    gen1, gen2 = str(uuid4()), str(uuid4())
    rows = [
        {"chunk_id": str(uuid4()), "source_id": source_id, "text": f"paged chunk {idx}"}
        for idx in range(5)
    ]

    meta1 = await index.publish(corpus_id, gen1, rows)
    assert meta1["embedded_chunks"] == 5
    calls_after_gen1 = len(provider.calls)

    meta2 = await index.publish(
        corpus_id,
        gen2,
        rows,
        previous_generation_id=gen1,
        previous_chunk_ids={row["chunk_id"] for row in rows},
        previous_dense_meta=meta1,
    )
    assert client.scroll_calls == 3
    assert meta2["reused_chunks"] == 5
    assert meta2["embedded_chunks"] == 0
    assert len(provider.calls) == calls_after_gen1
    await index.close()


@pytest.mark.asyncio
async def test_dense_publish_uses_sqlite_cache_after_gc_and_recovers_from_corrupt_cache(
    short_tmp_path: Path,
) -> None:
    provider = _SpyEmbeddingProvider(4)
    client = _InMemoryQdrantClient()
    cache_root = short_tmp_path / "indexes"
    index = QdrantDenseIndex("http://127.0.0.1:1", provider, cache_dir=cache_root)
    index.client = client  # type: ignore[assignment]
    corpus_id, source_id = str(uuid4()), str(uuid4())
    c1, c2 = str(uuid4()), str(uuid4())
    gen1, gen2, gen3 = (str(uuid4()) for _ in range(3))
    rows = [
        {"chunk_id": c1, "source_id": source_id, "text": "cached vector one"},
        {"chunk_id": c2, "source_id": source_id, "text": "cached vector two"},
    ]

    meta1 = await index.publish(corpus_id, gen1, rows)
    assert meta1["embedded_chunks"] == 2
    assert len(provider.calls) == 1

    # Simulate GC wiping previous generation points from Qdrant.
    await index.delete_generation(corpus_id, gen1)
    assert client.points[index.collection(corpus_id)] == {}

    meta2 = await index.publish(corpus_id, gen2, rows)
    assert meta2["reused_chunks"] == 2
    assert meta2["embedded_chunks"] == 0
    assert len(provider.calls) == 1

    # Corrupt SQLite cache file and verify publish safely falls back to re-embedding.
    cache_db = cache_root / corpus_id / "dense_vectors.sqlite"
    assert cache_db.is_file()
    cache_db.write_bytes(b"corrupted-not-a-sqlite-file")

    meta3 = await index.publish(corpus_id, gen3, rows)
    assert meta3["reused_chunks"] == 0
    assert meta3["embedded_chunks"] == 2
    assert len(provider.calls) == 2
    await index.close()


@pytest.mark.asyncio
async def test_pipeline_build_indexes_wires_dense_vector_reuse_for_ingest_and_delete(
    short_tmp_path: Path,
) -> None:
    corpus_id = str(uuid4())
    source_a, source_b, source_c = (str(uuid4()) for _ in range(3))
    doc_a, doc_b, doc_c = (str(uuid4()) for _ in range(3))
    c1, c2, c3, c4 = (str(uuid4()) for _ in range(4))
    gen1, gen2, gen3 = (str(uuid4()) for _ in range(3))

    def _chunk_row(chunk_id: str, doc_id: str, text: str) -> SimpleNamespace:
        chunk = Chunk(
            id=chunk_id,
            document_id=doc_id,
            is_leaf=True,
            text=text,
            text_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            spans=[
                ChunkSpan(
                    chunk_start=0,
                    chunk_end=len(text),
                    document_start=0,
                    document_end=len(text),
                    locator=MarkdownLocator(path="doc.md", line_start=1, line_end=1),
                )
            ],
            structure_type=StructureType.paragraph,
            chunker_fingerprint="test-chunker-v1",
        )
        return SimpleNamespace(
            id=chunk.id,
            document_id=doc_id,
            is_leaf=True,
            text=text,
            text_hash=chunk.text_hash,
            payload=chunk.model_dump(mode="json"),
        )

    all_chunk_rows = {
        c1: _chunk_row(c1, doc_a, "existing source a chunk one"),
        c2: _chunk_row(c2, doc_a, "existing source a chunk two"),
        c3: _chunk_row(c3, doc_b, "removable source b chunk"),
        c4: _chunk_row(c4, doc_c, "incremental new source c chunk"),
    }
    all_doc_rows = {
        doc_a: SimpleNamespace(id=doc_a, source_id=source_a),
        doc_b: SimpleNamespace(id=doc_b, source_id=source_b),
        doc_c: SimpleNamespace(id=doc_c, source_id=source_c),
    }

    class _IndexSession:
        def __init__(self, active_chunk_ids: set[str], active_doc_ids: set[str]) -> None:
            self.active_chunk_ids = active_chunk_ids
            self.active_doc_ids = active_doc_ids

        async def scalars(self, statement: Any) -> SimpleNamespace:
            selected = statement.column_descriptions[0]["entity"]
            model = selected if isinstance(selected, type) else selected.class_
            if model is ChunkRow:
                return SimpleNamespace(
                    all=lambda: [all_chunk_rows[cid] for cid in sorted(self.active_chunk_ids)]
                )
            if model is DocumentRow:
                return SimpleNamespace(
                    all=lambda: [all_doc_rows[did] for did in sorted(self.active_doc_ids)]
                )
            raise AssertionError(f"Unexpected query model: {model}")

    index_root = short_tmp_path / "indexes"
    provider = _SpyEmbeddingProvider(8)
    client = _InMemoryQdrantClient()
    pipeline = object.__new__(PipelineService)
    pipeline.bm25 = Bm25Index(index_root)
    pipeline.symbol = SymbolIndex(index_root)
    pipeline.entity = EntityIndex(index_root)
    pipeline.dense = QdrantDenseIndex("http://127.0.0.1:1", provider, cache_dir=index_root)
    pipeline.dense.client = client  # type: ignore[assignment]

    manifest1, fp1 = await PipelineService._build_indexes(
        pipeline,
        _IndexSession({c1, c2, c3}, {doc_a, doc_b}),  # type: ignore[arg-type]
        corpus_id,
        gen1,
        {"chunk": {c1, c2, c3}},
    )
    assert fp1 == manifest1["dense"]["fingerprint"]
    assert manifest1["dense"]["reused_chunks"] == 0
    assert manifest1["dense"]["embedded_chunks"] == 3
    assert len(provider.calls) == 1

    # Incremental ingest of source_c embeds ONLY c4.
    manifest2, fp2 = await PipelineService._build_indexes(
        pipeline,
        _IndexSession({c1, c2, c3, c4}, {doc_a, doc_b, doc_c}),  # type: ignore[arg-type]
        corpus_id,
        gen2,
        {"chunk": {c1, c2, c3, c4}},
        previous_generation_id=gen1,
        previous_chunk_ids={c1, c2, c3},
        previous_dense_meta=manifest1["dense"],
    )
    assert fp2 == fp1
    assert manifest2["dense"]["reused_chunks"] == 3
    assert manifest2["dense"]["embedded_chunks"] == 1
    assert len(provider.calls) == 2
    assert provider.calls[1] == (["incremental new source c chunk"], "document")

    # Deleting source_b triggers ZERO embedding calls!
    manifest3, fp3 = await PipelineService._build_indexes(
        pipeline,
        _IndexSession({c1, c2, c4}, {doc_a, doc_c}),  # type: ignore[arg-type]
        corpus_id,
        gen3,
        {"chunk": {c1, c2, c4}},
        previous_generation_id=gen2,
        previous_chunk_ids={c1, c2, c3, c4},
        previous_dense_meta=manifest2["dense"],
    )
    assert fp3 == fp2
    assert manifest3["dense"]["reused_chunks"] == 3
    assert manifest3["dense"]["embedded_chunks"] == 0
    assert len(provider.calls) == 2
    assert (index_root / corpus_id / gen3 / "bm25.json").is_file()

    collection = pipeline.dense.collection(corpus_id)
    gen3_chunks = {
        p.payload["chunk_id"]
        for p in client.points[collection].values()
        if p.payload["generation_id"] == gen3
    }
    assert gen3_chunks == {c1, c2, c4}
    await pipeline.dense.close()

def test_embedding_ports_do_not_define_model_identity() -> None:
    from knowledge_weaver.providers.embedding import embedding_fingerprints
    from knowledge_weaver.providers.profiles import LocalQwenProfile

    def pair(port: int, prefix: str = "", revision: str = "r1") -> tuple[str, str]:
        profile = LocalQwenProfile(
            endpoint_url=f"http://127.0.0.1:{port}/v1/embeddings",
            model="encoder",
            query_prefix=prefix,
        )
        return embedding_fingerprints(profile, revision, 1024, True, "document")

    assert pair(18638) == pair(56338) == pair(32123)
    assert pair(18638)[1] != pair(32123, prefix="search: ")[1]
    assert pair(18638)[1] != pair(32123, revision="r2")[1]
