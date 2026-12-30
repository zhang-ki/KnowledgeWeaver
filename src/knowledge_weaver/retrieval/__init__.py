"""Generation-scoped multi-channel retrieval and rank fusion for B04."""

from .cache_state import (
    CacheRouteProfile,
    CacheStateController,
    CacheStateOperation,
    CacheStateParticipant,
    CacheStateReceipt,
)
from .hybrid import HybridRetriever, RerankRecord, RetrievalRun
from .indexed import (
    Bm25Retriever,
    DenseRetriever,
    EntityRetriever,
    SymbolRetriever,
)
from .multi_query import (
    FourWayBackedRetriever,
    StoreContextualChunkTextResolver,
    expand_search_queries,
    format_contextual_chunk_text,
    fuse_retrieval_results_rrf,
)
from .rrf import RRF_K, reciprocal_rank_fusion

__all__ = [
    "RRF_K",
    "Bm25Retriever",
    "CacheRouteProfile",
    "CacheStateController",
    "CacheStateOperation",
    "CacheStateParticipant",
    "CacheStateReceipt",
    "DenseRetriever",
    "EntityRetriever",
    "FourWayBackedRetriever",
    "HybridRetriever",
    "RerankRecord",
    "RetrievalRun",
    "StoreContextualChunkTextResolver",
    "SymbolRetriever",
    "expand_search_queries",
    "format_contextual_chunk_text",
    "fuse_retrieval_results_rrf",
    "reciprocal_rank_fusion",
]
