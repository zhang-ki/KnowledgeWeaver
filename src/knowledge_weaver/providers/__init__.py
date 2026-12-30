"""Independent provider adapters and deterministic offline fakes."""

from .embedding import CloudEmbeddingProvider, LocalQwenEmbeddingProvider
from .fake import FakeEmbeddingProvider, FakeGenerationProvider, FakeProvider
from .generation import CloudGenerationProvider
from .local_reranker import (
    LocalChunkTextResolver,
    LocalLlamaReranker,
    LocalLlamaRerankProfile,
)
from .profiles import (
    DEFAULT_QWEN3_QUERY_PREFIX,
    LocalQwenProfile,
    OpenAIChatProfile,
    OpenAIEmbeddingProfile,
    RerankProfile,
)
from .reranking import ChunkTextResolver, CloudReranker
from .tool_calling import (
    ToolCall,
    ToolCallingProvider,
    ToolChatRequest,
    ToolChatResult,
    ToolSpec,
)

__all__ = [
    "DEFAULT_QWEN3_QUERY_PREFIX",
    "ChunkTextResolver",
    "CloudEmbeddingProvider",
    "CloudGenerationProvider",
    "CloudReranker",
    "FakeEmbeddingProvider",
    "FakeGenerationProvider",
    "FakeProvider",
    "LocalChunkTextResolver",
    "LocalLlamaRerankProfile",
    "LocalLlamaReranker",
    "LocalQwenEmbeddingProvider",
    "LocalQwenProfile",
    "OpenAIChatProfile",
    "OpenAIEmbeddingProfile",
    "RerankProfile",
    "ToolCall",
    "ToolCallingProvider",
    "ToolChatRequest",
    "ToolChatResult",
    "ToolSpec",
]
