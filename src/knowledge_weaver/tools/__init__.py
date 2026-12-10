"""Extended Agent Function Calling tool registry, workspace reader, and tool handlers."""

from .discovery_and_reading import (
    GetDocumentOutlineTool,
    GrepTextTool,
    ListSourcesTool,
    ReadContextTool,
)
from .evolution_tools import (
    DiffVersionsTool,
    ListSourceRevisionsTool,
    TraceCallGraphTool,
    build_default_extended_tools,
)
from .registry import (
    ExtendedToolHandler,
    ExtendedToolRegistry,
    ToolExecutionContext,
    ToolExecutionResult,
)
from .workspace_reader import (
    DocumentBundle,
    InMemoryWorkspaceReader,
    PostgresWorkspaceReader,
    RevisionSnapshotData,
    WorkspaceReader,
)

__all__ = [
    "DiffVersionsTool",
    "DocumentBundle",
    "ExtendedToolHandler",
    "ExtendedToolRegistry",
    "GetDocumentOutlineTool",
    "GrepTextTool",
    "InMemoryWorkspaceReader",
    "ListSourceRevisionsTool",
    "ListSourcesTool",
    "PostgresWorkspaceReader",
    "ReadContextTool",
    "RevisionSnapshotData",
    "ToolExecutionContext",
    "ToolExecutionResult",
    "TraceCallGraphTool",
    "WorkspaceReader",
    "build_default_extended_tools",
]
