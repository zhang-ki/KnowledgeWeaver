from __future__ import annotations

import ast
import bisect
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath

from knowledge_weaver.core.ids import chunk_id, deterministic_id, sha256_text
from knowledge_weaver.models import (
    Block,
    BlockKind,
    Chunk,
    ChunkConfig,
    ChunkSpan,
    Document,
    DocxLocator,
    Locator,
    MarkdownLocator,
    PythonLocator,
    StructureType,
)

from .tables import CellRange, render_table_cells
from .text_coordinates import TextCoordinates

DEFAULT_MAX_LEAF_CHUNKS = 10_000

B08_RETRIEVAL_CHUNK_CONFIG = ChunkConfig(
    target_chars=560,
    max_chars=900,
    overlap_chars=160,
    fingerprint="kw-chunker-b08-v2",
)

_SENTENCE_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ". ",
    "! ",
    "? ",
    "; ",
    "，",
    ", ",
    " ",
    "\t",
)
_PUNCT_KEEP_WITH_LEFT: frozenset[str] = frozenset({"。", "！", "？", "；", "，"})
_MAX_SECTION_PARENT_CHARS = 4_800


class ChunkLimitExceeded(ValueError):
    """Raised instead of silently truncating a source that exceeds its leaf limit."""



@dataclass(frozen=True)
class _SpanSlice:
    text: str
    spans: tuple[ChunkSpan, ...]
    path_component: str


class StructuralChunker:
    """Create deterministic parent/leaf chunks while retaining source-backed spans."""

    def __init__(
        self,
        max_leaf_chunks: int = DEFAULT_MAX_LEAF_CHUNKS,
        *,
        sentence_aware: bool = False,
        section_parents: bool = False,
    ) -> None:
        if max_leaf_chunks < 1:
            raise ValueError("max_leaf_chunks must be positive")
        self.max_leaf_chunks = max_leaf_chunks
        self.sentence_aware = sentence_aware
        self.section_parents = section_parents

    def split(self, document: Document, config: ChunkConfig) -> list[Chunk]:
        return self.split_many([document], config)[0]

    def split_many(
        self, documents: list[Document], config: ChunkConfig
    ) -> list[list[Chunk]]:
        results: list[list[Chunk]] = []
        total_leaves = 0
        for document in documents:
            chunks = self._split_document(document, config)
            total_leaves += sum(1 for chunk in chunks if chunk.is_leaf)
            if total_leaves > self.max_leaf_chunks:
                raise ChunkLimitExceeded(
                    f"Chunking produced more than the {self.max_leaf_chunks}-leaf source limit."
                )
            results.append(chunks)
        leaf_groups: dict[str, list[tuple[int, int]]] = {}
        for document_index, chunks in enumerate(results):
            for chunk_index, chunk in enumerate(chunks):
                if chunk.is_leaf:
                    leaf_groups.setdefault(chunk.text_hash, []).append(
                        (document_index, chunk_index)
                    )

        for text_hash, positions in leaf_groups.items():
            if len(positions) < 2:
                continue
            group_id = deterministic_id("duplicate_group", {"text_hash": text_hash})
            for document_index, chunk_index in positions:
                results[document_index][chunk_index] = results[document_index][
                    chunk_index
                ].model_copy(update={"duplicate_group": group_id})
        leaf_count = sum(
            1 for chunks in results for chunk in chunks if chunk.is_leaf
        )
        if leaf_count > self.max_leaf_chunks:
            raise ChunkLimitExceeded(
                f"Chunking produced {leaf_count} leaf chunks; limit is {self.max_leaf_chunks}."
            )
        return results

    def _split_document(self, document: Document, config: ChunkConfig) -> list[Chunk]:
        if PurePosixPath(document.relative_path).suffix.casefold() == ".txt":
            config = config.model_copy(
                update={"fingerprint": sha256_text(f"{config.fingerprint}:txt-windows-v1")}
            )
        blocks = sorted(
            document.blocks,
            key=lambda block: (block.start, -(block.end - block.start), block.id),
        )
        block_by_qualname = {
            locator.qualname: block
            for block in blocks
            if isinstance((locator := block.locator), PythonLocator)
            and locator.qualname is not None
            and "::<" not in locator.qualname
        }
        parent_block_ids: dict[str, str] = {}
        child_ids: dict[str, list[str]] = {}
        for block in blocks:
            parent_qualname = _python_parent_qualname(block)
            if parent_qualname is None:
                continue
            parent = block_by_qualname.get(parent_qualname)
            if parent is None or parent.id == block.id:
                continue
            parent_block_ids[block.id] = parent.id
            child_ids.setdefault(parent.id, []).append(block.id)

        is_parent = {
            block.id: bool(child_ids.get(block.id)) or len(block.text) > config.max_chars
            for block in blocks
        }
        block_chunk_ids: dict[str, str] = {}
        for block in blocks:
            path = ["block", block.id, "parent"] if is_parent[block.id] else ["block", block.id]
            block_chunk_ids[block.id] = chunk_id(
                document.id,
                path,
                config.fingerprint,
                sha256_text(block.text),
            )

        section_parent_by_block: dict[str, str] = {}
        section_parent_chunks: dict[str, Chunk] = {}
        if self.section_parents:
            section_parent_by_block, section_parent_chunks = self._build_section_parents(
                document, blocks, config
            )

        output: list[Chunk] = []
        leaf_count = 0
        emitted_section_parents: set[str] = set()

        def append_chunk(chunk: Chunk) -> None:
            nonlocal leaf_count
            if chunk.is_leaf:
                leaf_count += 1
                if leaf_count > self.max_leaf_chunks:
                    raise ChunkLimitExceeded(
                        f"Chunking produced more than the {self.max_leaf_chunks}-leaf"
                        " document limit."
                    )
            output.append(chunk)

        for block in blocks:
            sec_parent_id = section_parent_by_block.get(block.id)
            if sec_parent_id is not None and sec_parent_id not in emitted_section_parents:
                emitted_section_parents.add(sec_parent_id)
                append_chunk(section_parent_chunks[sec_parent_id])
            parent_block_id = parent_block_ids.get(block.id)
            parent_id = (
                block_chunk_ids.get(parent_block_id)
                if parent_block_id
                else sec_parent_id
            )
            block_has_children = bool(child_ids.get(block.id))
            block_is_parent = is_parent[block.id]

            if block_is_parent:
                append_chunk(
                    self._make_chunk(
                        document,
                        block,
                        text=block.text,
                        spans=self._block_spans(block),
                        parent_id=parent_id,
                        is_leaf=False,
                        path=["block", block.id, "parent"],
                        config=config,
                    )
                )
                if not block_has_children and len(block.text) > config.max_chars:
                    for leaf in self._split_oversized_block(
                        document, block, config, block_chunk_ids[block.id]
                    ):
                        append_chunk(leaf)
                continue

            append_chunk(
                self._make_chunk(
                    document,
                    block,
                    text=block.text,
                    spans=self._block_spans(block),
                    parent_id=parent_id,
                    is_leaf=True,
                    path=["block", block.id],
                    config=config,
                )
            )

        self._append_uncovered_python_leaves(
            document,
            blocks,
            child_ids,
            block_chunk_ids,
            output,
            append_chunk,
            config,
        )
        self._coalesce_python_sibling_leaves(
            document,
            blocks,
            child_ids,
            block_chunk_ids,
            output,
            config,
        )
        leaf_count = sum(1 for chunk in output if chunk.is_leaf)
        if leaf_count > self.max_leaf_chunks:
            raise ChunkLimitExceeded(
                f"Chunking produced {leaf_count} leaf chunks; limit is {self.max_leaf_chunks}."
            )
        return output

    def _coalesce_python_sibling_leaves(
        self,
        document: Document,
        blocks: list[Block],
        child_ids: dict[str, list[str]],
        block_chunk_ids: dict[str, str],
        output: list[Chunk],
        config: ChunkConfig,
    ) -> None:
        parent_blocks = sorted(
            (
                block
                for block in blocks
                if child_ids.get(block.id) and isinstance(block.locator, PythonLocator)
            ),
            key=lambda block: (block.end - block.start, block.start, block.id),
        )
        block_by_id = {block.id: block for block in blocks}
        block_id_by_chunk_id = {
            chunk_id: block_id for block_id, chunk_id in block_chunk_ids.items()
        }
        parent_by_block_id = {
            child_id: parent_id
            for parent_id, children in child_ids.items()
            for child_id in children
        }
        remove_ids: set[str] = set()
        replacements: list[Chunk] = []

        def direct_symbol_branch(chunk: Chunk, parent_block_id: str) -> str | None:
            owner_block_id = block_id_by_chunk_id.get(chunk.id) or block_id_by_chunk_id.get(
                chunk.parent_id or ""
            )
            while owner_block_id is not None and owner_block_id != parent_block_id:
                owner_parent_id = parent_by_block_id.get(owner_block_id)
                if owner_parent_id == parent_block_id:
                    owner = block_by_id[owner_block_id]
                    locator = owner.locator
                    if (
                        isinstance(locator, PythonLocator)
                        and locator.qualname is not None
                        and "::<" not in locator.qualname
                        and locator.qualname != "<module>"
                    ):
                        return owner_block_id
                    return None
                owner_block_id = owner_parent_id
            return None

        for block in parent_blocks:
            if (
                not isinstance(block.locator, PythonLocator)
                or block.locator.qualname == "<module>"
            ):
                continue
            parent_chunk_id = block_chunk_ids[block.id]
            descendant_block_ids: set[str] = set()
            pending_block_ids = list(child_ids.get(block.id, ()))
            while pending_block_ids:
                child_block_id = pending_block_ids.pop()
                if child_block_id in descendant_block_ids:
                    continue
                descendant_block_ids.add(child_block_id)
                pending_block_ids.extend(child_ids.get(child_block_id, ()))
            descendant_chunk_ids = {
                block_chunk_ids[block_id] for block_id in descendant_block_ids
            }
            siblings = sorted(
                (
                    chunk
                    for chunk in output
                    if chunk.is_leaf
                    and (
                        chunk.parent_id == parent_chunk_id
                        or chunk.id in descendant_chunk_ids
                        or chunk.parent_id in descendant_chunk_ids
                    )
                    and len(chunk.spans) == 1
                    and isinstance(chunk.spans[0].locator, PythonLocator)
                    and chunk.spans[0].chunk_start == 0
                    and chunk.spans[0].chunk_end == len(chunk.text)
                    and document.normalized_text[
                        chunk.spans[0].document_start : chunk.spans[0].document_end
                    ]
                    == chunk.text
                ),
                key=lambda chunk: (
                    chunk.spans[0].document_start,
                    chunk.spans[0].document_end,
                    chunk.id,
                ),
            )
            if len(siblings) < 2:
                continue

            groups: list[list[Chunk]] = []
            current: list[Chunk] = []
            for chunk in siblings:
                span = chunk.spans[0]
                if current:
                    previous_end = current[-1].spans[0].document_end
                    gap = document.normalized_text[previous_end : span.document_start]
                    branches = {
                        branch
                        for item in current
                        if (branch := direct_symbol_branch(item, block.id)) is not None
                    }
                    next_branch = direct_symbol_branch(chunk, block.id)
                    crosses_sibling_symbols = (
                        next_branch is not None
                        and branches
                        and next_branch not in branches
                    )
                    if (
                        span.document_start < previous_end
                        or gap.strip()
                        or crosses_sibling_symbols
                    ):
                        groups.append(current)
                        current = []
                current.append(chunk)
            if current:
                groups.append(current)

            for group in groups:
                if len(group) < 2:
                    continue
                windows: list[list[Chunk]] = []
                window: list[Chunk] = []
                for chunk in group:
                    if (
                        window
                        and chunk.spans[0].document_end
                        - window[0].spans[0].document_start
                        > config.max_chars
                    ):
                        windows.append(window)
                        window = []
                    window.append(chunk)
                if window:
                    windows.append(window)

                for window in windows:
                    if len(window) < 2:
                        continue
                    group_ids = {chunk.id for chunk in window}
                    source_start = window[0].spans[0].document_start
                    source_end = window[-1].spans[0].document_end
                    group_text = document.normalized_text[source_start:source_end]
                    if len(group_text) > config.max_chars:
                        continue
                    overlaps_other_leaf = any(
                        chunk.is_leaf
                        and chunk.id not in group_ids
                        and any(
                            span.document_start < source_end
                            and source_start < span.document_end
                            for span in chunk.spans
                        )
                        for chunk in output
                    )
                    if overlaps_other_leaf:
                        continue

                    replacements.append(
                        self._make_chunk(
                            document,
                            block,
                            text=group_text,
                            spans=[
                                ChunkSpan(
                                    chunk_start=0,
                                    chunk_end=len(group_text),
                                    document_start=source_start,
                                    document_end=source_end,
                                    locator=_python_locator_for_range(
                                        document, block, source_start, source_end
                                    ),
                                )
                            ],
                            parent_id=parent_chunk_id,
                            is_leaf=True,
                            path=[
                                "block",
                                block.id,
                                "leaf",
                                f"source:{source_start}",
                                "0",
                            ],
                            config=config,
                        )
                    )
                    remove_ids.update(group_ids)

            if remove_ids:
                output[:] = [chunk for chunk in output if chunk.id not in remove_ids]
                output.extend(replacements)
                remove_ids.clear()
                replacements.clear()

    def _append_uncovered_python_leaves(
        self,
        document: Document,
        blocks: list[Block],
        child_ids: dict[str, list[str]],
        block_chunk_ids: dict[str, str],
        output: list[Chunk],
        append_chunk: Callable[[Chunk], None],
        config: ChunkConfig,
    ) -> None:
        leaf_intervals = sorted(
            (span.document_start, span.document_end)
            for chunk in output
            if chunk.is_leaf
            for span in chunk.spans
        )
        prefix_max_end: list[int] = []
        max_end = -1
        for _start, end in leaf_intervals:
            max_end = max(max_end, end)
            prefix_max_end.append(max_end)
        parent_blocks = sorted(
            (
                block
                for block in blocks
                if child_ids.get(block.id) and isinstance(block.locator, PythonLocator)
            ),
            key=lambda block: (block.end - block.start, block.start, block.id),
        )

        for block in parent_blocks:
            parent_chunk_id = block_chunk_ids[block.id]
            uncovered = _uncovered_ranges(
                block.start, block.end, leaf_intervals, prefix_max_end
            )
            for source_start, source_end in uncovered:
                gap_text = document.normalized_text[source_start:source_end]
                if not gap_text.strip():
                    continue
                ranges = _natural_ranges(
                    gap_text,
                    config,
                    self.max_leaf_chunks,
                    sentence_aware=self.sentence_aware,
                )
                for index, (local_start, local_end) in enumerate(ranges):
                    leaf_start = source_start + local_start
                    leaf_end = source_start + local_end
                    text = document.normalized_text[leaf_start:leaf_end]
                    append_chunk(
                        self._make_chunk(
                            document,
                            block,
                            text=text,
                            spans=[
                                ChunkSpan(
                                    chunk_start=0,
                                    chunk_end=len(text),
                                    document_start=leaf_start,
                                    document_end=leaf_end,
                                    locator=_python_locator_for_range(
                                        document, block, leaf_start, leaf_end
                                    ),
                                )
                            ],
                            parent_id=parent_chunk_id,
                            is_leaf=True,
                            path=[
                                "block",
                                block.id,
                                "leaf",
                                f"source:{leaf_start}",
                                str(index),
                            ],
                            config=config,
                        )
                    )
                    _insert_coverage_interval(
                        (leaf_start, leaf_end), leaf_intervals, prefix_max_end
                    )

    def _block_spans(self, block: Block) -> list[ChunkSpan]:
        if block.kind is BlockKind.table and block.table_cells:
            rendered, cell_ranges = render_table_cells(block.table_cells)
            if rendered != block.text:
                raise ValueError("table cells do not reproduce the table block text")
            return [
                ChunkSpan(
                    chunk_start=cell.start,
                    chunk_end=cell.end,
                    document_start=block.start + cell.start,
                    document_end=block.start + cell.end,
                    locator=_cell_locator(block.locator, cell),
                )
                for cell in cell_ranges
            ]
        if not block.text:
            return []
        return [
            ChunkSpan(
                chunk_start=0,
                chunk_end=len(block.text),
                document_start=block.start,
                document_end=block.end,
                locator=block.locator,
            )
        ]

    def _build_section_parents(
        self,
        document: Document,
        blocks: list[Block],
        config: ChunkConfig,
    ) -> tuple[dict[str, str], dict[str, Chunk]]:
        """Group non-Python heading + body blocks under a section-level parent chunk (P1-5)."""
        if not blocks or any(isinstance(b.locator, PythonLocator) for b in blocks):
            return {}, {}
        parent_by_block: dict[str, str] = {}
        parent_chunks: dict[str, Chunk] = {}
        idx = 0
        while idx < len(blocks):
            head = blocks[idx]
            if head.kind is not BlockKind.heading or not head.heading_path:
                idx += 1
                continue
            head_prefix = tuple(head.heading_path)
            member_blocks: list[Block] = [head]
            sec_end = head.end
            j = idx + 1
            while j < len(blocks):
                cand = blocks[j]
                if cand.kind is BlockKind.heading:
                    break
                cand_hp = tuple(cand.heading_path)
                if cand_hp[: len(head_prefix)] != head_prefix:
                    break
                if (
                    getattr(head.locator, "kind", None) == "pdf"
                    and getattr(cand.locator, "page", None) != getattr(head.locator, "page", None)
                ):
                    break
                if cand.end - head.start > _MAX_SECTION_PARENT_CHARS:
                    break
                member_blocks.append(cand)
                sec_end = max(sec_end, cand.end)
                j += 1
            if len(member_blocks) >= 2 and sec_end > head.start:
                sec_text = document.normalized_text[head.start : sec_end]
                if sec_text.strip():
                    sec_path = ["section", head.id, "parent"]
                    sec_chunk = self._make_chunk(
                        document,
                        head,
                        text=sec_text,
                        spans=[
                            ChunkSpan(
                                chunk_start=0,
                                chunk_end=len(sec_text),
                                document_start=head.start,
                                document_end=sec_end,
                                locator=_slice_locator(document, head, head.start, sec_end),
                            )
                        ],
                        parent_id=None,
                        is_leaf=False,
                        path=sec_path,
                        config=config,
                    )
                    parent_chunks[sec_chunk.id] = sec_chunk
                    for mb in member_blocks:
                        parent_by_block[mb.id] = sec_chunk.id
            idx = j
        return parent_by_block, parent_chunks

    def _split_oversized_block(
        self,
        document: Document,
        block: Block,
        config: ChunkConfig,
        parent_id: str,
    ) -> list[Chunk]:
        if block.kind is BlockKind.table and block.table_cells:
            slices = _table_slices(
                block,
                config,
                self.max_leaf_chunks,
                sentence_aware=self.sentence_aware,
            )
        else:
            slices = _plain_slices(
                document,
                block,
                config,
                self.max_leaf_chunks,
                sentence_aware=self.sentence_aware,
            )
        leaves: list[Chunk] = []
        for index, item in enumerate(slices):
            if not item.text:
                continue
            leaves.append(
                self._make_chunk(
                    document,
                    block,
                    text=item.text,
                    spans=list(item.spans),
                    parent_id=parent_id,
                    is_leaf=True,
                    path=["block", block.id, "leaf", item.path_component, str(index)],
                    config=config,
                )
            )
        return leaves

    def _make_chunk(
        self,
        document: Document,
        block: Block,
        *,
        text: str,
        spans: list[ChunkSpan],
        parent_id: str | None,
        is_leaf: bool,
        path: list[str],
        config: ChunkConfig,
    ) -> Chunk:
        text_hash = sha256_text(text)
        locator = block.locator
        qualname = locator.qualname if isinstance(locator, PythonLocator) else None
        if qualname and "::<" in qualname:
            qualname = qualname.split("::<", 1)[0]
        structure_type = {
            BlockKind.heading: StructureType.heading,
            BlockKind.paragraph: StructureType.paragraph,
            BlockKind.table: StructureType.table,
            BlockKind.code: StructureType.code,
        }[block.kind]
        return Chunk(
            id=chunk_id(document.id, path, config.fingerprint, text_hash),
            document_id=document.id,
            parent_id=parent_id,
            is_leaf=is_leaf,
            text=text,
            text_hash=text_hash,
            spans=spans,
            structure_type=structure_type,
            qualname=qualname,
            heading_path=list(block.heading_path),
            chunker_fingerprint=config.fingerprint,
        )


def _python_parent_qualname(block: Block) -> str | None:
    locator = block.locator
    if not isinstance(locator, PythonLocator) or not locator.qualname:
        return None
    qualname = locator.qualname
    marker = qualname.find("::<")
    if marker >= 0:
        return qualname[:marker]
    if qualname == "<module>":
        return None
    if "." in qualname:
        return qualname.rsplit(".", 1)[0]
    return "<module>"


def _cell_locator(locator: Locator, cell: CellRange) -> Locator:
    if isinstance(locator, DocxLocator):
        return DocxLocator(
            block=locator.block,
            table=locator.table,
            row=cell.row,
            cell=cell.column,
        )
    return locator


def _table_slices(
    block: Block,
    config: ChunkConfig,
    max_leaf_chunks: int,
    *,
    sentence_aware: bool = False,
) -> list[_SpanSlice]:
    rendered, cell_ranges = render_table_cells(block.table_cells)
    if rendered != block.text:
        raise ValueError("table cells do not reproduce the table block text")
    row_parts: dict[int, list[tuple[CellRange, Locator, str]]] = {}
    for cell in cell_ranges:
        cell_text = block.text[cell.start : cell.end]
        for start, end in _natural_ranges(
            cell_text, config, max_leaf_chunks, sentence_aware=sentence_aware
        ):
            clipped = CellRange(
                row=cell.row,
                column=cell.column,
                start=cell.start + start,
                end=cell.start + end,
            )
            row_parts.setdefault(cell.row, []).append(
                (clipped, _cell_locator(block.locator, cell), cell_text[start:end])
            )

    result: list[_SpanSlice] = []
    for row in sorted(row_parts):
        buffer: list[str] = []
        spans: list[ChunkSpan] = []
        cursor = 0
        group_index = 0
        previous_column: int | None = None

        def flush(current_row: int = row) -> None:
            nonlocal buffer, spans, cursor, group_index, previous_column
            if buffer:
                result.append(
                    _SpanSlice(
                        text="".join(buffer),
                        spans=tuple(spans),
                        path_component=f"row:{current_row}:group:{group_index}",
                    )
                )
                group_index += 1
                if len(result) > max_leaf_chunks:
                    raise ChunkLimitExceeded(
                        f"Table chunking exceeded the {max_leaf_chunks}-leaf limit."
                    )
            buffer = []
            spans = []
            cursor = 0
            previous_column = None

        for cell, locator, text in row_parts[row]:
            prefix = "\t" if buffer and cell.column != previous_column else ""
            if buffer and cursor + len(prefix) + len(text) > config.max_chars:
                flush()
                prefix = ""
            buffer.append(prefix)
            cursor += len(prefix)
            chunk_start = cursor
            buffer.append(text)
            cursor += len(text)
            spans.append(
                ChunkSpan(
                    chunk_start=chunk_start,
                    chunk_end=cursor,
                    document_start=block.start + cell.start,
                    document_end=block.start + cell.end,
                    locator=locator,
                )
            )
            previous_column = cell.column
        flush()
    return result


def _plain_slices(
    document: Document,
    block: Block,
    config: ChunkConfig,
    max_leaf_chunks: int,
    *,
    sentence_aware: bool = False,
) -> list[_SpanSlice]:
    if isinstance(block.locator, PythonLocator):
        statement_ranges = _python_statement_ranges(document, block)
        if statement_ranges:
            result: list[_SpanSlice] = []
            for start, end in statement_ranges:
                text = document.normalized_text[start:end]
                if len(text) <= config.max_chars:
                    ranges = [(start, end)]
                else:
                    ranges = [
                        (start + left, start + right)
                        for left, right in _natural_ranges(
                            text, config, max_leaf_chunks, sentence_aware=sentence_aware
                        )
                    ]
                for left, right in ranges:
                    slice_text = document.normalized_text[left:right]
                    locator = _python_locator_for_range(document, block, left, right)
                    result.append(
                        _SpanSlice(
                            text=slice_text,
                            spans=(
                                ChunkSpan(
                                    chunk_start=0,
                                    chunk_end=len(slice_text),
                                    document_start=left,
                                    document_end=right,
                                    locator=locator,
                                ),
                            ),
                            path_component=f"source:{left}",
                        )
                    )
                    if len(result) > max_leaf_chunks:
                        raise ChunkLimitExceeded(
                            f"Code chunking exceeded the {max_leaf_chunks}-leaf limit."
                        )
            if result:
                return result

    coordinates = (
        TextCoordinates.from_text(document.normalized_text)
        if PurePosixPath(document.relative_path).suffix.casefold() == ".txt"
        else None
    )
    ranges = (
        _txt_ranges(len(block.text), config, max_leaf_chunks)
        if coordinates is not None
        else _natural_ranges(
            block.text, config, max_leaf_chunks, sentence_aware=sentence_aware
        )
    )
    result = []
    for left, right in ranges:
        slice_text = block.text[left:right]
        document_start = block.start + left
        document_end = block.start + right
        result.append(
            _SpanSlice(
                text=slice_text,
                spans=(
                    ChunkSpan(
                        chunk_start=0,
                        chunk_end=len(slice_text),
                        document_start=document_start,
                        document_end=document_end,
                        locator=_slice_locator(
                            document, block, document_start, document_end, coordinates
                        ),
                    ),
                ),
                path_component=f"source:{document_start}",
            )
        )
        if len(result) > max_leaf_chunks:
            raise ChunkLimitExceeded(
                f"Block chunking exceeded the {max_leaf_chunks}-leaf limit."
            )
    return result


def _python_statement_ranges(document: Document, block: Block) -> list[tuple[int, int]]:
    try:
        tree = ast.parse(document.normalized_text, type_comments=True)
    except SyntaxError:
        return []
    line_starts = _line_starts(document.normalized_text)
    matching: ast.AST | None = None
    for node in ast.walk(tree):
        start, end = _ast_node_range(
            node,
            document.normalized_text,
            line_starts,
            include_decorators=isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ),
        )
        if start == block.start and end == block.end:
            matching = node
            break
    if matching is None:
        return []
    children = sorted(
        _ast_child_statements(matching),
        key=lambda item: _ast_node_range(item, document.normalized_text, line_starts)[0],
    )
    if not children:
        return []
    ranges: list[tuple[int, int]] = []
    cursor = block.start
    for child in children:
        child_start, child_end = _ast_node_range(
            child, document.normalized_text, line_starts, include_decorators=True
        )
        if child_start > cursor and document.normalized_text[cursor:child_start].strip():
            ranges.append((cursor, child_start))
        if child_end > child_start:
            ranges.append((child_start, child_end))
        cursor = max(cursor, child_end)
    if cursor < block.end and document.normalized_text[cursor : block.end].strip():
        ranges.append((cursor, block.end))
    return [(start, end) for start, end in ranges if end > start]


def _uncovered_ranges(
    start: int,
    end: int,
    covered_ranges: list[tuple[int, int]],
    prefix_max_end: list[int],
) -> list[tuple[int, int]]:
    uncovered: list[tuple[int, int]] = []
    cursor = start
    first = bisect.bisect_right(prefix_max_end, start)
    stop = bisect.bisect_left(covered_ranges, (end, -1))
    for left, right in covered_ranges[first:stop]:
        if left > cursor:
            uncovered.append((cursor, left))
        cursor = max(cursor, right)
        if cursor >= end:
            break
    if cursor < end:
        uncovered.append((cursor, end))
    return uncovered


def _insert_coverage_interval(
    interval: tuple[int, int],
    covered_ranges: list[tuple[int, int]],
    prefix_max_end: list[int],
) -> None:
    index = bisect.bisect_left(covered_ranges, interval)
    covered_ranges.insert(index, interval)
    prefix_max_end.insert(index, 0)
    max_end = prefix_max_end[index - 1] if index else -1
    for current in range(index, len(covered_ranges)):
        previous_prefix = prefix_max_end[current]
        max_end = max(max_end, covered_ranges[current][1])
        prefix_max_end[current] = max_end
        if current > index and max_end == previous_prefix:
            break


def _ast_child_statements(node: ast.AST) -> list[ast.stmt]:
    children: list[ast.stmt] = []
    for field in ("body", "orelse", "finalbody"):
        value = getattr(node, field, None)
        if isinstance(value, list):
            children.extend(item for item in value if isinstance(item, ast.stmt))
    for field in ("handlers", "cases"):
        value = getattr(node, field, None)
        if isinstance(value, list):
            for child in value:
                body = getattr(child, "body", None)
                if isinstance(body, list):
                    children.extend(item for item in body if isinstance(item, ast.stmt))
    return children


def _ast_node_range(
    node: ast.AST,
    text: str,
    line_starts: list[int],
    *,
    include_decorators: bool = False,
) -> tuple[int, int]:
    start_line = getattr(node, "lineno", None)
    start_col = getattr(node, "col_offset", None)
    end_line = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if (
        start_line is None
        or start_col is None
        or end_line is None
        or end_col is None
    ):
        return -1, -1
    if include_decorators:
        decorators = getattr(node, "decorator_list", [])
        if decorators:
            first = min(decorators, key=lambda item: getattr(item, "lineno", start_line))
            start_line = getattr(first, "lineno", start_line)
            start_col = getattr(first, "col_offset", start_col)
    return (
        _ast_offset(text, line_starts, int(start_line), int(start_col)),
        _ast_offset(text, line_starts, int(end_line), int(end_col)),
    )


def _ast_offset(text: str, line_starts: list[int], line: int, byte_column: int) -> int:
    if line < 1 or line > len(line_starts):
        return -1
    start = line_starts[line - 1]
    end = line_starts[line] if line < len(line_starts) else len(text)
    line_text = text[start:end].rstrip("\r\n")
    encoded = line_text.encode("utf-8")
    if byte_column > len(encoded):
        return -1
    try:
        return start + len(encoded[:byte_column].decode("utf-8"))
    except UnicodeDecodeError:
        return -1


def _python_locator_for_range(
    document: Document, block: Block, start: int, end: int
) -> PythonLocator:
    locator = block.locator
    if not isinstance(locator, PythonLocator):
        raise TypeError("Python locator required")
    starts = _line_starts(document.normalized_text)
    start_line, start_col = _line_and_column(starts, start)
    end_line, end_col = _line_and_column(starts, end - 1)
    return PythonLocator(
        path=locator.path,
        line_start=start_line,
        line_end=end_line,
        qualname=locator.qualname,
        col_start=start_col,
        col_end=end_col + 1,
    )


def _slice_locator(
    document: Document, block: Block, start: int, end: int,
    coordinates: TextCoordinates | None = None,
) -> Locator:
    locator = block.locator
    if isinstance(locator, MarkdownLocator):
        if coordinates is not None:
            return MarkdownLocator(
                path=locator.path,
                line_start=coordinates.at(start)[0],
                line_end=coordinates.at(end - 1)[0],
            )
        starts = _line_starts(document.normalized_text)
        start_line, _ = _line_and_column(starts, start)
        end_line, _ = _line_and_column(starts, end - 1)
        return MarkdownLocator(
            path=locator.path,
            line_start=start_line,
            line_end=max(start_line, end_line),
        )
    if isinstance(locator, PythonLocator):
        return _python_locator_for_range(document, block, start, end)
    return locator


def _line_starts(text: str) -> list[int]:
    starts = [0]
    index = 0
    while index < len(text):
        if text[index] == "\r":
            if index + 1 < len(text) and text[index + 1] == "\n":
                index += 1
            starts.append(index + 1)
        elif text[index] == "\n":
            starts.append(index + 1)
        index += 1
    return starts


def _line_and_column(line_starts: list[int], offset: int) -> tuple[int, int]:
    index = bisect.bisect_right(line_starts, offset) - 1
    return index + 1, offset - line_starts[index]


def _txt_ranges(
    length: int, config: ChunkConfig, max_ranges: int
) -> list[tuple[int, int]]:
    """Keep one contiguous source span per window, with at least half overlap."""
    stride = max(1, min(config.max_chars // 2, config.max_chars - config.overlap_chars))
    ranges: list[tuple[int, int]] = []
    for start in range(0, length, stride):
        if len(ranges) >= max_ranges:
            raise ChunkLimitExceeded(f"Text splitting exceeded the {max_ranges}-chunk limit.")
        end = min(length, start + config.max_chars)
        ranges.append((start, end))
        if end == length:
            break
    return ranges


def _natural_ranges(
    text: str,
    config: ChunkConfig,
    max_ranges: int = DEFAULT_MAX_LEAF_CHUNKS,
    *,
    sentence_aware: bool = False,
) -> list[tuple[int, int]]:
    if not text:
        return []
    if len(text) <= config.max_chars:
        return [(0, len(text))]
    result: list[tuple[int, int]] = []
    start = 0
    target = min(config.target_chars, config.max_chars)
    separators = _SENTENCE_SEPARATORS if sentence_aware else ("\n", " ", "\t")
    while start < len(text):
        hard_end = min(len(text), start + config.max_chars)
        if hard_end == len(text):
            end = hard_end
        else:
            preferred = min(hard_end, start + target)
            search_start = min(hard_end, start + max(1, target // 2))
            if sentence_aware:
                end = -1
                for sep in separators:
                    window_hi = (
                        hard_end
                        if sep in ("\n\n", "\n", "。", "！", "？", "；", ". ", "! ", "? ", "; ")
                        else preferred
                    )
                    pos = text.rfind(sep, search_start, window_hi)
                    if pos > start:
                        cand_end = (
                            pos + len(sep)
                            if sep in _PUNCT_KEEP_WITH_LEFT or sep.endswith(" ")
                            else pos
                        )
                        if start < cand_end <= hard_end:
                            end = cand_end
                            break
                if end <= start:
                    end = hard_end
            else:
                candidates = [
                    text.rfind(separator, search_start, preferred)
                    for separator in separators
                ]
                boundary = max(candidates)
                end = boundary if boundary > start else hard_end
        if end <= start:
            end = hard_end
        if len(result) >= max_ranges:
            raise ChunkLimitExceeded(f"Text splitting exceeded the {max_ranges}-chunk limit.")
        result.append((start, end))
        if end >= len(text):
            break
        raw_next = max(start + 1, end - config.overlap_chars)
        if sentence_aware and raw_next < end:
            snap_lo = max(start + 1, raw_next - 48)
            snap_hi = min(end - 1, raw_next + 48)
            snapped = raw_next
            for sep in ("\n", "。", "！", "？", "；", ". ", "; ", " "):
                idx = text.find(sep, snap_lo, snap_hi)
                if idx >= snap_lo:
                    cand = idx + len(sep)
                    while cand < end and text[cand] in (" ", "\t", "\n"):
                        cand += 1
                    if start < cand < end:
                        snapped = cand
                        break
            next_start = snapped
        else:
            next_start = raw_next
        start = next_start
    return result
