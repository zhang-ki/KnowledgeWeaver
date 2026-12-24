"""Five-layer version diff analyzer (file, hunks, Python AST, calls, semantic summary) (B11)."""

from __future__ import annotations

import ast
import asyncio
import difflib
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Literal

from knowledge_weaver.evolution.models import (
    CallRelationChange,
    CodeStructureChange,
    FileDiffEntry,
    SemanticChangeSummary,
    TextDiffHunk,
    VersionDiffReport,
)
from knowledge_weaver.models import Evidence, MarkdownLocator, PythonLocator

if TYPE_CHECKING:
    from knowledge_weaver.tools.workspace_reader import DocumentBundle, RevisionSnapshotData


@dataclass(frozen=True, slots=True)
class _AstSymbol:
    kind: Literal["class", "function", "method", "attribute"]
    qualname: str
    signature: str
    body_dump: str
    line_start: int
    line_end: int


@dataclass(frozen=True, slots=True)
class AstFileAnalysis:
    module_name: str
    symbols: dict[str, _AstSymbol]
    imports: set[str]
    calls: dict[tuple[str, str], int]  # (caller_qualname, callee_name) -> line_no


_AstFileAnalysis = AstFileAnalysis


def _module_qualname(relative_path: str) -> str:
    p = PurePosixPath(relative_path.replace("\\", "/"))
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(part for part in parts if part and part != ".") or p.stem


def _resolve_import_from(
    relative_path: str,
    module_name: str,
    level: int,
    node_module: str | None,
    alias_name: str,
) -> str:
    if level <= 0:
        return f"{node_module}.{alias_name}" if node_module else alias_name
    is_package = PurePosixPath(relative_path.replace("\\", "/")).stem == "__init__"
    pkg_parts = module_name.split(".") if is_package else module_name.split(".")[:-1]
    ascend = level - 1
    if ascend <= len(pkg_parts):
        base_parts = pkg_parts[: len(pkg_parts) - ascend]
        if node_module:
            base_parts.extend(part for part in node_module.split(".") if part)
        base_parts.append(alias_name)
        resolved = ".".join(part for part in base_parts if part)
        if resolved:
            return resolved
    prefix = "." * level
    if node_module:
        return f"{prefix}{node_module}.{alias_name}"
    return f"{prefix}{alias_name}"


def _callee_name(
    func: ast.expr, import_aliases: dict[str, str], class_name: str | None
) -> str | None:
    if isinstance(func, ast.Name):
        return import_aliases.get(func.id, func.id)
    if isinstance(func, ast.Attribute):
        chain: list[str] = [func.attr]
        cur = func.value
        while isinstance(cur, ast.Attribute):
            chain.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            root = cur.id
            if root in {"self", "cls"} and class_name:
                root = class_name
            elif root in import_aliases:
                root = import_aliases[root]
            chain.append(root)
            return ".".join(reversed(chain))
    return None


def analyze_python_file(relative_path: str, source_text: str) -> AstFileAnalysis | None:
    """Parse one Python file into symbols, imports, and directed (caller -> callee) edges."""
    if not relative_path.casefold().endswith((".py", ".pyi")):
        return None
    try:
        tree = ast.parse(source_text, filename=relative_path)
    except SyntaxError:
        return None

    module = _module_qualname(relative_path)
    symbols: dict[str, _AstSymbol] = {}
    imports: set[str] = set()
    import_aliases: dict[str, str] = {}
    calls: dict[tuple[str, str], int] = {}

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
                import_aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                full = _resolve_import_from(
                    relative_path,
                    module,
                    node.level,
                    node.module,
                    alias.name,
                )
                imports.add(full)
                if alias.name != "*":
                    import_aliases[alias.asname or alias.name] = full

    def _collect_calls(body: list[ast.stmt], caller: str, class_name: str | None) -> None:
        for stmt in body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    target = _callee_name(sub.func, import_aliases, class_name)
                    if target:
                        calls.setdefault((caller, target), getattr(sub, "lineno", 1))

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            sig = f"class {node.name}({bases})" if bases else f"class {node.name}"
            symbols[node.name] = _AstSymbol(
                kind="class",
                qualname=node.name,
                signature=sig,
                body_dump=ast.dump(node, include_attributes=False),
                line_start=node.lineno,
                line_end=end_line,
            )
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_end = getattr(item, "end_lineno", item.lineno) or item.lineno
                    ret = f" -> {ast.unparse(item.returns)}" if item.returns else ""
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    qual = f"{node.name}.{item.name}"
                    symbols[qual] = _AstSymbol(
                        kind="method",
                        qualname=qual,
                        signature=f"{prefix} {qual}({ast.unparse(item.args)}){ret}",
                        body_dump=ast.dump(item, include_attributes=False),
                        line_start=item.lineno,
                        line_end=m_end,
                    )
                    _collect_calls(item.body, qual, node.name)
                elif isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name):
                            qual = f"{node.name}.{target.id}"
                            symbols[qual] = _AstSymbol(
                                kind="attribute",
                                qualname=qual,
                                signature=ast.unparse(item),
                                body_dump=ast.dump(item, include_attributes=False),
                                line_start=item.lineno,
                                line_end=getattr(item, "end_lineno", item.lineno) or item.lineno,
                            )
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    qual = f"{node.name}.{item.target.id}"
                    symbols[qual] = _AstSymbol(
                        kind="attribute",
                        qualname=qual,
                        signature=ast.unparse(item),
                        body_dump=ast.dump(item, include_attributes=False),
                        line_start=item.lineno,
                        line_end=getattr(item, "end_lineno", item.lineno) or item.lineno,
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
            ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            symbols[node.name] = _AstSymbol(
                kind="function",
                qualname=node.name,
                signature=f"{prefix} {node.name}({ast.unparse(node.args)}){ret}",
                body_dump=ast.dump(node, include_attributes=False),
                line_start=node.lineno,
                line_end=end_line,
            )
            _collect_calls(node.body, node.name, None)

    return AstFileAnalysis(module_name=module, symbols=symbols, imports=imports, calls=calls)


_TRUNCATED_PY_HEADER_RE = re.compile(
    r"^\s*(?:async\s+)?(?:def|class)\s+[A-Za-z_][A-Za-z0-9_]*\s*$"
)


def _line_evidence_rank(ev: Evidence) -> tuple[int, int, int]:
    loc = ev.locator
    span = loc.line_end - loc.line_start + 1 if isinstance(loc, (PythonLocator, MarkdownLocator)) else 10**6
    is_stub = (
        1
        if isinstance(loc, PythonLocator) and bool(_TRUNCATED_PY_HEADER_RE.match(ev.quote))
        else 0
    )
    return (is_stub, span, -len(ev.quote))


def _evidence_for_line(bundle: DocumentBundle | None, line_no: int | None) -> Evidence | None:
    if bundle is None or not bundle.evidences:
        return None
    if line_no is None:
        return bundle.evidences[0]
    best: tuple[tuple[int, int, int], Evidence] | None = None
    for ev in bundle.evidences:
        loc = ev.locator
        if (
            isinstance(loc, (PythonLocator, MarkdownLocator))
            and loc.line_start <= line_no <= loc.line_end
        ):
            rank = _line_evidence_rank(ev)
            if best is None or rank < best[0]:
                best = (rank, ev)
    return best[1] if best is not None else bundle.evidences[0]


def _evidence_for_changed_lines(
    bundle: DocumentBundle | None,
    changed_lines: list[int],
    fallback_line: int | None,
) -> Evidence | None:
    """Resolve evidence for the first actual changed line rather than leading diff context."""
    if bundle is None or not bundle.evidences:
        return None
    for line_no in changed_lines:
        best: tuple[tuple[int, int, int], Evidence] | None = None
        for ev in bundle.evidences:
            loc = ev.locator
            if (
                isinstance(loc, (PythonLocator, MarkdownLocator))
                and loc.line_start <= line_no <= loc.line_end
            ):
                rank = _line_evidence_rank(ev)
                if best is None or rank < best[0]:
                    best = (rank, ev)
        if best is not None:
            return best[1]
    return _evidence_for_line(bundle, fallback_line)


def _extract_hunks(
    old_text: str,
    new_text: str,
    *,
    path: str,
    previous_path: str | None,
    from_bundle: DocumentBundle | None,
    to_bundle: DocumentBundle | None,
    max_hunks: int,
) -> tuple[list[TextDiffHunk], int, int, list[Evidence], list[Evidence]]:
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    sm = difflib.SequenceMatcher(None, old_lines, new_lines)
    hunks: list[TextDiffHunk] = []
    from_evs: list[Evidence] = []
    to_evs: list[Evidence] = []
    added_total = 0
    removed_total = 0

    for group in sm.get_grouped_opcodes(n=2):
        old_start = group[0][1] + 1
        old_end = group[-1][2]
        new_start = group[0][3] + 1
        new_end = group[-1][4]
        hunk_lines: list[str] = []
        changed_old_nonblank: list[int] = []
        changed_old_all: list[int] = []
        changed_new_nonblank: list[int] = []
        changed_new_all: list[int] = []
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                hunk_lines.extend(f" {line}" for line in old_lines[i1:i2])
            elif tag in {"replace", "delete"}:
                removed_total += i2 - i1
                for idx in range(i1, i2):
                    changed_old_all.append(idx + 1)
                    if old_lines[idx].strip():
                        changed_old_nonblank.append(idx + 1)
                hunk_lines.extend(f"-{line}" for line in old_lines[i1:i2])
                if tag == "replace":
                    added_total += j2 - j1
                    for idx in range(j1, j2):
                        changed_new_all.append(idx + 1)
                        if new_lines[idx].strip():
                            changed_new_nonblank.append(idx + 1)
                    hunk_lines.extend(f"+{line}" for line in new_lines[j1:j2])
            elif tag == "insert":
                added_total += j2 - j1
                for idx in range(j1, j2):
                    changed_new_all.append(idx + 1)
                    if new_lines[idx].strip():
                        changed_new_nonblank.append(idx + 1)
                hunk_lines.extend(f"+{line}" for line in new_lines[j1:j2])

        from_ev = _evidence_for_changed_lines(
            from_bundle,
            changed_old_nonblank or changed_old_all,
            old_start,
        )
        to_ev = _evidence_for_changed_lines(
            to_bundle,
            changed_new_nonblank or changed_new_all,
            new_start,
        )
        if from_ev is not None and len(from_evs) < max(2, max_hunks):
            from_evs.append(from_ev)
        if to_ev is not None and len(to_evs) < max(2, max_hunks):
            to_evs.append(to_ev)

        if len(hunks) < max_hunks:
            hunks.append(
                TextDiffHunk(
                    path=path,
                    previous_path=previous_path,
                    old_start=old_start,
                    old_count=max(0, old_end - old_start + 1),
                    new_start=new_start,
                    new_count=max(0, new_end - new_start + 1),
                    lines=hunk_lines[:120],
                    from_evidence_id=from_ev.id if from_ev else None,
                    to_evidence_id=to_ev.id if to_ev else None,
                )
            )
    return hunks, added_total, removed_total, from_evs, to_evs


async def compute_version_diff(
    from_snap: RevisionSnapshotData,
    to_snap: RevisionSnapshotData,
    *,
    detail_level: Literal["summary", "standard", "full"] = "standard",
    path_filter: str | None = None,
    llm_summarizer: Callable[[str, str], Awaitable[str | None]] | None = None,
) -> tuple[VersionDiffReport, list[Evidence], set[str]]:
    """Compute 5-layer version diff between two RevisionSnapshotData snapshots."""
    from_docs = {b.document.relative_path.replace("\\", "/"): b for b in from_snap.documents}
    to_docs = {b.document.relative_path.replace("\\", "/"): b for b in to_snap.documents}
    if path_filter:
        pf = path_filter.replace("\\", "/").casefold()
        from_docs = {k: v for k, v in from_docs.items() if pf in k.casefold()}
        to_docs = {k: v for k, v in to_docs.items() if pf in k.casefold()}

    # Layer 1: File-level diff with best-first similarity-based rename detection.
    only_from = sorted(set(from_docs) - set(to_docs))
    only_to = sorted(set(to_docs) - set(from_docs))
    common = sorted(set(from_docs) & set(to_docs))

    rename_candidates: list[tuple[float, str, str]] = []
    for old_path in only_from:
        old_text = from_docs[old_path].document.normalized_text
        if not old_text.strip():
            continue
        for new_path in only_to:
            new_text = to_docs[new_path].document.normalized_text
            if not new_text.strip():
                continue
            if old_text == new_text:
                ratio = 1.0
            else:
                ratio = difflib.SequenceMatcher(None, old_text[:4000], new_text[:4000]).ratio()
            if ratio >= 0.72:
                rename_candidates.append((ratio, old_path, new_path))
    rename_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    renamed_pairs: list[tuple[str, str]] = []
    matched_from: set[str] = set()
    matched_to: set[str] = set()
    for _ratio, old_path, new_path in rename_candidates:
        if old_path in matched_from or new_path in matched_to:
            continue
        renamed_pairs.append((old_path, new_path))
        matched_from.add(old_path)
        matched_to.add(new_path)
    renamed_pairs.sort()

    deleted_paths = [p for p in only_from if p not in matched_from]
    added_paths = [p for p in only_to if p not in matched_to]

    file_diffs: list[FileDiffEntry] = []
    text_hunks: list[TextDiffHunk] = []
    code_changes: list[CodeStructureChange] = []
    call_changes: list[CallRelationChange] = []

    collected_evs: dict[str, Evidence] = {}
    historical_ev_ids: set[str] = set()

    def _record_ev(ev: Evidence | None, *, historical: bool) -> str | None:
        if ev is None:
            return None
        collected_evs[ev.id] = ev
        if historical:
            historical_ev_ids.add(ev.id)
        return ev.id

    hunks_per_file = 0 if detail_level == "summary" else (6 if detail_level == "standard" else 20)

    def _compare_python(
        path: str,
        old_bundle: DocumentBundle | None,
        new_bundle: DocumentBundle | None,
    ) -> None:
        old_ast = (
            analyze_python_file(path, old_bundle.document.normalized_text)
            if old_bundle is not None
            else None
        )
        new_ast = (
            analyze_python_file(path, new_bundle.document.normalized_text)
            if new_bundle is not None
            else None
        )
        if old_ast is None and new_ast is None:
            return
        old_syms = old_ast.symbols if old_ast else {}
        new_syms = new_ast.symbols if new_ast else {}

        for name in sorted(set(old_syms) | set(new_syms)):
            o = old_syms.get(name)
            n = new_syms.get(name)
            if o is None and n is not None:
                to_id = _record_ev(
                    _evidence_for_line(new_bundle, n.line_start),
                    historical=bool(new_bundle and new_bundle.is_historical),
                )
                code_changes.append(
                    CodeStructureChange(
                        path=path,
                        symbol_kind=n.kind,
                        symbol_name=name,
                        change_type="added",
                        detail=f"Added {n.kind} `{n.signature}`",
                        new_signature=n.signature,
                        new_line_start=n.line_start,
                        new_line_end=n.line_end,
                        to_evidence_id=to_id,
                    )
                )
            elif o is not None and n is None:
                from_id = _record_ev(
                    _evidence_for_line(old_bundle, o.line_start),
                    historical=bool(old_bundle and old_bundle.is_historical),
                )
                code_changes.append(
                    CodeStructureChange(
                        path=path,
                        symbol_kind=o.kind,
                        symbol_name=name,
                        change_type="deleted",
                        detail=f"Removed {o.kind} `{o.signature}`",
                        old_signature=o.signature,
                        old_line_start=o.line_start,
                        old_line_end=o.line_end,
                        from_evidence_id=from_id,
                    )
                )
            elif o is not None and n is not None and o.body_dump != n.body_dump:
                from_id = _record_ev(
                    _evidence_for_line(old_bundle, o.line_start),
                    historical=bool(old_bundle and old_bundle.is_historical),
                )
                to_id = _record_ev(
                    _evidence_for_line(new_bundle, n.line_start),
                    historical=bool(new_bundle and new_bundle.is_historical),
                )
                sig_changed = o.signature != n.signature
                detail = (
                    f"Signature changed from `{o.signature}` to `{n.signature}`"
                    if sig_changed
                    else f"Implementation modified in `{n.signature}`"
                )
                code_changes.append(
                    CodeStructureChange(
                        path=path,
                        symbol_kind=n.kind,
                        symbol_name=name,
                        change_type="modified",
                        detail=detail,
                        old_signature=o.signature,
                        new_signature=n.signature,
                        old_line_start=o.line_start,
                        old_line_end=o.line_end,
                        new_line_start=n.line_start,
                        new_line_end=n.line_end,
                        from_evidence_id=from_id,
                        to_evidence_id=to_id,
                    )
                )

        # Imports diff
        old_imp = old_ast.imports if old_ast else set()
        new_imp = new_ast.imports if new_ast else set()
        for imp in sorted(new_imp - old_imp):
            to_id = _record_ev(
                _evidence_for_line(new_bundle, 1),
                historical=bool(new_bundle and new_bundle.is_historical),
            )
            code_changes.append(
                CodeStructureChange(
                    path=path,
                    symbol_kind="import",
                    symbol_name=imp,
                    change_type="added",
                    detail=f"Added import `{imp}`",
                    to_evidence_id=to_id,
                )
            )
        for imp in sorted(old_imp - new_imp):
            from_id = _record_ev(
                _evidence_for_line(old_bundle, 1),
                historical=bool(old_bundle and old_bundle.is_historical),
            )
            code_changes.append(
                CodeStructureChange(
                    path=path,
                    symbol_kind="import",
                    symbol_name=imp,
                    change_type="deleted",
                    detail=f"Removed import `{imp}`",
                    from_evidence_id=from_id,
                )
            )

        # Layer 4: Call relation diff
        old_calls = old_ast.calls if old_ast else {}
        new_calls = new_ast.calls if new_ast else {}
        old_edges = set(old_calls)
        new_edges = set(new_calls)
        added_edges = sorted(new_edges - old_edges)
        removed_edges = sorted(old_edges - new_edges)

        removed_by_caller: dict[str, list[str]] = {}
        for caller, callee in removed_edges:
            removed_by_caller.setdefault(caller, []).append(callee)
        added_by_caller: dict[str, list[str]] = {}
        for caller, callee in added_edges:
            added_by_caller.setdefault(caller, []).append(callee)

        consumed_removed: set[tuple[str, str]] = set()
        for caller, callee in added_edges:
            # If the same caller removed exactly one call and added one call, flag target_changed.
            prev_list = removed_by_caller.get(caller, [])
            if len(prev_list) == 1 and len(added_by_caller.get(caller, [])) == 1:
                prev_callee = prev_list[0]
                consumed_removed.add((caller, prev_callee))
                from_id = _record_ev(
                    _evidence_for_line(old_bundle, old_calls.get((caller, prev_callee))),
                    historical=bool(old_bundle and old_bundle.is_historical),
                )
                to_id = _record_ev(
                    _evidence_for_line(new_bundle, new_calls.get((caller, callee))),
                    historical=bool(new_bundle and new_bundle.is_historical),
                )
                call_changes.append(
                    CallRelationChange(
                        path=path,
                        caller=caller,
                        callee=callee,
                        change_type="target_changed",
                        previous_callee=prev_callee,
                        from_evidence_id=from_id,
                        to_evidence_id=to_id,
                    )
                )
            else:
                to_id = _record_ev(
                    _evidence_for_line(new_bundle, new_calls.get((caller, callee))),
                    historical=bool(new_bundle and new_bundle.is_historical),
                )
                call_changes.append(
                    CallRelationChange(
                        path=path,
                        caller=caller,
                        callee=callee,
                        change_type="added",
                        to_evidence_id=to_id,
                    )
                )
        for caller, callee in removed_edges:
            if (caller, callee) in consumed_removed:
                continue
            from_id = _record_ev(
                _evidence_for_line(old_bundle, old_calls.get((caller, callee))),
                historical=bool(old_bundle and old_bundle.is_historical),
            )
            call_changes.append(
                CallRelationChange(
                    path=path,
                    caller=caller,
                    callee=callee,
                    change_type="deleted",
                    from_evidence_id=from_id,
                )
            )

    # Process added files
    for path in added_paths:
        nb = to_docs[path]
        line_cnt = len(nb.document.normalized_text.splitlines())
        to_ev_ids: list[str] = []
        if hunks_per_file > 0:
            hunks, _, _, _, hunk_to_evs = _extract_hunks(
                "",
                nb.document.normalized_text,
                path=path,
                previous_path=None,
                from_bundle=None,
                to_bundle=nb,
                max_hunks=min(2, hunks_per_file),
            )
            for ev in hunk_to_evs:
                h_ev = _record_ev(ev, historical=nb.is_historical)
                if h_ev:
                    to_ev_ids.append(h_ev)
            text_hunks.extend(hunks)
        if not to_ev_ids:
            ev_id = _record_ev(_evidence_for_line(nb, 1), historical=nb.is_historical)
            if ev_id:
                to_ev_ids.append(ev_id)
        file_diffs.append(
            FileDiffEntry(
                path=path,
                change_type="added",
                lines_added=line_cnt,
                to_document_id=nb.document.id,
                to_evidence_ids=list(dict.fromkeys(to_ev_ids)),
            )
        )
        _compare_python(path, None, nb)

    # Process deleted files
    for path in deleted_paths:
        ob = from_docs[path]
        line_cnt = len(ob.document.normalized_text.splitlines())
        ev_id = _record_ev(_evidence_for_line(ob, 1), historical=ob.is_historical)
        file_diffs.append(
            FileDiffEntry(
                path=path,
                change_type="deleted",
                lines_removed=line_cnt,
                from_document_id=ob.document.id,
                from_evidence_ids=[ev_id] if ev_id else [],
            )
        )
        _compare_python(path, ob, None)

    # Process renamed files
    for old_path, new_path in renamed_pairs:
        ob = from_docs[old_path]
        nb = to_docs[new_path]
        hunks, added_cnt, removed_cnt, hunk_from_evs, hunk_to_evs = _extract_hunks(
            ob.document.normalized_text,
            nb.document.normalized_text,
            path=new_path,
            previous_path=old_path,
            from_bundle=ob,
            to_bundle=nb,
            max_hunks=hunks_per_file,
        )
        from_ev_ids = [
            eid
            for ev in hunk_from_evs
            if (eid := _record_ev(ev, historical=ob.is_historical))
        ]
        to_ev_ids = [
            eid
            for ev in hunk_to_evs
            if (eid := _record_ev(ev, historical=nb.is_historical))
        ]
        if not from_ev_ids:
            from_id = _record_ev(_evidence_for_line(ob, 1), historical=ob.is_historical)
            if from_id:
                from_ev_ids.append(from_id)
        if not to_ev_ids:
            to_id = _record_ev(_evidence_for_line(nb, 1), historical=nb.is_historical)
            if to_id:
                to_ev_ids.append(to_id)
        file_diffs.append(
            FileDiffEntry(
                path=new_path,
                previous_path=old_path,
                change_type="renamed",
                lines_added=added_cnt,
                lines_removed=removed_cnt,
                from_document_id=ob.document.id,
                to_document_id=nb.document.id,
                from_evidence_ids=list(dict.fromkeys(from_ev_ids)),
                to_evidence_ids=list(dict.fromkeys(to_ev_ids)),
            )
        )
        text_hunks.extend(hunks)
        _compare_python(new_path, ob, nb)

    # Process modified common files
    for path in common:
        ob = from_docs[path]
        nb = to_docs[path]
        if (
            ob.document.raw_hash == nb.document.raw_hash
            and ob.document.normalized_text == nb.document.normalized_text
        ):
            continue
        hunks, added_cnt, removed_cnt, hunk_from_evs, hunk_to_evs = _extract_hunks(
            ob.document.normalized_text,
            nb.document.normalized_text,
            path=path,
            previous_path=None,
            from_bundle=ob,
            to_bundle=nb,
            max_hunks=hunks_per_file,
        )
        from_ev_ids = [
            eid
            for ev in hunk_from_evs
            if (eid := _record_ev(ev, historical=ob.is_historical))
        ]
        to_ev_ids = [
            eid
            for ev in hunk_to_evs
            if (eid := _record_ev(ev, historical=nb.is_historical))
        ]
        if not from_ev_ids:
            fid = _record_ev(_evidence_for_line(ob, 1), historical=ob.is_historical)
            if fid:
                from_ev_ids.append(fid)
        if not to_ev_ids:
            tid = _record_ev(_evidence_for_line(nb, 1), historical=nb.is_historical)
            if tid:
                to_ev_ids.append(tid)
        file_diffs.append(
            FileDiffEntry(
                path=path,
                change_type="modified",
                lines_added=added_cnt,
                lines_removed=removed_cnt,
                from_document_id=ob.document.id,
                to_document_id=nb.document.id,
                from_evidence_ids=list(dict.fromkeys(from_ev_ids)),
                to_evidence_ids=list(dict.fromkeys(to_ev_ids)),
            )
        )
        text_hunks.extend(hunks)
        _compare_python(path, ob, nb)

    # Layer 5: Evidence-grounded semantic change summary
    functional_changes = [
        f"{c.change_type.upper()} {c.symbol_kind} {c.symbol_name} in {c.path}: {c.detail}"
        for c in code_changes
        if c.symbol_kind in {"class", "function", "method"}
    ][:25]
    structural_changes = [
        f"{f.change_type.upper()} {f.path}"
        + (f" (from {f.previous_path})" if f.previous_path else "")
        + f" (+{f.lines_added}/-{f.lines_removed})"
        for f in file_diffs
    ][:25]
    dependency_changes = [
        f"{c.change_type.upper()} import {c.symbol_name} in {c.path}"
        for c in code_changes
        if c.symbol_kind == "import"
    ] + [
        f"{e.change_type.upper()} call {e.caller} -> {e.callee} in {e.path}"
        + (f" (was {e.previous_callee})" if e.previous_callee else "")
        for e in call_changes
    ]
    compatibility_risks = [
        f"Breaking risk: {c.symbol_kind} `{c.symbol_name}` in {c.path} — {c.detail}"
        for c in code_changes
        if c.symbol_kind in {"class", "function", "method"}
        and (
            c.change_type == "deleted"
            or (c.old_signature and c.new_signature and c.old_signature != c.new_signature)
        )
    ][:15]

    deterministic_narrative = (
        f"Compared {len(from_docs)} files against {len(to_docs)} files: "
        f"{len(added_paths)} added, {len(deleted_paths)} deleted, "
        f"{sum(1 for f in file_diffs if f.change_type == 'modified')} modified, "
        f"{len(renamed_pairs)} renamed; "
        f"{len(code_changes)} code structure changes and {len(call_changes)} call-graph changes."
    )
    llm_generated = False
    narrative = deterministic_narrative
    if llm_summarizer is not None and (file_diffs or code_changes or call_changes):
        prompt_evidence = "\n".join(
            [
                "FILE DIFFS:",
                *structural_changes[:15],
                "CODE STRUCTURE CHANGES:",
                *functional_changes[:15],
                "CALL & DEPENDENCY CHANGES:",
                *dependency_changes[:15],
                "COMPATIBILITY RISKS:",
                *compatibility_risks[:10],
            ]
        )
        try:
            llm_text = await llm_summarizer(
                "Summarize the verified version differences concisely (functionality, "
                "architecture, dependencies, and compatibility risks). Base every statement "
                "strictly on the provided diff evidence; never "
                "invent unverified reasons for changes.",
                prompt_evidence,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            llm_text = None
        if llm_text and llm_text.strip():
            narrative = llm_text.strip()[:1200]
            llm_generated = True

    report = VersionDiffReport(
        source_id=to_snap.revision.source_id,
        source_name=to_snap.source_name,
        from_revision_id=from_snap.revision.revision_id,
        to_revision_id=to_snap.revision.revision_id,
        from_commit_sha=from_snap.revision.commit_sha,
        to_commit_sha=to_snap.revision.commit_sha,
        detail_level=detail_level,
        file_count_before=len(from_docs),
        file_count_after=len(to_docs),
        files_added=len(added_paths),
        files_deleted=len(deleted_paths),
        files_modified=sum(1 for f in file_diffs if f.change_type == "modified"),
        files_renamed=len(renamed_pairs),
        file_diffs=file_diffs,
        text_hunks=text_hunks[:60],
        code_changes=code_changes[:100],
        call_changes=call_changes[:100],
        semantic_summary=SemanticChangeSummary(
            functional_changes=functional_changes,
            structural_changes=structural_changes,
            dependency_changes=dependency_changes[:30],
            compatibility_risks=compatibility_risks,
            narrative=narrative,
            llm_generated=llm_generated,
        ),
        evidence_ids=list(collected_evs.keys()),
    )
    return report, list(collected_evs.values()), historical_ev_ids
