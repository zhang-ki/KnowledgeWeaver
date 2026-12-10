"""Cross-file Python AST & relation-graph call-graph tracing and version impact analysis (B12)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from knowledge_weaver.evolution.diff_engine import (
    AstFileAnalysis,
    _evidence_for_line,
    _module_qualname,
    analyze_python_file,
)
from knowledge_weaver.evolution.models import (
    CallGraphEdgeItem,
    CallGraphReport,
    ImpactAnalysisReport,
    VersionDiffReport,
)
from knowledge_weaver.models import Entity, Evidence, PythonLocator, Relation, RelationPredicate

if TYPE_CHECKING:
    from knowledge_weaver.tools.workspace_reader import DocumentBundle, RevisionSnapshotData


@dataclass(frozen=True, slots=True)
class _DirectedCallEdge:
    caller: str
    callee: str
    path: str
    line_start: int | None
    line_end: int | None
    evidence: Evidence | None
    is_historical: bool


def _short_name(symbol: str) -> str:
    return symbol.rsplit(".", 1)[-1]


def _matches_symbol(candidate: str, target: str) -> bool:
    c = candidate.casefold()
    t = target.strip().casefold()
    if not t:
        return False
    return c == t or c.endswith(f".{t}") or t.endswith(f".{c}")


def _resolve_ast_callee(
    callee_raw: str,
    analysis: AstFileAnalysis,
    fq_symbols: set[str],
    symbols_by_key: dict[str, list[str]],
) -> str:
    """Resolve an AST callee name accurately across local, imported, and workspace modules."""
    if callee_raw in fq_symbols:
        return callee_raw

    same_module_fq = f"{analysis.module_name}.{callee_raw}"
    if same_module_fq in fq_symbols:
        return same_module_fq

    # Prefer candidates defined in modules explicitly imported by this file.
    imported_modules = {
        imp.rsplit(".", 1)[0] if "." in imp else imp for imp in analysis.imports
    } | set(analysis.imports)

    for key in (callee_raw, _short_name(callee_raw)):
        candidates = symbols_by_key.get(key)
        if not candidates:
            continue
        if len(candidates) == 1:
            return candidates[0]
        imported_matches = [
            cand
            for cand in candidates
            if any(cand == imp or cand.startswith(f"{imp}.") for imp in imported_modules)
        ]
        if len(imported_matches) == 1:
            return imported_matches[0]
        # Avoid falsely collapsing ambiguous bare method names (e.g. .run/.get) across modules.
        if key == callee_raw:
            break
    return callee_raw


def _build_call_edges(
    bundles: list[DocumentBundle],
    entities: list[Entity],
    relations: list[Relation],
    ev_map: dict[str, Evidence],
) -> list[_DirectedCallEdge]:
    edges: list[_DirectedCallEdge] = []
    seen: set[tuple[str, str, str]] = set()
    chunk_to_bundle = {c.id: b for b in bundles for c in b.chunks}

    # 1. Include persisted CALLS relations from KnowledgeExtractor / PostgresGraphStore.
    entity_by_id = {e.id: e for e in entities}
    for rel in relations:
        if rel.predicate is not RelationPredicate.CALLS:
            continue
        subj = entity_by_id.get(rel.subject_id)
        obj = entity_by_id.get(rel.object_id)
        if subj is None or obj is None:
            continue
        ev = next((ev_map[eid] for eid in rel.evidence_ids if eid in ev_map), None)
        path = ""
        line_start: int | None = None
        line_end: int | None = None
        is_hist = False
        if ev is not None:
            b = chunk_to_bundle.get(ev.chunk_id)
            if b is not None:
                path = b.document.relative_path.replace("\\", "/")
                is_hist = b.is_historical
            if isinstance(ev.locator, PythonLocator):
                path = (ev.locator.path or path).replace("\\", "/")
                line_start = ev.locator.line_start
                line_end = ev.locator.line_end
        key = (subj.canonical_name, obj.canonical_name, path)
        if key not in seen:
            seen.add(key)
            edges.append(
                _DirectedCallEdge(
                    caller=subj.canonical_name,
                    callee=obj.canonical_name,
                    path=path,
                    line_start=line_start,
                    line_end=line_end,
                    evidence=ev,
                    is_historical=is_hist,
                )
            )

    # 2. Augment with direct Python AST call extraction across all documents in scope.
    fq_symbols: set[str] = set()
    symbols_by_key_sets: dict[str, set[str]] = {}
    analyses: list[tuple[DocumentBundle, AstFileAnalysis]] = []
    for bundle in bundles:
        analysis = analyze_python_file(
            bundle.document.relative_path, bundle.document.normalized_text
        )
        if analysis is None:
            continue
        analyses.append((bundle, analysis))
        for sym_name in analysis.symbols:
            fq = f"{analysis.module_name}.{sym_name}"
            fq_symbols.add(fq)
            symbols_by_key_sets.setdefault(sym_name, set()).add(fq)
            symbols_by_key_sets.setdefault(_short_name(sym_name), set()).add(fq)

    symbols_by_key = {k: sorted(v) for k, v in symbols_by_key_sets.items()}

    for bundle, analysis in analyses:
        rel_path = bundle.document.relative_path.replace("\\", "/")
        for (caller_local, callee_raw), line_no in analysis.calls.items():
            caller_fq = f"{analysis.module_name}.{caller_local}"
            callee_fq = _resolve_ast_callee(callee_raw, analysis, fq_symbols, symbols_by_key)
            ev = _evidence_for_line(bundle, line_no)
            key = (caller_fq, callee_fq, rel_path)
            if key in seen:
                continue
            seen.add(key)
            edges.append(
                _DirectedCallEdge(
                    caller=caller_fq,
                    callee=callee_fq,
                    path=rel_path,
                    line_start=line_no,
                    line_end=line_no,
                    evidence=ev,
                    is_historical=bundle.is_historical,
                )
            )
    return edges


def trace_symbol_call_graph(
    *,
    symbol: str,
    bundles: list[DocumentBundle],
    entities: list[Entity],
    relations: list[Relation],
    ev_map: dict[str, Evidence],
    source_id: str | None = None,
    revision_id: str | None = None,
    direction: Literal["callers", "callees", "both"] = "both",
    max_depth: int = 2,
) -> tuple[CallGraphReport, list[Evidence], set[str]]:
    """Traverse callers and/or callees of `symbol` up to `max_depth` hops across files/modules."""
    edges = _build_call_edges(bundles, entities, relations, ev_map)
    all_nodes = {e.caller for e in edges} | {e.callee for e in edges}
    seeds = sorted(n for n in all_nodes if _matches_symbol(n, symbol))
    if not seeds:
        seeds = [symbol]

    callers_out: list[CallGraphEdgeItem] = []
    callees_out: list[CallGraphEdgeItem] = []
    collected_evs: dict[str, Evidence] = {}
    historical_ids: set[str] = set()
    affected_modules: set[str] = set()

    def _record(edge: _DirectedCallEdge) -> str | None:
        if edge.path:
            affected_modules.add(edge.path)
        if edge.evidence is None:
            return None
        collected_evs[edge.evidence.id] = edge.evidence
        if edge.is_historical:
            historical_ids.add(edge.evidence.id)
        return edge.evidence.id

    if direction in {"callers", "both"}:
        visited: set[str] = set(seeds)
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        seen_edges: set[tuple[str, str]] = set()
        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in edges:
                if (
                    _matches_symbol(edge.callee, current)
                    and (edge.caller, edge.callee) not in seen_edges
                ):
                    seen_edges.add((edge.caller, edge.callee))
                    ev_id = _record(edge)
                    callers_out.append(
                        CallGraphEdgeItem(
                            caller=edge.caller,
                            callee=edge.callee,
                            direction="caller",
                            depth=depth + 1,
                            path=edge.path,
                            line_start=edge.line_start,
                            line_end=edge.line_end,
                            evidence_id=ev_id,
                        )
                    )
                    if edge.caller not in visited:
                        visited.add(edge.caller)
                        queue.append((edge.caller, depth + 1))

    if direction in {"callees", "both"}:
        visited_out: set[str] = set(seeds)
        queue_out: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        seen_out: set[tuple[str, str]] = set()
        while queue_out:
            current, depth = queue_out.popleft()
            if depth >= max_depth:
                continue
            for edge in edges:
                if (
                    _matches_symbol(edge.caller, current)
                    and (edge.caller, edge.callee) not in seen_out
                ):
                    seen_out.add((edge.caller, edge.callee))
                    ev_id = _record(edge)
                    callees_out.append(
                        CallGraphEdgeItem(
                            caller=edge.caller,
                            callee=edge.callee,
                            direction="callee",
                            depth=depth + 1,
                            path=edge.path,
                            line_start=edge.line_start,
                            line_end=edge.line_end,
                            evidence_id=ev_id,
                        )
                    )
                    if edge.callee not in visited_out:
                        visited_out.add(edge.callee)
                        queue_out.append((edge.callee, depth + 1))

    report = CallGraphReport(
        symbol=symbol,
        resolved_symbols=seeds,
        source_id=source_id,
        revision_id=revision_id,
        direction=direction,
        max_depth=max_depth,
        callers=callers_out[:60],
        callees=callees_out[:60],
        affected_modules=sorted(affected_modules),
        evidence_ids=list(collected_evs.keys()),
    )
    return report, list(collected_evs.values()), historical_ids


def analyze_version_impact(
    *,
    diff_report: VersionDiffReport,
    to_snap: RevisionSnapshotData,
    max_depth: int = 2,
) -> tuple[ImpactAnalysisReport, list[Evidence], set[str]]:
    """Combine diff_versions and trace_call_graph to locate impacted callers and modules."""
    changed_entries = [
        c for c in diff_report.code_changes if c.symbol_kind in {"function", "method", "class"}
    ]
    changed_symbols = sorted({c.symbol_name for c in changed_entries})
    trace_targets = list(
        dict.fromkeys(
            f"{_module_qualname(c.path)}.{c.symbol_name}" if c.path else c.symbol_name
            for c in changed_entries
        )
    )
    ev_map = {e.id: e for b in to_snap.documents for e in b.evidences}
    direct_callers: list[CallGraphEdgeItem] = []
    affected_modules: set[str] = {f.path for f in diff_report.file_diffs}
    collected_evs: dict[str, Evidence] = {}
    historical_ids: set[str] = set()
    seen_caller_edges: set[tuple[str, str]] = set()

    for target_sym in trace_targets[:20]:
        cg, evs, hist = trace_symbol_call_graph(
            symbol=target_sym,
            bundles=to_snap.documents,
            entities=to_snap.entities,
            relations=to_snap.relations,
            ev_map=ev_map,
            source_id=diff_report.source_id,
            revision_id=to_snap.revision.revision_id,
            direction="callers",
            max_depth=max_depth,
        )
        if not cg.callers and "." in target_sym:
            # Fallback to short name if persisted relation used an unqualified name.
            cg, evs, hist = trace_symbol_call_graph(
                symbol=_short_name(target_sym),
                bundles=to_snap.documents,
                entities=to_snap.entities,
                relations=to_snap.relations,
                ev_map=ev_map,
                source_id=diff_report.source_id,
                revision_id=to_snap.revision.revision_id,
                direction="callers",
                max_depth=max_depth,
            )
        for ev in evs:
            collected_evs[ev.id] = ev
        historical_ids.update(hist)
        affected_modules.update(cg.affected_modules)
        for edge in cg.callers:
            if (edge.caller, edge.callee) not in seen_caller_edges:
                seen_caller_edges.add((edge.caller, edge.callee))
                direct_callers.append(edge)

    added_deps = sorted(
        {
            c.symbol_name
            for c in diff_report.code_changes
            if c.symbol_kind == "import" and c.change_type == "added"
        }
        | {
            f"{e.caller}->{e.callee}"
            for e in diff_report.call_changes
            if e.change_type in {"added", "target_changed"}
        }
    )
    removed_deps = sorted(
        {
            c.symbol_name
            for c in diff_report.code_changes
            if c.symbol_kind == "import" and c.change_type == "deleted"
        }
        | {
            f"{e.caller}->{e.callee}"
            for e in diff_report.call_changes
            if e.change_type == "deleted"
        }
        | {
            f"{e.caller}->{e.previous_callee}"
            for e in diff_report.call_changes
            if e.change_type == "target_changed" and e.previous_callee
        }
    )
    summary = (
        f"Modified/added/removed {len(changed_symbols)} symbols across "
        f"{len(diff_report.file_diffs)} files; identified {len(direct_callers)} upstream caller "
        f"edges across {len(affected_modules)} affected modules, {len(added_deps)} added "
        f"dependencies and {len(removed_deps)} removed dependencies."
    )
    report = ImpactAnalysisReport(
        source_id=diff_report.source_id,
        from_revision_id=diff_report.from_revision_id,
        to_revision_id=diff_report.to_revision_id,
        changed_symbols=changed_symbols,
        direct_callers=direct_callers[:60],
        affected_modules=sorted(affected_modules),
        added_dependencies=added_deps[:40],
        removed_dependencies=removed_deps[:40],
        summary=summary,
        evidence_ids=list(collected_evs.keys()),
    )
    return report, list(collected_evs.values()), historical_ids
