from __future__ import annotations

import re
from typing import Any

from knowledge_weaver.models import MarkdownLocator

from .evidence import EvidenceEntry, EvidenceLedger

_MD_HEADING_QUOTE_RE = re.compile(r"^#{1,6}\s+\S")


_ASCII_FACT_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._:/-][A-Za-z0-9]+)*")


_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _is_heading_only_evidence_entry(entry: EvidenceEntry) -> bool:
    loc = entry.evidence.locator
    if not isinstance(loc, MarkdownLocator) or loc.line_start != loc.line_end:
        return False
    return bool(_MD_HEADING_QUOTE_RE.match(entry.evidence.quote.strip()))


def _extract_fact_tokens(text: str) -> set[str]:
    tokens = {
        tok for m in _ASCII_FACT_TOKEN_RE.finditer(text) if len(tok := m.group(0).casefold()) >= 2
    }
    for m in _CJK_RUN_RE.finditer(text):
        run = m.group(0)
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


def _prefer_body_evidence_for_claim(
    claim_text: str,
    refs: list[str],
    *,
    valid_ids: set[str],
    evidence_ledger: EvidenceLedger,
    historical_allowed: set[str],
) -> list[str]:
    """Upgrade Markdown heading-only citations to verified same-document body lines when factual."""
    claim_tokens = _extract_fact_tokens(claim_text)
    if not claim_tokens:
        return refs

    refined: list[str] = []
    for ref in refs:
        entry = evidence_ledger.entries.get(ref)
        if entry is None or not _is_heading_only_evidence_entry(entry):
            refined.append(ref)
            continue
        assert isinstance(entry.evidence.locator, MarkdownLocator)
        heading_loc = entry.evidence.locator
        heading_is_hist = ref in historical_allowed
        heading_tokens = _extract_fact_tokens(entry.evidence.quote)
        missing_tokens = claim_tokens - heading_tokens
        if not missing_tokens:
            refined.append(ref)
            continue

        best_id: str | None = None
        best_score: tuple[int, int, int] = (0, 0, 0)
        for cand_id in valid_ids:
            if cand_id == ref or (cand_id in historical_allowed) != heading_is_hist:
                continue
            cand_entry = evidence_ledger.entries.get(cand_id)
            if cand_entry is None or _is_heading_only_evidence_entry(cand_entry):
                continue
            if entry.chunk is not None and cand_entry.chunk is not None:
                if cand_entry.chunk.document_id != entry.chunk.document_id:
                    continue
            elif cand_entry.evidence.provenance_id != entry.evidence.provenance_id:
                continue
            cand_loc = cand_entry.evidence.locator
            if (
                not isinstance(cand_loc, MarkdownLocator)
                or cand_loc.path != heading_loc.path
                or cand_loc.line_start < heading_loc.line_start
            ):
                continue
            cand_tokens = _extract_fact_tokens(cand_entry.evidence.quote)
            missing_hits = len(cand_tokens & missing_tokens)
            if missing_hits <= 0:
                continue
            total_hits = len(cand_tokens & claim_tokens)
            line_proximity = -(cand_loc.line_start - heading_loc.line_start)
            score = (missing_hits, total_hits, line_proximity)
            if best_id is None or score > best_score:
                best_id = cand_id
                best_score = score
        refined.append(best_id if best_id is not None else ref)
    return list(dict.fromkeys(refined))


def _extract_evidence_ids_from_json(value: Any, found: list[str], seen: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                key in {"evidence_id", "from_evidence_id", "to_evidence_id"}
                and isinstance(item, str)
                and item
                and item not in seen
            ):
                seen.add(item)
                found.append(item)
            elif key in {"evidence_ids", "from_evidence_ids", "to_evidence_ids"} and isinstance(
                item, list
            ):
                for sub in item:
                    if isinstance(sub, str) and sub and sub not in seen:
                        seen.add(sub)
                        found.append(sub)
            else:
                _extract_evidence_ids_from_json(item, found, seen)
    elif isinstance(value, list):
        for item in value:
            _extract_evidence_ids_from_json(item, found, seen)


def _build_verified_evidence_catalog(
    evidence_ledger: EvidenceLedger,
    allowed_evidence_ids: list[str] | set[str],
    *,
    verified_historical_ids: set[str] | frozenset[str] | None = None,
    max_entries: int = 24,
) -> list[dict[str, Any]]:
    """Build a compact, human-readable catalog of strictly verified citable evidence IDs."""
    historical_set = set(verified_historical_ids or ())
    ordered_ids = (
        list(dict.fromkeys(allowed_evidence_ids))
        if isinstance(allowed_evidence_ids, list)
        else sorted(allowed_evidence_ids)
    )
    historical_rows: list[dict[str, Any]] = []
    current_rows: list[dict[str, Any]] = []
    for eid in ordered_ids:
        entry = evidence_ledger.entries.get(eid)
        if entry is None:
            continue
        loc = entry.evidence.locator.model_dump(mode="json")
        path = str(loc.get("path") or "")
        qualname = loc.get("qualname")
        line_start = loc.get("line_start")
        line_end = loc.get("line_end")
        page = loc.get("page")
        heading_path = loc.get("heading_path")
        if isinstance(qualname, str) and qualname:
            loc_label = (
                f"{qualname} L{line_start}-{line_end}" if line_start is not None else qualname
            )
        elif page is not None:
            loc_label = f"p.{page}"
        elif line_start is not None:
            loc_label = f"L{line_start}-{line_end or line_start}"
        elif isinstance(heading_path, list) and heading_path:
            loc_label = " / ".join(str(part) for part in heading_path[-2:])
        else:
            loc_label = ""
        scope = "historical" if eid in historical_set else "current"
        quote = " ".join(entry.evidence.quote.split())[:100]
        item: dict[str, Any] = {"evidence_id": eid, "scope": scope}
        if path:
            item["path"] = path
        if loc_label:
            item["location"] = loc_label
        if quote:
            item["quote"] = quote
        if scope == "historical":
            historical_rows.append(item)
        else:
            current_rows.append(item)

    def _diverse_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        substantive = [
            row
            for row in rows
            if not _MD_HEADING_QUOTE_RE.match(str(row.get("quote") or "").strip())
        ]
        headings = [
            row for row in rows if _MD_HEADING_QUOTE_RE.match(str(row.get("quote") or "").strip())
        ]
        primary: list[dict[str, Any]] = []
        secondary: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        for row in [*substantive, *headings]:
            key = str(row.get("path") or row["evidence_id"])
            if key not in seen_paths:
                seen_paths.add(key)
                primary.append(row)
            else:
                secondary.append(row)
        return [*primary, *secondary]

    hist_ordered = _diverse_order(historical_rows)
    curr_ordered = _diverse_order(current_rows)
    interleaved: list[dict[str, Any]] = []
    idx = 0
    while len(interleaved) < max_entries and (idx < len(hist_ordered) or idx < len(curr_ordered)):
        if idx < len(hist_ordered):
            interleaved.append(hist_ordered[idx])
        if len(interleaved) < max_entries and idx < len(curr_ordered):
            interleaved.append(curr_ordered[idx])
        idx += 1
    return interleaved
