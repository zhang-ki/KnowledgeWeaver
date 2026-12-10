from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from knowledge_weaver.models import IndexCandidate, IndexChannel, IndexQuery, ScoreDirection

_GENERIC_METHOD_TOKENS = frozenset(
    {"__init__", "forward", "backward", "__call__", "call", "run", "apply", "compute", "step"}
)
_PRIMARY_CLASS_METHODS = frozenset(
    {"__init__", "forward", "backward", "__call__", "_select_forward_path"}
)


def _norm(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().strip()


class SymbolIndex:
    """Exact and qualified-name prefix index over symbols grounded by mentions."""
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def build(self, corpus_id: str, generation_id: str, rows: list[dict[str, Any]]) -> str:
        path = self.root / corpus_id / generation_id / "symbol.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        return str(path)

    async def search(self, query: IndexQuery) -> list[IndexCandidate]:
        if query.channel != IndexChannel.symbol:
            raise ValueError("symbol index only accepts the symbol channel")
        path = self.root / query.context.corpus_id / query.context.generation_id / "symbol.json"
        if not path.exists():
            return []
        symbol = _norm(query.symbol or query.text)
        raw_tokens = (
            [tok.strip(".") for tok in re.findall(r"[a-z0-9_.]+", symbol) if tok.strip(".")]
            if symbol
            else []
        )
        query_tokens = list(dict.fromkeys(tok for tok in raw_tokens if len(tok) >= 2))
        dotted_tokens = [tok for tok in query_tokens if "." in tok]
        plain_tokens = [tok for tok in query_tokens if "." not in tok]
        # Expand dotted tokens (e.g., conv2d.backward -> class="conv2d", method="backward")
        # and co-occurring plain token pairs (e.g., "conv2d", "backward" -> "conv2d.backward").
        qualified_pairs: list[tuple[str, str]] = []
        for dtok in dotted_tokens:
            parts = dtok.split(".")
            if len(parts) >= 2:
                qualified_pairs.append((parts[-2], parts[-1]))
        for i, first in enumerate(plain_tokens[:6]):
            for j, second in enumerate(plain_tokens[:6]):
                if i != j and first not in _GENERIC_METHOD_TOKENS:
                    qualified_pairs.append((first, second))
        has_qualifier = any(
            tok not in _GENERIC_METHOD_TOKENS for tok in plain_tokens
        ) or bool(dotted_tokens)

        allowed = None if query.context.source_ids is None else set(query.context.source_ids)
        scores: dict[str, float] = defaultdict(float)
        for row in json.loads(path.read_text(encoding="utf-8")):
            if allowed is not None and row["source_id"] not in allowed:
                continue
            name = _norm(row["name"])
            if not name:
                continue
            row_score = 0.0
            if (
                name == symbol
                or (symbol and "." in symbol and name.endswith(f".{symbol}"))
                or (
                    dotted_tokens
                    and any(name == tok or name.endswith(f".{tok}") for tok in dotted_tokens)
                )
            ):
                row_score = max(row_score, 3.0)
            if qualified_pairs:
                for cls_tok, member_tok in qualified_pairs:
                    pair = f"{cls_tok}.{member_tok}"
                    if name == pair or name.endswith(f".{pair}"):
                        row_score = max(row_score, 2.8)
                    elif (
                        f".{cls_tok}." in name or name.startswith(f"{cls_tok}.")
                    ) and member_tok in name.split(".")[-1]:
                        row_score = max(row_score, 2.4)
            if symbol and name.endswith(f".{symbol}"):
                row_score = max(row_score, 2.2)
            elif symbol and name.startswith(symbol):
                row_score = max(row_score, 1.0 / (1 + len(name) - len(symbol)))
            for tok in plain_tokens:
                is_generic = tok in _GENERIC_METHOD_TOKENS
                if name == tok or name.endswith(f".{tok}"):
                    if is_generic and has_qualifier:
                        row_score = max(row_score, 0.6)
                    else:
                        row_score = max(row_score, 2.2)
                elif not is_generic and (f".{tok}." in name or name.startswith(f"{tok}.")):
                    tail = name.split(f"{tok}.", 1)[-1]
                    if tail in _PRIMARY_CLASS_METHODS:
                        row_score = max(row_score, 2.0)
                    else:
                        row_score = max(row_score, 1.5 + 0.1 / (1 + len(tail)))
            if row_score > 0.0:
                scores[row["chunk_id"]] = max(scores[row["chunk_id"]], row_score)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[: query.top_k]
        return [
            IndexCandidate(
                chunk_id=key,
                rank=i,
                raw_score=score,
                score_direction=ScoreDirection.higher,
            )
            for i, (key, score) in enumerate(ordered, 1)
        ]


class EntityIndex:
    """Exact scoped canonical/alias lookup. Aliases never cross entity identity scope."""
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def build(self, corpus_id: str, generation_id: str, rows: list[dict[str, Any]]) -> str:
        path = self.root / corpus_id / generation_id / "entity.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        return str(path)

    async def search(self, query: IndexQuery) -> list[IndexCandidate]:
        if query.channel != IndexChannel.entity:
            raise ValueError("entity index only accepts the entity channel")
        path = self.root / query.context.corpus_id / query.context.generation_id / "entity.json"
        if not path.exists():
            return []
        requested = set(query.entity_ids)
        needle = _norm(query.text)
        needle_tokens = set(re.findall(r"[a-z0-9_.]+", needle)) if needle else set()
        allowed = None if query.context.source_ids is None else set(query.context.source_ids)
        scores: dict[str, float] = defaultdict(float)
        for row in json.loads(path.read_text(encoding="utf-8")):
            if allowed is not None and row["source_id"] not in allowed:
                continue
            if requested and row["entity_id"] not in requested:
                continue
            names = [_norm(row["canonical_name"]), *(_norm(alias) for alias in row["aliases"])]
            if any(name == needle for name in names):
                scores[row["chunk_id"]] = max(scores[row["chunk_id"]], 2.0)
            elif needle_tokens and any(
                name in needle_tokens or any(name.endswith(f".{tok}") for tok in needle_tokens)
                for name in names
                if name
            ):
                scores[row["chunk_id"]] = max(scores[row["chunk_id"]], 1.0)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[: query.top_k]
        return [
            IndexCandidate(
                chunk_id=key,
                rank=i,
                raw_score=score,
                score_direction=ScoreDirection.higher,
            )
            for i, (key, score) in enumerate(ordered, 1)
        ]
