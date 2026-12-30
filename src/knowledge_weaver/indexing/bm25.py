from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from knowledge_weaver.models import IndexCandidate, IndexChannel, IndexQuery, ScoreDirection

TOKENIZER_VERSION = "kw-bm25-latin-camel-snake-cjk-char-v1"
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_LATIN = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Split Latin identifiers/words and retain each CJK ideograph as a term."""
    result: list[str] = []
    for part in _CAMEL.sub(" ", text.replace("_", " ")).split():
        latin = _LATIN.findall(part)
        if latin:
            result.extend(token.casefold() for token in latin)
        result.extend(
            char
            for char in part
            if "CJK" in unicodedata.name(char, "") and unicodedata.category(char).startswith("L")
        )
    return result


@lru_cache(maxsize=4)
def _postings(
    path: Path, _stamp: tuple[int, int, int]
) -> tuple[dict[str, tuple[int, int]], dict[str, list[tuple[str, str, int, int]]]]:
    """Cache immutable index data only. Term statistics are scoped at query time."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != TOKENIZER_VERSION:
        raise ValueError("BM25 tokenizer version mismatch")
    totals: dict[str, tuple[int, int]] = {}
    postings: dict[str, list[tuple[str, str, int, int]]] = {}
    for row in payload["documents"]:
        source = row["source_id"]
        length = row["length"]
        n, size = totals.get(source, (0, 0))
        totals[source] = (n + 1, size + length)
        for term, frequency in Counter(row["terms"]).items():
            postings.setdefault(term, []).append((source, row["chunk_id"], length, frequency))
    return totals, postings


class Bm25Index:
    def __init__(self, root: str | Path, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.root = Path(root)
        self.k1 = k1
        self.b = b

    def build(self, corpus_id: str, generation_id: str, documents: list[dict[str, Any]]) -> str:
        rows = []
        for item in sorted(documents, key=lambda row: row["chunk_id"]):
            terms = tokenize(item["text"])
            rows.append({**item, "terms": terms, "length": len(terms)})
        payload = {
            "version": TOKENIZER_VERSION,
            "corpus_id": corpus_id,
            "generation_id": generation_id,
            "documents": rows,
        }
        target = self.root / corpus_id / generation_id / "bm25.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        temporary.replace(target)
        return str(target)

    async def search(self, query: IndexQuery) -> list[IndexCandidate]:
        if query.channel != IndexChannel.bm25:
            raise ValueError("BM25 index only accepts the bm25 channel")
        path = self.root / query.context.corpus_id / query.context.generation_id / "bm25.json"
        if not path.exists():
            return []
        stat = path.stat()
        totals, postings = _postings(path.resolve(), (stat.st_mtime_ns, stat.st_size, stat.st_ino))
        allowed = set(totals)
        if query.context.source_ids is not None:
            allowed.intersection_update(query.context.source_ids)
        n = sum(totals[source][0] for source in allowed)
        if not n:
            return []
        avgdl = sum(totals[source][1] for source in allowed) / n
        scores: dict[str, float] = {}
        for term in tokenize(query.text):
            matches = [row for row in postings.get(term, []) if row[0] in allowed]
            df = len(matches)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for _, chunk_id, length, frequency in matches:
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / max(avgdl, 1))
                score = idf * frequency * (self.k1 + 1) / denominator
                scores[chunk_id] = scores.get(chunk_id, 0.0) + score
        scored = list(scores.items())
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [
            IndexCandidate(
                chunk_id=chunk_id,
                rank=rank,
                raw_score=score,
                score_direction=ScoreDirection.higher,
            )
            for rank, (chunk_id, score) in enumerate(scored[: query.top_k], 1)
        ]
