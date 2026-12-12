"""KnowSphere resource and revision mappings for the KW message bridge."""

from __future__ import annotations

import json
import tempfile
import threading
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID


def normalize_optional_uuid(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    try:
        return str(UUID(cleaned))
    except ValueError:
        return cleaned


class KsSourceMappingStore:
    """Persistent mapping between KnowSphere (KB/resource/version) IDs and KW source IDs."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None and str(path).strip() else None
        self._lock = threading.Lock()
        self._sources: dict[str, dict[str, Any]] = {}
        self._load_locked()

    def _load_locked(self) -> None:
        if self.path is None:
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self._sources = {}
            return
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Failed to read KnowSphere source mapping file {self.path}") from exc
        sources = data.get("sources") if isinstance(data, dict) else None
        if (
            not isinstance(sources, dict)
            or data.get("schema_version", 1) != 1
            or not all(isinstance(entry, dict) for entry in sources.values())
        ):
            raise RuntimeError(f"Invalid KnowSphere source mapping file {self.path}")
        self._sources = sources

    def _commit_locked(self, sources: dict[str, dict[str, Any]]) -> None:
        # Publish the in-memory snapshot only after the filesystem replacement succeeds.
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.path.parent) as directory:
                staged = Path(directory) / "sources.json"
                staged.write_text(
                    json.dumps({"schema_version": 1, "sources": sources}, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                staged.replace(self.path)
        self._sources = sources

    def record(
        self,
        kw_source_id: str,
        *,
        corpus_id: str,
        knowledge_base_id: str | None,
        resource_id: str | None,
        version_id: str | None,
        revision_id: str | None = None,
        display_name: str | None = None,
        file_name: str | None = None,
        origin_type: str | None = None,
        repo_url: str | None = None,
    ) -> None:
        with self._lock:
            self._load_locked()
            existing = self._sources.get(str(kw_source_id)) or {}
            rev_ver_map: dict[str, str] = {}
            raw_existing_map = existing.get("revision_version_map")
            if isinstance(raw_existing_map, dict):
                for rk, rv in raw_existing_map.items():
                    if isinstance(rk, str) and rk.strip() and isinstance(rv, str) and rv.strip():
                        rev_ver_map[rk.strip()] = rv.strip()
            norm_ver = normalize_optional_uuid(version_id)
            norm_rev = (
                str(revision_id).strip()
                if revision_id and str(revision_id).strip()
                else None
            )
            if norm_rev and norm_ver:
                rev_ver_map[norm_rev] = norm_ver
            entry: dict[str, Any] = {
                "corpus_id": str(UUID(corpus_id)),
                "knowledge_base_id": normalize_optional_uuid(knowledge_base_id),
                "resource_id": normalize_optional_uuid(resource_id),
                "version_id": norm_ver,
                "display_name": display_name,
                "file_name": file_name,
                "updated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            }
            if rev_ver_map:
                entry["revision_version_map"] = rev_ver_map
            if origin_type:
                entry["origin_type"] = origin_type
            if repo_url:
                entry["repo_url"] = repo_url
            self._commit_locked({**self._sources, str(kw_source_id): entry})

    def source_ids_for_kbs(
        self,
        *,
        corpus_id: str,
        knowledge_base_ids: list[str],
        allowed_resource_ids: set[str] | None = None,
    ) -> list[str]:
        target_corpus = str(UUID(corpus_id))
        target_kbs = {
            kb for kb in (normalize_optional_uuid(item) for item in knowledge_base_ids) if kb
        }
        if not target_kbs:
            return []
        normalized_allowed: set[str] | None = None
        if allowed_resource_ids is not None:
            normalized_allowed = {
                rid for rid in (normalize_optional_uuid(item) for item in allowed_resource_ids) if rid
            }
        with self._lock:
            self._load_locked()
            matched = [
                src_id
                for src_id, entry in self._sources.items()
                if entry.get("corpus_id") == target_corpus
                and entry.get("knowledge_base_id") in target_kbs
                and (
                    normalized_allowed is None
                    or entry.get("resource_id") in normalized_allowed
                )
            ]
        return sorted(matched)

    def lookup(self, kw_source_id: str | None) -> dict[str, Any] | None:
        if not kw_source_id:
            return None
        return self.lookup_many({kw_source_id}).get(kw_source_id)

    def lookup_many(self, source_ids: set[str]) -> dict[str, dict[str, Any]]:
        if not source_ids:
            return {}
        with self._lock:
            self._load_locked()
            return {
                key: deepcopy(self._sources[key]) for key in source_ids if key in self._sources
            }

    def source_ids_for_resource(self, *, corpus_id: str, resource_id: str) -> list[str]:
        target_corpus = str(UUID(corpus_id))
        target_resource = normalize_optional_uuid(resource_id)
        if not target_resource:
            return []
        with self._lock:
            self._load_locked()
            matched = [
                src_id
                for src_id, entry in self._sources.items()
                if entry.get("corpus_id") == target_corpus
                and entry.get("resource_id") == target_resource
            ]
        return sorted(matched)

    def remove_sources(self, kw_source_ids: list[str]) -> list[str]:
        if not kw_source_ids:
            return []
        removed: list[str] = []
        with self._lock:
            self._load_locked()
            updated = self._sources.copy()
            for src_id in kw_source_ids:
                if str(src_id) in updated:
                    del updated[str(src_id)]
                    removed.append(str(src_id))
            if removed:
                self._commit_locked(updated)
        return removed
