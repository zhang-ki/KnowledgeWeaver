"""Download and stage versioned KnowSphere content for local ingestion."""

from __future__ import annotations

import io
import os
import re
import shutil
import stat
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

import httpx

from knowledge_weaver.ingestion.paths import (
    MAX_ARCHIVE_COMPRESSION_RATIO,
    MAX_ARCHIVE_MEMBERS,
    MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    is_supported_path,
    normalize_relative_path,
)
from knowledge_weaver.models import SourceKind

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_EXTENSION_TO_SOURCE_KIND: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".py": "python_repo",
    ".zip": "python_repo",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "markdown",
    ".html": "markdown",
}


def source_kind_for_filename(file_name: str) -> str | None:
    suffix = Path(file_name.strip()).suffix.lower()
    return _EXTENSION_TO_SOURCE_KIND.get(suffix)


_INTERNAL_PAYLOAD_REF_RE = re.compile(
    r"^/api/v1/internal/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$"
)
MAX_INTERNAL_FETCH_BYTES = 100 * 1024 * 1024


def _validate_internal_payload_ref(base_url: str, payload_ref: str) -> str:
    """Validate an internal KS content path strictly, blocking path traversal and redirects."""
    if (
        not payload_ref
        or not payload_ref.startswith("/api/v1/internal/")
        or not _INTERNAL_PAYLOAD_REF_RE.fullmatch(payload_ref)
        or ".." in payload_ref.split("/")
    ):
        raise ValueError("Invalid internal resource payload_ref")
    base_parts = urlsplit(base_url)
    fetch_url = f"{base_url.rstrip('/')}{payload_ref}"
    fetch_parts = urlsplit(fetch_url)
    if (
        fetch_parts.scheme != base_parts.scheme
        or fetch_parts.netloc != base_parts.netloc
        or not fetch_parts.path.startswith("/api/v1/internal/")
        or fetch_parts.query
        or fetch_parts.fragment
    ):
        raise ValueError("Invalid internal resource payload_ref")
    return fetch_url


def fetch_resource_content(url: str, token: str) -> bytes | None:
    """Return None for a resource removed while its sync command was queued."""
    content = bytearray()
    with httpx.stream(
        "GET",
        url,
        headers={"X-KS-Internal-Token": token},
        timeout=30.0,
        follow_redirects=False,
        trust_env=False,
    ) as response:
        if response.status_code in {404, 410}:
            return None
        response.raise_for_status()
        for chunk in response.iter_bytes(65_536):
            if len(content) + len(chunk) > MAX_INTERNAL_FETCH_BYTES:
                raise ValueError("Synced resource exceeds maximum transfer size")
            content.extend(chunk)
    return bytes(content)


def sanitize_staged_filename(file_name: str, fallback: str = "document.md") -> str:
    base = Path(file_name.strip()).name if file_name else ""
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        return fallback
    stem_check = cleaned.split(".", 1)[0]
    if PureWindowsPath(cleaned).is_reserved() or PureWindowsPath(stem_check).is_reserved():
        cleaned = f"_{cleaned}"
    return cleaned[:120]


def staged_upload_filename(file_name: str, *, limit: int = 96) -> str:
    # Keep the suffix used by the ingestion manifest even when the stem is empty or long.
    path = Path(file_name.strip())
    suffix = path.suffix
    stem = sanitize_staged_filename(path.stem, "document")
    available = min(limit, 96) - len(suffix)
    if available < 1:
        raise ValueError("staging path too long for file extension")
    # Truncation can turn an otherwise safe name into a reserved device name.
    short = stem[:available].rstrip("._") or "x"
    if PureWindowsPath(short).is_reserved():
        short = ("_" + short)[:available]
    return short + suffix


def _filename_budget(*directories: Path) -> int:
    # MAX_PATH includes the terminating NUL. Count UTF-16 code units and
    # reserve the separator for both the temporary and published snapshots.
    longest = max(len(str(d.absolute()).encode("utf-16-le")) // 2 for d in directories)
    return 259 - longest - 1


@contextmanager
def _stage_snapshot(stage_dir: Path) -> Iterator[Path]:
    """Build outside the live manifest and restore its previous files if the swap fails."""
    # Use sibling directories so staging adds no nested components to Windows paths.
    staged = Path(tempfile.mkdtemp(prefix="", dir=stage_dir.parent))
    previous = staged.with_name(staged.name + ".old")
    try:
        yield staged
        stage_dir.replace(previous)
        try:
            staged.replace(stage_dir)
        except OSError:
            previous.replace(stage_dir)
            raise
    finally:
        # If the rollback itself fails, leave the previous snapshot available for recovery.
        if staged.exists():
            shutil.rmtree(staged)
    shutil.rmtree(previous)


def stage_single_file(stage_dir: Path, file_name: str, content: bytes) -> None:
    with _stage_snapshot(stage_dir) as staged:
        limit = _filename_budget(staged, stage_dir) if os.name == "nt" else 96
        (staged / staged_upload_filename(file_name, limit=limit)).write_bytes(content)


def _stage_zip_upload(
    content: bytes,
    stage_dir: Path,
    *,
    max_uncompressed_bytes: int = MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    max_compression_ratio: int = MAX_ARCHIVE_COMPRESSION_RATIO,
) -> None:
    """Stage a bounded snapshot containing only indexable files with streamed size enforcement."""
    with _stage_snapshot(stage_dir) as staged:
        declared_total_bytes = 0
        actual_total_bytes = 0
        extracted = 0
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > MAX_ARCHIVE_MEMBERS:
                raise ValueError("ZIP archive contains too many entries")
            for member in members:
                relative = normalize_relative_path(member.filename.rstrip("/"))
                if any(
                    PureWindowsPath(part).is_reserved()
                    or part.endswith((" ", "."))
                    or any(char in '<>"|?*' or ord(char) < 32 for char in part)
                    for part in relative.split("/")
                ):
                    raise ValueError("ZIP archive contains an invalid file name")
                mode = stat.S_IFMT(member.external_attr >> 16)
                if mode not in {0, stat.S_IFREG, stat.S_IFDIR} or member.flag_bits & 1:
                    raise ValueError("ZIP archive contains a link, special file, or encrypted entry")
                effective_compress_size = max(1, min(member.compress_size, len(content)))
                member_ratio_cap = effective_compress_size * max_compression_ratio
                declared_total_bytes += member.file_size
                if (
                    declared_total_bytes > max_uncompressed_bytes
                    or member.file_size > member_ratio_cap
                ):
                    raise ValueError("ZIP archive exceeds the extraction limits")
                if member.is_dir() or mode == stat.S_IFDIR:
                    continue
                if not is_supported_path(SourceKind.python_repo, relative):
                    continue
                destination = staged / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                member_written = 0
                with archive.open(member) as source, destination.open("xb") as target:
                    while True:
                        chunk = source.read(65_536)
                        if not chunk:
                            break
                        member_written += len(chunk)
                        actual_total_bytes += len(chunk)
                        if (
                            actual_total_bytes > max_uncompressed_bytes
                            or member_written > member_ratio_cap
                        ):
                            raise ValueError("ZIP archive exceeds the extraction limits")
                        target.write(chunk)
                extracted += 1
        if not extracted:
            raise ValueError("ZIP archive has no supported Python or text files")
