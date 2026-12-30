"""GitHub repo source parsing, safe git sync, and revision snapshot management (B08)."""

from __future__ import annotations

import base64
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.core.redaction import redact_text
from knowledge_weaver.ingestion.paths import (
    MAX_ARCHIVE_COMPRESSION_RATIO,
    MAX_ARCHIVE_MEMBERS,
    MAX_ARCHIVE_UNCOMPRESSED_BYTES,
    PathSafetyError,
    normalize_relative_path,
)

_OWNER_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_FORBIDDEN_REF_CHARS = re.compile(r"[\s\x00-\x1f\x7f~^:?*\[\\]")
_SAFE_GIT_CONFIG = [
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.symlinks=false",
    "-c",
    "protocol.ext.allow=never",
    "-c",
    "credential.helper=",
]
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_PERMANENT_GIT_ERROR_MARKERS = (
    "401",
    "403",
    "authentication failed",
    "could not read username",
    "invalid username or password",
    "repository not found",
    "requested url returned error: 404",
    "access denied",
    "permission denied",
)
_TRANSIENT_GIT_ERROR_MARKERS = (
    "timed out",
    "timeout",
    "failed to connect",
    "couldn't connect",
    "could not connect",
    "could not resolve host",
    "connection was reset",
    "connection reset",
    "recv failure",
    "schannel",
    "ssl_connect",
    "empty reply",
    "unexpected disconnect",
    "early eof",
    "rpc failed",
    "tls",
    "502",
    "503",
    "504",
    "temporarily unavailable",
)


@dataclass(frozen=True, slots=True)
class ParsedGitHubUrl:
    repo_url: str
    clone_url: str
    owner: str
    repo_name: str
    ref_kind: Literal["branch", "tag", "commit"] = "branch"
    ref_name: str | None = None


@dataclass(frozen=True, slots=True)
class GitSyncResult:
    repo_mirror_dir: Path
    snapshot_dir: Path
    commit_sha: str
    tree_sha: str
    branch: str | None
    tag: str | None
    parent_commit: str | None
    default_branch: str | None
    commit_message: str
    author: str
    synced_at: datetime
    changed: bool


def _validate_git_ref_name(ref_name: str | None) -> str | None:
    if ref_name is None:
        return None
    cleaned = ref_name.strip()
    if not cleaned:
        return None
    if (
        len(cleaned) > 256
        or cleaned.startswith(("-", "/"))
        or cleaned.endswith(("/", "."))
        or ".." in cleaned
        or "@{" in cleaned
        or "//" in cleaned
        or _FORBIDDEN_REF_CHARS.search(cleaned)
    ):
        raise KnowledgeWeaverError(
            ErrorCode.INVALID_INPUT,
            "Git reference name contains invalid characters or syntax.",
        )
    return cleaned


def parse_github_url(
    url: str,
    *,
    ref_kind: Literal["branch", "tag", "commit"] | None = None,
    ref_name: str | None = None,
    allow_local_git_url: bool = False,
) -> ParsedGitHubUrl:
    """Parse and validate a GitHub repository URL (or explicit local git path for offline tests)."""
    cleaned = url.strip()
    if not cleaned:
        raise KnowledgeWeaverError(
            ErrorCode.INVALID_INPUT, "GitHub repository URL must not be empty."
        )
    validated_ref = _validate_git_ref_name(ref_name)

    if allow_local_git_url and (cleaned.startswith("file://") or Path(cleaned).exists()):
        if cleaned.startswith("file://"):
            file_parts = urlsplit(cleaned)
            if file_parts.netloc and file_parts.netloc.lower() != "localhost":
                raise KnowledgeWeaverError(
                    ErrorCode.PATH_DENIED,
                    "Remote UNC file:// hosts are not permitted.",
                )
            raw_local = unquote(file_parts.path)
            if len(raw_local) >= 3 and raw_local[0] == "/" and raw_local[2] == ":":
                # Windows file:///D:/path/to/repo -> D:/path/to/repo
                raw_local = raw_local[1:]
            local_path = Path(raw_local).resolve()
        else:
            if cleaned.startswith(("\\\\", "//")):
                raise KnowledgeWeaverError(
                    ErrorCode.PATH_DENIED,
                    "Remote UNC paths are not permitted.",
                )
            local_path = Path(cleaned).resolve()
        repo_name = local_path.name.removesuffix(".git")
        owner = local_path.parent.name or "local"
        return ParsedGitHubUrl(
            repo_url=f"https://github.com/{owner}/{repo_name}",
            clone_url=str(local_path),
            owner=owner,
            repo_name=repo_name,
            ref_kind=ref_kind or "branch",
            ref_name=validated_ref,
        )

    parts = urlsplit(cleaned)
    if parts.scheme != "https" or (parts.hostname or "").casefold() != "github.com":
        raise KnowledgeWeaverError(
            ErrorCode.INVALID_INPUT,
            "GitHub repository URL must use https://github.com/<owner>/<repository>.",
        )
    if parts.username or parts.password or parts.query or parts.fragment:
        raise KnowledgeWeaverError(
            ErrorCode.INVALID_INPUT,
            "GitHub repository URL must not include embedded credentials, query strings, "
            "or fragments.",
        )
    segments = [seg for seg in parts.path.strip("/").split("/") if seg]
    if len(segments) < 2:
        raise KnowledgeWeaverError(
            ErrorCode.INVALID_INPUT,
            "GitHub repository URL must specify both owner and repository name.",
        )
    owner = segments[0]
    repo_raw = segments[1]
    repo_name = repo_raw.removesuffix(".git")
    if (
        owner in {".", ".."}
        or repo_name in {".", ".."}
        or not _OWNER_REPO_RE.match(owner)
        or not _OWNER_REPO_RE.match(repo_name)
    ):
        raise KnowledgeWeaverError(
            ErrorCode.INVALID_INPUT,
            "GitHub owner and repository names contain unsupported characters.",
        )

    inferred_kind: Literal["branch", "tag", "commit"] = ref_kind or "branch"
    inferred_ref = (ref_name or "").strip() or None
    if inferred_ref is None and len(segments) >= 4:
        marker = segments[2].casefold()
        tail = "/".join(segments[3:])
        if marker == "tree" and tail:
            inferred_kind = "branch"
            inferred_ref = tail
        elif marker == "commit" and _COMMIT_SHA_RE.match(segments[3]):
            inferred_kind = "commit"
            inferred_ref = segments[3]
        elif marker == "releases" and len(segments) >= 5 and segments[3].casefold() == "tag":
            tag_tail = "/".join(segments[4:])
            if tag_tail:
                inferred_kind = "tag"
                inferred_ref = tag_tail

    canonical_url = f"https://github.com/{owner}/{repo_name}"
    return ParsedGitHubUrl(
        repo_url=canonical_url,
        clone_url=f"{canonical_url}.git",
        owner=owner,
        repo_name=repo_name,
        ref_kind=inferred_kind,
        ref_name=inferred_ref,
    )


def _publish_snapshot(staged: Path, destination: Path) -> None:
    """Allow short Windows sharing violations without touching a competing snapshot."""
    for delay in (0.025, 0.05, 0.1, 0.2):
        try:
            staged.replace(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or destination.exists():
                raise
            time.sleep(delay)
    staged.replace(destination)


def _rmtree_force(path: Path) -> None:
    """Remove a directory tree including read-only Git packfiles on Windows."""
    if not path.exists():
        return

    def _handle_readonly(func: Any, target_path: str, _exc_info: Any) -> None:
        os.chmod(target_path, stat.S_IWRITE)
        func(target_path)

    shutil.rmtree(path, onerror=_handle_readonly)


def _merge_no_proxy(existing: str | None) -> str:
    entries: list[str] = []
    seen: set[str] = set()
    for raw in (*(existing.split(",") if existing else ()), "127.0.0.1", "localhost", "::1"):
        cleaned = raw.strip()
        if cleaned and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            entries.append(cleaned)
    return ",".join(entries)


def _host_matches_bypass(hostname: str, bypass_csv: str | None) -> bool:
    if not bypass_csv:
        return False
    host = hostname.casefold()
    for raw in bypass_csv.replace(";", ",").split(","):
        pat = raw.strip().casefold()
        if not pat:
            continue
        if pat == "*":
            return True
        if pat.startswith("*."):
            suffix = pat[1:]
            if host.endswith(suffix) or host == pat[2:]:
                return True
        elif pat.startswith("."):
            if host.endswith(pat) or host == pat[1:]:
                return True
        elif host == pat:
            return True
    return False


def _normalize_proxy_url(raw_proxy: str) -> str | None:
    cleaned = raw_proxy.strip()
    if not cleaned:
        return None
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    parsed = urlsplit(cleaned)
    if not parsed.hostname:
        return None
    return cleaned


def _is_proxy_reachable(proxy_url: str, *, timeout_seconds: float = 0.35) -> bool:
    parsed = urlsplit(proxy_url)
    host = (parsed.hostname or "").strip()
    if not host:
        return False
    if host.casefold() not in _LOOPBACK_HOSTS:
        return True
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout_seconds):
            return True
    except OSError:
        return False


def _read_os_system_proxies() -> dict[str, str]:
    """Read OS system proxy directly so a set NO_PROXY env var never short-circuits it."""
    if sys.platform == "win32":
        getter = getattr(urllib.request, "getproxies_registry", None)
    elif sys.platform == "darwin":
        getter = getattr(urllib.request, "getproxies_macosx_sysconf", None)
    else:
        getter = None
    if not callable(getter):
        return {}
    try:
        raw = getter()
    except OSError:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(k).casefold(): str(v).strip()
        for k, v in raw.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip()
    }


def _resolve_git_proxy(env: dict[str, str], remote_url: str | None) -> str | None:
    if not remote_url:
        return None
    parts = urlsplit(remote_url.strip())
    scheme = parts.scheme.casefold()
    hostname = (parts.hostname or "").casefold()
    if scheme not in {"http", "https"} or not hostname or hostname in _LOOPBACK_HOSTS:
        return None

    env_no_proxy = env.get("NO_PROXY") or env.get("no_proxy")
    if _host_matches_bypass(hostname, env_no_proxy):
        return None

    explicit_kw_proxy = env.get("KW_GIT_PROXY", "").strip()
    if explicit_kw_proxy:
        return _normalize_proxy_url(explicit_kw_proxy)

    # Respect user-configured proxy env vars if already present.
    scheme_keys = (
        ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
        if scheme == "https"
        else ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
    )
    if any(env.get(key, "").strip() for key in scheme_keys):
        return None

    sys_proxies = _read_os_system_proxies()
    if not sys_proxies:
        return None
    if _host_matches_bypass(hostname, sys_proxies.get("no")):
        return None

    candidate = (
        sys_proxies.get(scheme)
        or sys_proxies.get("https")
        or sys_proxies.get("http")
        or sys_proxies.get("all")
    )
    if not candidate:
        return None
    normalized = _normalize_proxy_url(candidate)
    if not normalized:
        return None
    if not _is_proxy_reachable(normalized):
        return None
    return normalized


def _is_transient_git_error(err_msg: str) -> bool:
    lowered = err_msg.casefold()
    if any(marker in lowered for marker in _PERMANENT_GIT_ERROR_MARKERS):
        return False
    return any(marker in lowered for marker in _TRANSIENT_GIT_ERROR_MARKERS)


def _scrub_git_error(err_msg: str, *, token: str | None, proxy_url: str | None) -> str:
    secrets: list[str] = []
    if token and token.strip():
        cleaned_tok = token.strip()
        basic_tok = base64.b64encode(f"x-access-token:{cleaned_tok}".encode()).decode("ascii")
        secrets.extend([cleaned_tok, basic_tok])
    proxy_candidates = [proxy_url] if proxy_url else []
    for env_key in (
        "KW_GIT_PROXY",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        val = os.environ.get(env_key, "").strip()
        if val:
            proxy_candidates.append(val)
    scrubbed = err_msg
    for candidate in proxy_candidates:
        parsed_proxy = urlsplit(candidate)
        if parsed_proxy.password:
            secrets.append(parsed_proxy.password)
            scrubbed = scrubbed.replace(candidate, "[REDACTED_PROXY]")
    return redact_text(scrubbed, secrets)


def _append_git_config_env(env: dict[str, str], key: str, value: str) -> None:
    try:
        count = int(env.get("GIT_CONFIG_COUNT", "0"))
    except ValueError:
        count = 0
    env[f"GIT_CONFIG_KEY_{count}"] = key
    env[f"GIT_CONFIG_VALUE_{count}"] = value
    env["GIT_CONFIG_COUNT"] = str(count + 1)


def _git_env(
    token: str | None,
    *,
    remote_url: str | None = None,
) -> tuple[dict[str, str], list[str]]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    merged_no_proxy = _merge_no_proxy(env.get("NO_PROXY") or env.get("no_proxy"))
    env["NO_PROXY"] = merged_no_proxy
    env["no_proxy"] = merged_no_proxy
    extra_args: list[str] = []
    proxy_url = _resolve_git_proxy(env, remote_url)
    if proxy_url:
        extra_args.extend(["-c", f"http.proxy={proxy_url}"])
        env.setdefault("HTTP_PROXY", proxy_url)
        env.setdefault("HTTPS_PROXY", proxy_url)
    if token == "" and remote_url is not None:
        # Explicit anonymous access also ignores host Git configuration and helper settings.
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_CONFIG_GLOBAL"] = os.devnull
        for key in list(env):
            if key == "GIT_CONFIG_COUNT" or key == "GIT_CONFIG_PARAMETERS" or key.startswith(
                ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
            ):
                env.pop(key, None)
        _append_git_config_env(env, "http.extraheader", "")
    if token and token.strip():
        basic = base64.b64encode(f"x-access-token:{token.strip()}".encode()).decode("ascii")
        # Pass auth header via GIT_CONFIG_* env vars so PATs never appear in process argv.
        _append_git_config_env(env, "http.extraheader", f"AUTHORIZATION: basic {basic}")
    return env, extra_args


def _run_git(
    args: list[str],
    *,
    cwd: Path | None = None,
    token: str | None = None,
    remote_url: str | None = None,
    timeout_seconds: float = 120.0,
    max_attempts: int = 1,
    retry_backoff_seconds: float = 1.0,
    extra_config: list[str] | None = None,
) -> str:
    env, auth_args = _git_env(token, remote_url=remote_url)
    proxy_url = next(
        (
            item.removeprefix("http.proxy=")
            for item in auth_args
            if item.startswith("http.proxy=")
        ),
        None,
    )
    cmd = ["git", *_SAFE_GIT_CONFIG, *(extra_config or ()), *auth_args, *args]
    attempts = max(1, max_attempts)
    last_error: KnowledgeWeaverError | None = None
    for attempt in range(1, attempts + 1):
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd) if cwd else None,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise KnowledgeWeaverError(
                ErrorCode.PROVIDER_UNAVAILABLE,
                "Git executable is required to sync GitHub repositories.",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            last_error = KnowledgeWeaverError(
                ErrorCode.DEADLINE_EXCEEDED,
                "Git repository synchronization timed out.",
                retryable=True,
            )
            if attempt < attempts:
                time.sleep(retry_backoff_seconds * attempt)
                continue
            raise last_error from exc

        if proc.returncode == 0:
            return proc.stdout.strip()

        raw_err = (proc.stderr or proc.stdout or "git command failed").strip()
        err_msg = _scrub_git_error(raw_err, token=token, proxy_url=proxy_url)
        retryable = _is_transient_git_error(raw_err)
        last_error = KnowledgeWeaverError(
            ErrorCode.PROVIDER_UNAVAILABLE,
            f"Git operation failed: {err_msg[:400]}",
            retryable=retryable,
        )
        if retryable and attempt < attempts:
            if (
                "schannel" in raw_err.casefold()
                and "http.sslbackend=openssl" not in cmd
            ):
                # Windows Schannel intermittently resets TLS handshakes over local HTTP proxies;
                # fall back to Git's bundled OpenSSL backend + HTTP/1.1 on retry.
                cmd = [
                    cmd[0],
                    "-c",
                    "http.sslbackend=openssl",
                    "-c",
                    "http.version=HTTP/1.1",
                    *cmd[1:],
                ]
            time.sleep(retry_backoff_seconds * attempt)
            continue
        raise last_error
    raise last_error or KnowledgeWeaverError(
        ErrorCode.PROVIDER_UNAVAILABLE,
        "Git operation failed.",
        retryable=False,
    )


def _detect_remote_default_branch(
    mirror_dir: Path,
    *,
    token: str | None = None,
    remote_url: str | None = None,
) -> str | None:
    try:
        out = _run_git(
            ["ls-remote", "--symref", "origin", "HEAD"],
            cwd=mirror_dir,
            token=token,
            remote_url=remote_url,
            max_attempts=2,
        )
    except KnowledgeWeaverError:
        return None
    for line in out.splitlines():
        if line.startswith("ref: refs/heads/"):
            rest = line.removeprefix("ref: refs/heads/")
            branch = rest.split("\t", 1)[0].strip()
            if branch:
                return branch
    return None


def _detect_default_branch(mirror_dir: Path) -> str | None:
    try:
        sym = _run_git(["symbolic-ref", "--short", "HEAD"], cwd=mirror_dir)
        if sym:
            # Verify the symbolic HEAD actually points to an existing commit/branch.
            try:
                _run_git(["rev-parse", "--verify", f"refs/heads/{sym}^{{commit}}"], cwd=mirror_dir)
                return sym
            except KnowledgeWeaverError:
                pass
    except KnowledgeWeaverError:
        pass
    try:
        out = _run_git(["branch", "--list"], cwd=mirror_dir)
        branches = [ln.lstrip("* ").strip() for ln in out.splitlines() if ln.strip()]
        for preferred in ("main", "master"):
            if preferred in branches:
                return preferred
        if branches:
            return branches[0]
    except KnowledgeWeaverError:
        pass
    return None


def _resolve_target_commit(
    mirror_dir: Path,
    *,
    ref_kind: Literal["branch", "tag", "commit"],
    ref_name: str | None,
    default_branch: str | None,
) -> tuple[str, str | None, str | None]:
    ref_name = _validate_git_ref_name(ref_name)
    target_branch: str | None = None
    target_tag: str | None = None
    candidates: list[str] = []
    if ref_kind == "commit":
        if not ref_name:
            raise KnowledgeWeaverError(
                ErrorCode.INVALID_INPUT,
                "Git commit ref_kind requires a non-empty commit SHA in ref_name.",
            )
        candidates = [f"{ref_name}^{{commit}}"]
    elif ref_kind == "tag":
        if not ref_name:
            raise KnowledgeWeaverError(
                ErrorCode.INVALID_INPUT,
                "Git tag ref_kind requires a non-empty tag name in ref_name.",
            )
        target_tag = ref_name
        candidates = [f"refs/tags/{ref_name}^{{commit}}", f"{ref_name}^{{commit}}"]
    else:
        chosen_branch = ref_name or default_branch or "main"
        target_branch = chosen_branch
        candidates = [
            f"refs/heads/{chosen_branch}^{{commit}}",
            f"refs/remotes/origin/{chosen_branch}^{{commit}}",
            f"{chosen_branch}^{{commit}}",
        ]
        if ref_name is None:
            candidates.append("HEAD^{commit}")

    for spec in candidates:
        try:
            sha = _run_git(["rev-parse", "--verify", spec], cwd=mirror_dir)
            if sha:
                return sha, target_branch, target_tag
        except KnowledgeWeaverError:
            continue
    raise KnowledgeWeaverError(
        ErrorCode.MISSING_REFERENCE,
        f"Unable to resolve Git reference ({ref_kind}={ref_name or default_branch or 'HEAD'}).",
    )


class GitHubRepoSyncer:
    """Clones/fetches GitHub repos into managed local storage and extracts commit snapshots."""

    def __init__(self, storage_root: Path) -> None:
        self.storage_root = storage_root.resolve()
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._source_locks: dict[str, threading.Lock] = {}

    def _source_lock(self, source_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._source_locks.get(source_id)
            if lock is None:
                lock = threading.Lock()
                self._source_locks[source_id] = lock
            return lock

    def _source_root(self, source_id: str) -> Path:
        root = (self.storage_root / source_id).resolve()
        if self.storage_root not in root.parents:
            raise KnowledgeWeaverError(ErrorCode.PATH_DENIED, "Invalid GitHub storage path.")
        root.mkdir(parents=True, exist_ok=True)
        return root

    def sync(
        self,
        *,
        source_id: str,
        parsed: ParsedGitHubUrl,
        token: str | None = None,
        previous_commit_sha: str | None = None,
    ) -> GitSyncResult:
        """Clone or fetch the repo, resolve target commit, and write an immutable snapshot."""
        with self._source_lock(source_id):
            return self._sync_locked(
                source_id=source_id,
                parsed=parsed,
                token=token,
                previous_commit_sha=previous_commit_sha,
            )

    def _sync_locked(
        self,
        *,
        source_id: str,
        parsed: ParsedGitHubUrl,
        token: str | None = None,
        previous_commit_sha: str | None = None,
    ) -> GitSyncResult:
        # None allows the configured credential. An empty override keeps a public import anonymous.
        resolved_token = (
            (os.environ.get("KW_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN"))
            if token is None else token
        )
        source_root = self._source_root(source_id)
        mirror_dir = source_root / "mirror.git"
        is_remote_http = parsed.clone_url.startswith(("https://", "http://"))
        base_remote_config = ["-c", "protocol.file.allow=never"] if is_remote_http else []

        mirror_ready = mirror_dir.is_dir() and (mirror_dir / "HEAD").is_file()
        if not mirror_ready:
            clone_extra_config: list[str] = list(base_remote_config)
            for clone_attempt in range(1, 4):
                if mirror_dir.exists():
                    _rmtree_force(mirror_dir)
                try:
                    _run_git(
                        ["clone", "--bare", "--", parsed.clone_url, str(mirror_dir)],
                        token=resolved_token,
                        remote_url=parsed.clone_url,
                        extra_config=clone_extra_config or None,
                    )
                    break
                except KnowledgeWeaverError as exc:
                    if mirror_dir.exists():
                        _rmtree_force(mirror_dir)
                    if exc.retryable and clone_attempt < 3:
                        if (
                            "schannel" in str(exc).casefold()
                            and "http.sslbackend=openssl" not in clone_extra_config
                        ):
                            clone_extra_config = [
                                *base_remote_config,
                                "-c",
                                "http.sslbackend=openssl",
                                "-c",
                                "http.version=HTTP/1.1",
                            ]
                        time.sleep(float(clone_attempt))
                        continue
                    raise
        else:
            _run_git(
                [
                    "fetch",
                    "--prune",
                    "origin",
                    "+refs/heads/*:refs/heads/*",
                    "+refs/tags/*:refs/tags/*",
                ],
                cwd=mirror_dir,
                token=resolved_token,
                remote_url=parsed.clone_url,
                max_attempts=3,
                extra_config=base_remote_config or None,
            )

        remote_default = (
            _detect_remote_default_branch(
                mirror_dir,
                token=resolved_token,
                remote_url=parsed.clone_url,
            )
            if parsed.ref_kind == "branch" and parsed.ref_name is None
            else None
        )
        default_branch = remote_default or _detect_default_branch(mirror_dir)
        try:
            commit_sha, branch, tag = _resolve_target_commit(
                mirror_dir,
                ref_kind=parsed.ref_kind,
                ref_name=parsed.ref_name,
                default_branch=default_branch,
            )
        except KnowledgeWeaverError as exc:
            if (
                exc.code is ErrorCode.MISSING_REFERENCE
                and parsed.ref_kind == "commit"
                and parsed.ref_name
                and _COMMIT_SHA_RE.match(parsed.ref_name)
            ):
                # Some GitHub commits (e.g. unmerged PR heads) require an explicit commit fetch.
                _run_git(
                    ["fetch", "origin", parsed.ref_name],
                    cwd=mirror_dir,
                    token=resolved_token,
                    remote_url=parsed.clone_url,
                    max_attempts=3,
                )
                commit_sha, branch, tag = _resolve_target_commit(
                    mirror_dir,
                    ref_kind=parsed.ref_kind,
                    ref_name=parsed.ref_name,
                    default_branch=default_branch,
                )
            else:
                raise
        tree_sha = _run_git(["rev-parse", f"{commit_sha}^{{tree}}"], cwd=mirror_dir)
        parents_raw = _run_git(["show", "-s", "--format=%P", commit_sha], cwd=mirror_dir)
        parent_commit = parents_raw.split()[0] if parents_raw.strip() else None
        commit_message = _run_git(["show", "-s", "--format=%s", commit_sha], cwd=mirror_dir)
        author = _run_git(["show", "-s", "--format=%an", commit_sha], cwd=mirror_dir)

        snapshot_dir = self.materialize_snapshot(
            source_id=source_id,
            commit_sha=commit_sha,
            mirror_dir=mirror_dir,
        )
        changed = previous_commit_sha is None or previous_commit_sha != commit_sha
        return GitSyncResult(
            repo_mirror_dir=mirror_dir,
            snapshot_dir=snapshot_dir,
            commit_sha=commit_sha,
            tree_sha=tree_sha,
            branch=branch,
            tag=tag,
            parent_commit=parent_commit,
            default_branch=default_branch,
            commit_message=commit_message[:300],
            author=author[:120],
            synced_at=datetime.now(UTC),
            changed=changed,
        )

    def materialize_snapshot(
        self,
        *,
        source_id: str,
        commit_sha: str,
        mirror_dir: Path | None = None,
    ) -> Path:
        """Restore the exact file tree for commit_sha into an isolated snapshot directory."""
        if not _COMMIT_SHA_RE.match(commit_sha):
            raise KnowledgeWeaverError(ErrorCode.INVALID_INPUT, "Invalid Git commit SHA.")
        source_root = self._source_root(source_id)
        repo_dir = mirror_dir or (source_root / "mirror.git")
        if not repo_dir.exists():
            raise KnowledgeWeaverError(
                ErrorCode.MISSING_REFERENCE,
                f"Local Git mirror for source '{source_id}' does not exist.",
            )
        snapshots_root = source_root / "snapshots"
        snapshots_root.mkdir(parents=True, exist_ok=True)
        snapshot_dir = snapshots_root / commit_sha
        if snapshot_dir.exists() and any(snapshot_dir.iterdir()):
            return snapshot_dir

        # Only the published snapshot needs the SHA. Reserve a short, exclusive
        # sibling for extraction so Windows has room for nested repository files.
        tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp-", dir=snapshots_root))
        archive_file = tmp_dir.with_name(tmp_dir.name + ".zip")
        try:
            _run_git(
                ["archive", "--format=zip", "-o", str(archive_file), commit_sha],
                cwd=repo_dir,
            )
            try:
                archive_size = max(1, archive_file.stat().st_size)
                resolved_tmp = tmp_dir.resolve()
                actual_total_bytes = 0
                with zipfile.ZipFile(archive_file, "r") as zf:
                    members = zf.infolist()
                    if len(members) > MAX_ARCHIVE_MEMBERS:
                        raise KnowledgeWeaverError(
                            ErrorCode.LIMIT_EXCEEDED,
                            "Git repository archive exceeds the maximum entry count.",
                        )
                    for member in members:
                        raw_mode = member.external_attr >> 16
                        file_type = stat.S_IFMT(raw_mode)
                        if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
                            continue
                        raw_name = member.filename.rstrip("/")
                        if not raw_name:
                            continue
                        try:
                            relative = normalize_relative_path(raw_name)
                        except PathSafetyError:
                            continue
                        if any(
                            PureWindowsPath(part).is_reserved()
                            or part.endswith((" ", "."))
                            or any(char in '<>"|?*:' or ord(char) < 32 for char in part)
                            for part in relative.split("/")
                        ):
                            continue
                        target = (tmp_dir / relative).resolve()
                        if resolved_tmp not in target.parents:
                            continue
                        if member.is_dir() or file_type == stat.S_IFDIR:
                            target.mkdir(parents=True, exist_ok=True)
                            continue
                        effective_compress = max(1, min(member.compress_size, archive_size))
                        member_ratio_cap = effective_compress * MAX_ARCHIVE_COMPRESSION_RATIO
                        if (
                            member.file_size > MAX_ARCHIVE_UNCOMPRESSED_BYTES
                            or member.file_size > member_ratio_cap
                        ):
                            raise KnowledgeWeaverError(
                                ErrorCode.LIMIT_EXCEEDED,
                                "Git repository archive exceeds safe extraction limits.",
                            )
                        target.parent.mkdir(parents=True, exist_ok=True)
                        member_written = 0
                        with zf.open(member, "r") as src, target.open("wb") as dst:
                            while True:
                                chunk = src.read(65_536)
                                if not chunk:
                                    break
                                member_written += len(chunk)
                                actual_total_bytes += len(chunk)
                                if (
                                    actual_total_bytes > MAX_ARCHIVE_UNCOMPRESSED_BYTES
                                    or member_written > member_ratio_cap
                                ):
                                    raise KnowledgeWeaverError(
                                        ErrorCode.LIMIT_EXCEEDED,
                                        "Git repository archive exceeds safe extraction limits.",
                                    )
                                dst.write(chunk)
            finally:
                if archive_file.exists():
                    archive_file.unlink()
            if snapshot_dir.exists() and any(snapshot_dir.iterdir()):
                _rmtree_force(tmp_dir)
                return snapshot_dir
            if snapshot_dir.exists():
                _rmtree_force(snapshot_dir)
            _publish_snapshot(tmp_dir, snapshot_dir)
        except Exception:
            _rmtree_force(tmp_dir)
            raise
        return snapshot_dir
