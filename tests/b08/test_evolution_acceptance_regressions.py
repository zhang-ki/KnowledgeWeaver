"""Regression coverage for KnowledgeWeaver Evolution acceptance findings."""

import os
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from knowledge_weaver.api.models import JobView, SourceRefreshCreate
from knowledge_weaver.api.runtime import LocalProduct
from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.evolution import github_source
from knowledge_weaver.evolution.diff_engine import analyze_python_file
from knowledge_weaver.evolution.github_source import GitSyncResult
from knowledge_weaver.storage.schema import GitHubSourceRow, SourceRow

_ROOT = Path(__file__).resolve().parents[2]
_EVOLUTION_TABLES = {"github_sources", "source_revisions", "generation_source_revisions"}
_PRE_EVOLUTION_REVISION = "0002_corpus_active_generation_fk"


def test_evolution_import_in_fresh_process() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from knowledge_weaver.evolution import GitHubRepoSyncer, compute_version_diff",
        ],
        env={**os.environ, "PYTHONPATH": str(_ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_ast_signatures_include_defaults_for_all_parameter_kinds() -> None:
    first = analyze_python_file(
        "app/auth.py",
        "def verify(token=None, /, fallback=False, *, strict=True): pass",
    )
    second = analyze_python_file(
        "app/auth.py",
        "def verify(token=None, /, fallback=False, *, strict=False): pass",
    )
    assert first is not None and second is not None
    assert first.symbols["verify"].signature == (
        "def verify(token=None, /, fallback=False, *, strict=True)"
    )
    assert second.symbols["verify"].signature == (
        "def verify(token=None, /, fallback=False, *, strict=False)"
    )


def test_alembic_evolution_tables_are_owned_by_revision_0003(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = f"sqlite:///{(tmp_path / 'alembic.sqlite').as_posix()}"
    monkeypatch.setenv("KW_DATABASE_URL", url)
    config = Config(str(_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(_ROOT / "migrations"))
    engine = sa.create_engine(url)
    try:
        command.upgrade(config, _PRE_EVOLUTION_REVISION)
        previous_tables = set(sa.inspect(engine).get_table_names())
        assert {"corpora", "sources", "generations"} <= previous_tables
        assert not previous_tables & _EVOLUTION_TABLES
        command.upgrade(config, "head")
        assert set(sa.inspect(engine).get_table_names()) == previous_tables | _EVOLUTION_TABLES
        command.downgrade(config, _PRE_EVOLUTION_REVISION)
        assert set(sa.inspect(engine).get_table_names()) == previous_tables
        command.upgrade(config, "head")
        assert set(sa.inspect(engine).get_table_names()) == previous_tables | _EVOLUTION_TABLES
    finally:
        engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_failed", [False, True])
async def test_refresh_retries_same_commit_only_when_requested(
    tmp_path: Path, retry_failed: bool
) -> None:
    sha = "a" * 40
    source = SimpleNamespace(logical_uri=str(tmp_path), deleted_at=None, corpus_id="corpus")
    github = SimpleNamespace(
        repo_url="https://github.com/owner/repo",
        ref_kind="branch",
        ref_name="main",
        last_commit_sha=sha,
        is_private=False,
    )
    session = SimpleNamespace(
        get=AsyncMock(),
        commit=AsyncMock(),
    )

    async def get_row(model, _key):
        return {SourceRow: source, GitHubSourceRow: github}[model]

    session.get.side_effect = get_row

    @asynccontextmanager
    async def database_session():
        yield session

    product = LocalProduct.__new__(LocalProduct)
    product.config = SimpleNamespace(corpus_id="corpus", multi_corpus=False)
    product.database = SimpleNamespace(session=database_session)
    product.github_syncer = Mock()
    product.github_syncer.sync.return_value = GitSyncResult(
        repo_mirror_dir=tmp_path,
        snapshot_dir=tmp_path,
        commit_sha=sha,
        tree_sha="b" * 40,
        branch="main",
        tag=None,
        parent_commit=None,
        default_branch="main",
        commit_message="",
        author="Tester",
        synced_at=datetime.now(UTC),
        changed=False,
    )
    submit = AsyncMock(
        return_value=JobView(job_id="existing-job", operation="ingestion", state="running")
    )
    product._submit_ingestion_with_metadata = submit
    result = await product.refresh_source(
        "source", SourceRefreshCreate(idempotency_key="original-key", retry_failed=retry_failed)
    )
    assert result["changed"] is False
    if retry_failed:
        assert result["job"]["job_id"] == "existing-job"
        submit.assert_awaited_once()
        assert submit.await_args.args[0].idempotency_key == "original-key"
        assert submit.await_args.args[0].retry_failed is True
        assert submit.await_args.kwargs["revision_metadata"]["commit_sha"] == sha
    else:
        assert result["job"] is None
        submit.assert_not_awaited()


def test_git_env_inherits_os_proxy_even_with_no_proxy_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "KW_GIT_PROXY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", "pypi.tuna.tsinghua.edu.cn,localhost,127.0.0.1")
    monkeypatch.setattr(
        github_source,
        "_read_os_system_proxies",
        lambda: {"https": "http://127.0.0.1:7897", "http": "http://127.0.0.1:7897"},
    )
    monkeypatch.setattr(github_source, "_is_proxy_reachable", lambda _url: True)

    env, args = github_source._git_env(None, remote_url="https://github.com/owner/repo.git")
    assert "http.proxy=http://127.0.0.1:7897" in args
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:7897"
    assert "127.0.0.1" in env["NO_PROXY"] and "localhost" in env["NO_PROXY"]

    # Loopback remotes must never inherit the proxy.
    _, local_args = github_source._git_env(None, remote_url="http://127.0.0.1:18080/repo.git")
    assert not any(a.startswith("http.proxy=") for a in local_args)

    # Unreachable stale OS proxy must be ignored rather than breaking direct access.
    monkeypatch.setattr(github_source, "_is_proxy_reachable", lambda _url: False)
    _, unreachable_args = github_source._git_env(None, remote_url="https://github.com/owner/repo.git")
    assert not any(a.startswith("http.proxy=") for a in unreachable_args)


def test_run_git_retries_transient_network_errors_and_never_retries_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(github_source.time, "sleep", lambda _s: None)
    monkeypatch.setattr(github_source, "_read_os_system_proxies", dict)

    calls: list[list[str]] = []

    def flaky_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(cmd)
        if len(calls) == 1:
            return SimpleNamespace(
                returncode=128,
                stdout="",
                stderr="fatal: unable to access 'https://github.com/o/r.git/': "
                "schannel: failed to receive handshake, SSL/TLS connection failed",
            )
        return SimpleNamespace(returncode=0, stdout="deadbeef\tHEAD\n", stderr="")

    monkeypatch.setattr(github_source.subprocess, "run", flaky_run)
    out = github_source._run_git(
        ["ls-remote", "origin", "HEAD"],
        remote_url="https://github.com/o/r.git",
        max_attempts=3,
    )
    assert out == "deadbeef\tHEAD"
    assert len(calls) == 2
    assert "http.sslbackend=openssl" in calls[1]
    assert "http.version=HTTP/1.1" in calls[1]

    # Permanent 401 auth errors must not retry and must scrub token + proxy password.
    auth_calls = 0

    def auth_fail(_cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        nonlocal auth_calls
        auth_calls += 1
        return SimpleNamespace(
            returncode=128,
            stdout="",
            stderr="fatal: Authentication failed (401) tok=ghp_secret999 via http://u:pxpass88@127.0.0.1:7897",
        )

    monkeypatch.setenv("KW_GIT_PROXY", "http://u:pxpass88@127.0.0.1:7897")
    monkeypatch.setattr(github_source.subprocess, "run", auth_fail)
    with pytest.raises(KnowledgeWeaverError) as exc_info:
        github_source._run_git(
            ["ls-remote", "origin", "HEAD"],
            token="ghp_secret999",
            remote_url="https://github.com/o/r.git",
            max_attempts=3,
        )
    assert auth_calls == 1
    assert exc_info.value.code is ErrorCode.PROVIDER_UNAVAILABLE
    assert exc_info.value.retryable is False
    assert "ghp_secret999" not in str(exc_info.value)
    assert "pxpass88" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_diff_renamed_and_modified_markdown_cites_changed_line_not_heading() -> None:
    """Acceptance regression #1: renamed/modified Markdown diff evidence must point to changed line 3, not line 1 heading."""
    from knowledge_weaver.core.ids import deterministic_id
    from knowledge_weaver.evolution.diff_engine import compute_version_diff
    from knowledge_weaver.evolution.models import SourceRevisionRecord
    from knowledge_weaver.models import Document, Evidence, MarkdownLocator
    from knowledge_weaver.tools.workspace_reader import DocumentBundle, RevisionSnapshotData

    source_id = deterministic_id("src", "harbor-md")

    def _bundle(rel_path: str, time_val: str, rev_tag: str, *, historical: bool) -> DocumentBundle:
        text = f"# Harbor operations\n\nOpening time: {time_val}\n"
        doc_id = deterministic_id("doc", f"{rev_tag}:{rel_path}")
        doc = Document(
            id=doc_id,
            source_id=source_id,
            relative_path=rel_path,
            raw_hash=deterministic_id("hash", f"{rev_tag}:{time_val}").replace("-", "") * 2,
            parser_fingerprint="md-v1",
            normalized_text=text,
        )
        ev_heading = Evidence(
            id=deterministic_id("ev", f"{rev_tag}:h1"),
            chunk_id=deterministic_id("chk", f"{rev_tag}:h1"),
            provenance_id=deterministic_id("prov", f"{rev_tag}:h1"),
            locator=MarkdownLocator(
                path=rel_path,
                line_start=1,
                line_end=1,
            ),
            quote="# Harbor operations",
            start=0,
            end=19,
        )
        ev_body = Evidence(
            id=deterministic_id("ev", f"{rev_tag}:line3"),
            chunk_id=deterministic_id("chk", f"{rev_tag}:line3"),
            provenance_id=deterministic_id("prov", f"{rev_tag}:line3"),
            locator=MarkdownLocator(
                path=rel_path,
                line_start=3,
                line_end=3,
            ),
            quote=f"Opening time: {time_val}",
            start=21,
            end=21 + len(f"Opening time: {time_val}"),
        )
        return DocumentBundle(
            source_id=source_id,
            source_kind="markdown",
            document=doc,
            source_name="Harbor Notes",
            chunks=[],
            evidences=[ev_heading, ev_body],
            is_historical=historical,
        )

    def _snap(rev_tag: str, rel_path: str, time_val: str, *, historical: bool) -> RevisionSnapshotData:
        return RevisionSnapshotData(
            revision=SourceRevisionRecord(
                revision_id=deterministic_id("rev", rev_tag),
                source_id=source_id,
                manifest_hash=deterministic_id("mf", rev_tag).replace("-", "") * 2,
                origin_type="local",
                revision_status="superseded" if historical else "ready",
                is_current=not historical,
                imported_at=datetime.now(UTC),
            ),
            source_name="Harbor Notes",
            source_kind="markdown",
            documents=[_bundle(rel_path, time_val, rev_tag, historical=historical)],
            is_historical=historical,
        )

    # 1. Renamed file (acceptance_notes.md -> acceptance_notes_v2.md)
    report, evs, hist_ids = await compute_version_diff(
        _snap("v1", "acceptance_notes.md", "08:43", historical=True),
        _snap("v2", "acceptance_notes_v2.md", "09:26", historical=False),
        detail_level="full",
    )
    ev_by_id = {ev.id: ev for ev in evs}
    assert len(report.file_diffs) == 1
    assert report.file_diffs[0].change_type == "renamed"
    assert len(report.text_hunks) == 1
    hunk = report.text_hunks[0]
    assert hunk.from_evidence_id is not None
    assert hunk.to_evidence_id is not None
    from_ev = ev_by_id[hunk.from_evidence_id]
    to_ev = ev_by_id[hunk.to_evidence_id]
    assert isinstance(from_ev.locator, MarkdownLocator)
    assert isinstance(to_ev.locator, MarkdownLocator)
    assert from_ev.locator.line_start == 3 and "08:43" in from_ev.quote
    assert to_ev.locator.line_start == 3 and "09:26" in to_ev.quote
    assert report.file_diffs[0].from_evidence_ids[0] == from_ev.id
    assert report.file_diffs[0].to_evidence_ids[0] == to_ev.id
    assert from_ev.id in hist_ids and to_ev.id not in hist_ids

    # 2. Same-path modification also resolves to changed line 3
    report_same, evs_same, _ = await compute_version_diff(
        _snap("v1-same", "acceptance_notes.md", "08:43", historical=True),
        _snap("v2-same", "acceptance_notes.md", "09:26", historical=False),
        detail_level="standard",
    )
    ev_same_by_id = {ev.id: ev for ev in evs_same}
    assert report_same.file_diffs[0].change_type == "modified"
    assert "08:43" in ev_same_by_id[report_same.file_diffs[0].from_evidence_ids[0]].quote
    assert "09:26" in ev_same_by_id[report_same.file_diffs[0].to_evidence_ids[0]].quote
