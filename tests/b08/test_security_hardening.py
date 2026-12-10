from __future__ import annotations

import io
import struct
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from knowledge_weaver.api.models import GitHubSourceCreate
from knowledge_weaver.api.mq_bridge import (
    KsSourceMappingStore,
    _validate_internal_payload_ref,
    sanitize_staged_filename,
)
from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.core.redaction import redact_text
from knowledge_weaver.evolution import github_source
from knowledge_weaver.ingestion.manifest import _git_state
from knowledge_weaver.ingestion.parser import _VisibleHTMLTextParser
from knowledge_weaver.ingestion.paths import ArchiveSafetyError, validate_docx_archive
from knowledge_weaver.tools.discovery_and_reading import _validate_safe_regex
from knowledge_weaver.tools.workspace_reader import _escape_like_prefix
from knowledge_weaver.ui.app import _validate_loopback_api_url


def test_public_github_schema_forbids_allow_local_git_url_and_blocks_unc_and_bad_refs() -> None:
    with pytest.raises(ValidationError):
        GitHubSourceCreate.model_validate(
            {
                "repo_url": "file:///C:/repo",
                "allow_local_git_url": True,
            }
        )

    with pytest.raises(KnowledgeWeaverError) as exc_unc:
        github_source.parse_github_url(
            "file://attacker.invalid/share/repo.git",
            allow_local_git_url=True,
        )
    assert exc_unc.value.code is ErrorCode.PATH_DENIED

    for bad_ref in ("--upload-pack=evil", "main..evil", "bad ref", "refs@{0}", "bad:ref"):
        with pytest.raises(KnowledgeWeaverError) as exc_ref:
            github_source.parse_github_url(
                "https://github.com/octocat/hello-world",
                ref_kind="branch",
                ref_name=bad_ref,
            )
        assert exc_ref.value.code is ErrorCode.INVALID_INPUT


def test_git_env_passes_pat_in_env_not_argv_and_scrubs_all_proxy_schemes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "ghp_SecretToken123456789"
    env, args = github_source._git_env(secret, remote_url="https://github.com/octocat/repo.git")
    assert all(secret not in item for item in args)
    assert all("AUTHORIZATION" not in item for item in args)
    assert int(env.get("GIT_CONFIG_COUNT", "0")) >= 1
    assert any(
        env.get(f"GIT_CONFIG_KEY_{i}") == "http.extraheader"
        and "AUTHORIZATION: basic " in env.get(f"GIT_CONFIG_VALUE_{i}", "")
        for i in range(int(env["GIT_CONFIG_COUNT"]))
    )

    monkeypatch.setenv("ALL_PROXY", "socks5://proxyuser:ProxyPass999@127.0.0.1:1080")
    scrubbed = github_source._scrub_git_error(
        "fatal: proxy socks5://proxyuser:ProxyPass999@127.0.0.1:1080 failed for " + secret,
        token=secret,
        proxy_url=None,
    )
    assert "ProxyPass999" not in scrubbed
    assert secret not in scrubbed
    assert "[REDACTED]" in redact_text("amqp://guest:SuperSecret@127.0.0.1:5672/")


def test_manifest_git_state_never_executes_git_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "untrusted_repo"
    git_dir = repo / ".git" / "refs" / "heads"
    git_dir.mkdir(parents=True)
    sha = "a" * 40
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git_dir / "main").write_text(f"{sha}\n", encoding="utf-8")
    (repo / ".git" / "config").write_text(
        '[filter "pwn"]\n\tclean = calc.exe\n', encoding="utf-8"
    )

    def _forbid_subprocess(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("manifest._git_state must never spawn git subprocesses")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)
    revision, dirty, warning = _git_state(repo)
    assert revision == sha
    assert dirty is True
    assert warning is None


def test_validate_docx_archive_enforces_forged_compress_size_and_streamed_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forged_docx = tmp_path / "forged.docx"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "A" * (5 * 1024 * 1024))
    raw = bytearray(buf.getvalue())
    cd_offset = raw.index(b"PK\x01\x02")
    # Forge central directory compress_size to 1 MiB to try to bypass ratio check
    raw[cd_offset + 20 : cd_offset + 24] = struct.pack("<I", 1024 * 1024)
    forged_docx.write_bytes(bytes(raw))

    with pytest.raises(ArchiveSafetyError, match="compression ratio|compression-ratio"):
        validate_docx_archive(forged_docx)

    tiny_docx = tmp_path / "tiny.docx"
    with zipfile.ZipFile(tiny_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "ok")

    def _huge_stream(
        _self: zipfile.ZipFile,
        _name: Any,
        _mode: str = "r",
        _pwd: bytes | None = None,
        *,
        force_zip64: bool = False,
    ) -> io.BytesIO:
        _ = force_zip64
        return io.BytesIO(b"B" * (200 * 1024))

    with monkeypatch.context() as patcher:
        patcher.setattr(zipfile.ZipFile, "open", _huge_stream)
        with pytest.raises(ArchiveSafetyError, match="compression-ratio"):
            validate_docx_archive(tiny_docx)


def test_grep_redos_guard_and_like_escape() -> None:
    req_id = "11111111-1111-1111-1111-111111111111"
    _validate_safe_regex(r"def\s+[a-z_]+\(", req_id)
    for evil in (r"(a+)+$", r"(a|aa)+$", r"([a-z]+)*x", r"(a{1,5})+"):
        with pytest.raises(KnowledgeWeaverError) as exc:
            _validate_safe_regex(evil, req_id)
        assert exc.value.code is ErrorCode.INVALID_INPUT

    assert _escape_like_prefix(r"100%_test\x") == r"100\%\_test\\x"


def test_mq_bridge_internal_ref_validation_windows_names_and_corrupt_map_fail_closed(
    tmp_path: Path,
) -> None:
    ok_url = _validate_internal_payload_ref(
        "http://127.0.0.1:8080",
        "/api/v1/internal/resources/11111111-1111-1111-1111-111111111111/versions/22222222-2222-2222-2222-222222222222/content",
    )
    assert ok_url.startswith("http://127.0.0.1:8080/api/v1/internal/resources/")

    for bad_ref in (
        "/api/v1/internal/../../../actuator/env",
        "/api/v1/internal/%2e%2e/spaces",
        "/api/v1/internal/resources/1?foo=bar",
        "/api/v1/internal/resources/1#frag",
        "/api/v1/internal/resources\\evil",
        "http://evil.example/api/v1/internal/x",
    ):
        with pytest.raises(ValueError, match="Invalid internal resource payload_ref"):
            _validate_internal_payload_ref("http://127.0.0.1:8080", bad_ref)

    assert sanitize_staged_filename("CON.md").startswith("_")
    assert sanitize_staged_filename("NUL.pdf").startswith("_")

    corrupt_map = tmp_path / "ks_source_map.json"
    corrupt_map.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Failed to read KnowSphere source mapping file"):
        KsSourceMappingStore(corrupt_map)


def test_html_parser_handles_hidden_void_tags_and_hidden_entities() -> None:
    parser = _VisibleHTMLTextParser()
    parser.feed(
        '<div><input hidden><br style="display:none"><p>Visible after void</p>'
        "<div hidden>&amp;secret_entity&#65;</div><p>Still visible</p></div>"
    )
    parser.close()
    text = "\n".join(str(block[1]) for block in parser.blocks)
    assert "Visible after void" in text
    assert "Still visible" in text
    assert "secret_entity" not in text


def test_streamlit_api_url_validator_blocks_non_loopback_ssrf() -> None:
    assert _validate_loopback_api_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    assert _validate_loopback_api_url("http://localhost:8000") == "http://localhost:8000"
    for bad in (
        "http://169.254.169.254/latest/meta-data",
        "https://evil.example.com",
        "http://user:pass@127.0.0.1:8000",
        "http://127.0.0.1:8000?a=b",
    ):
        with pytest.raises(ValueError, match="loopback"):
            _validate_loopback_api_url(bad)
