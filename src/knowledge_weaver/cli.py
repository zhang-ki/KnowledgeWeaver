from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

_DEFAULT_API = "http://127.0.0.1:8000"


def _api_base() -> str:
    value = os.environ.get("KW_API_URL", _DEFAULT_API).strip().rstrip("/")
    parsed = urlsplit(value)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("KW_API_URL must point to a loopback HTTP address")
    return value


def _json_output(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _client() -> httpx.Client:
    return httpx.Client(timeout=30.0, follow_redirects=False, trust_env=False)


def _call(method: str, path: str, **kwargs: Any) -> httpx.Response:
    base = _api_base()
    with _client() as client:
        response = client.request(method, f"{base}{path}", **kwargs)
    if response.is_error:
        try:
            _json_output(response.json())
        except ValueError:
            print(f"Local API returned HTTP {response.status_code}.", file=sys.stderr)
        raise SystemExit(2)
    return response


def _doctor(_: argparse.Namespace) -> int:
    missing = [name for name in ("KW_DATABASE_URL",) if not os.environ.get(name, "").strip()]
    optional = {
        "KW_EMBEDDING_BASE_URL": "KW_EMBEDDING_MODEL",
        "KW_LOCAL_CHAT_URL": "KW_LOCAL_CHAT_MODEL",
    }
    incomplete = [
        name
        for name, companion in optional.items()
        if bool(os.environ.get(name, "").strip()) != bool(os.environ.get(companion, "").strip())
    ]
    missing_modules = [
        name
        for name in ("fastapi", "streamlit", "uvicorn", "sqlalchemy", "qdrant_client")
        if importlib.util.find_spec(name) is None
    ]
    try:
        resolved_api_url = _api_base()
    except ValueError:
        resolved_api_url = _DEFAULT_API
    remote_enabled = (
        os.environ.get("KW_ALLOW_REMOTE", "").strip().lower() in {"1", "true", "yes", "on"}
        and os.environ.get("KW_MODEL_OFFLINE", "").strip().lower() not in {"1", "true", "yes", "on"}
        and bool(os.environ.get("KW_LLM_BASE_URL", "").strip())
        and bool(os.environ.get("KW_LLM_MODEL", "").strip())
    )
    result: dict[str, Any] = {
        "api_url": resolved_api_url,
        "environment": "local + remote chat" if remote_enabled else "local only",
        "external_providers": "enabled" if remote_enabled else "disabled",
        "missing_required_settings": missing,
        "incomplete_optional_settings": incomplete,
        "missing_packages": missing_modules,
    }
    try:
        response = _call("GET", "/readyz")
        readiness = response.json()
        result["api"] = "reachable"
        result["readiness"] = readiness
        services = readiness.get("services") if isinstance(readiness, dict) else None
        if isinstance(services, dict) and "external_providers" in services:
            result["external_providers"] = services["external_providers"]
    except (httpx.HTTPError, ValueError) as exc:
        result["api"] = "unavailable"
        result["api_error"] = type(exc).__name__
    _json_output(result)
    ready = (
        result["api"] == "reachable"
        and not missing
        and not incomplete
        and not missing_modules
        and result.get("readiness", {}).get("services", {}).get("postgres") == "healthy"
    )
    return 0 if ready else 2


def _sources(args: argparse.Namespace) -> int:
    params: dict[str, Any] = {}
    if args.corpus_id:
        params["corpus_id"] = args.corpus_id
    if args.kind:
        params["kind"] = args.kind
    if args.status:
        params["status"] = args.status
    if args.origin_type:
        params["origin_type"] = args.origin_type
    response = _call("GET", "/v1/sources", params=params or None)
    _json_output(response.json())
    return 0


def _ingest(args: argparse.Namespace) -> int:
    source_body: dict[str, Any] = {
        "path": args.path,
        "kind": args.kind,
        "display_name": args.display_name,
        "license": args.license,
    }
    if args.corpus_id:
        source_body["corpus_id"] = args.corpus_id
    source = _call("POST", "/v1/sources", json=source_body).json()
    result = _call(
        "POST",
        "/v1/ingestions",
        json={
            "source_id": source["id"],
            "idempotency_key": args.idempotency_key or str(uuid4()),
            "strict": not args.allow_rejected_files,
        },
    ).json()
    _json_output({"source": source, "job": result})
    return 0


def _search(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "query": args.query,
        "channel": args.channel,
        "top_k": args.top_k,
        "source_ids": args.source_id,
    }
    if args.corpus_id:
        payload["corpus_id"] = args.corpus_id
    response = _call("POST", "/v1/retrievals", json=payload)
    _json_output(response.json())
    return 0


def _investigate(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "query": args.query,
        "idempotency_key": args.idempotency_key or str(uuid4()),
        "source_ids": args.source_id,
        "max_steps": args.max_steps,
        "timeout_seconds": args.timeout,
    }
    if args.corpus_id:
        payload["corpus_id"] = args.corpus_id
    submitted = _call("POST", "/v1/investigations", json=payload).json()
    if not args.wait:
        _json_output(submitted)
        return 0
    deadline = time.monotonic() + args.timeout + 15
    while time.monotonic() < deadline:
        result = _call("GET", f"/v1/investigations/{submitted['run_id']}").json()
        if result.get("state") != "running":
            _json_output(result)
            return 0 if result.get("state") == "succeeded" else 2
        time.sleep(1)
    _json_output(
        {"run_id": submitted["run_id"], "state": "running", "poll": "kw investigate --run-id"}
    )
    return 2


def _evaluate(_: argparse.Namespace) -> int:
    response = _call("GET", "/v1/experiments")
    _json_output(
        {
            "scope": "verified internal Dev evidence only",
            "formal_test_started": False,
            "evidence": response.json(),
        }
    )
    return 0


def _github_add(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "repo_url": args.repo_url,
        "kind": args.kind,
        "is_private": args.private,
        "ingest_immediately": not args.no_ingest,
        "strict": bool(args.strict),
    }
    if args.corpus_id:
        payload["corpus_id"] = args.corpus_id
    if args.ref_kind:
        payload["ref_kind"] = args.ref_kind
    if args.ref:
        payload["ref_name"] = args.ref
    if args.display_name:
        payload["display_name"] = args.display_name
    if args.idempotency_key:
        payload["idempotency_key"] = args.idempotency_key
    response = _call("POST", "/v1/sources/github", json=payload)
    _json_output(response.json())
    return 0


def _source_refresh(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "idempotency_key": args.idempotency_key or str(uuid4()),
        "strict": bool(args.strict),
        "retry_failed": bool(args.retry_failed),
    }
    if args.corpus_id:
        payload["corpus_id"] = args.corpus_id
    if args.ref_kind:
        payload["ref_kind"] = args.ref_kind
    if args.ref:
        payload["ref_name"] = args.ref
    response = _call("POST", f"/v1/sources/{args.source_id}/refresh", json=payload)
    _json_output(response.json())
    return 0


def _revisions(args: argparse.Namespace) -> int:
    params: dict[str, Any] = {"limit": args.limit}
    if args.corpus_id:
        params["corpus_id"] = args.corpus_id
    if args.branch:
        params["branch"] = args.branch
    if args.commit_prefix:
        params["commit_prefix"] = args.commit_prefix
    if args.since:
        params["since"] = args.since
    if args.until:
        params["until"] = args.until
    if args.offset:
        params["offset"] = args.offset
    response = _call("GET", f"/v1/sources/{args.source_id}/revisions", params=params)
    _json_output(response.json())
    return 0


def _diff(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "detail_level": args.detail,
        "include_impact": not args.no_impact,
        "use_llm_summary": args.llm_summary,
    }
    if args.corpus_id:
        payload["corpus_id"] = args.corpus_id
    if args.from_rev:
        payload["from_revision_id"] = args.from_rev
    if args.to_rev:
        payload["to_revision_id"] = args.to_rev
    if args.path:
        payload["path"] = args.path
    response = _call("POST", f"/v1/sources/{args.source_id}/diff", json=payload)
    _json_output(response.json())
    return 0


def _outline(args: argparse.Namespace) -> int:
    params: dict[str, Any] = {"max_depth": args.max_depth, "limit": args.limit}
    if args.corpus_id:
        params["corpus_id"] = args.corpus_id
    if args.source_id:
        params["source_id"] = args.source_id
    if args.path:
        params["path"] = args.path
    if args.revision_id:
        params["revision_id"] = args.revision_id
    response = _call("GET", "/v1/outline", params=params)
    _json_output(response.json())
    return 0


def _read_context(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "mode": args.mode,
        "window": args.window,
        "max_chars": args.max_chars,
    }
    if args.corpus_id:
        payload["corpus_id"] = args.corpus_id
    for key in (
        "evidence_id",
        "source_id",
        "path",
        "revision_id",
        "line_start",
        "line_end",
        "page_start",
        "page_end",
    ):
        val = getattr(args, key, None)
        if val is not None:
            payload[key] = val
    response = _call("POST", "/v1/context/read", json=payload)
    _json_output(response.json())
    return 0


def _grep(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "pattern": args.pattern,
        "regex": args.regex,
        "case_sensitive": not args.ignore_case,
        "context_lines": args.context_lines,
        "max_matches": args.max_matches,
    }
    if args.corpus_id:
        payload["corpus_id"] = args.corpus_id
    if args.source_id:
        payload["source_id"] = args.source_id
    if args.path_glob:
        payload["path_glob"] = args.path_glob
    if args.revision_id:
        payload["revision_id"] = args.revision_id
    response = _call("POST", "/v1/grep", json=payload)
    _json_output(response.json())
    return 0


def _call_graph(args: argparse.Namespace) -> int:
    params: dict[str, Any] = {
        "symbol": args.symbol,
        "direction": args.direction,
        "max_depth": args.max_depth,
    }
    if args.corpus_id:
        params["corpus_id"] = args.corpus_id
    if args.source_id:
        params["source_id"] = args.source_id
    if args.revision_id:
        params["revision_id"] = args.revision_id
    response = _call("GET", "/v1/call-graph", params=params)
    _json_output(response.json())
    return 0


def _poll_run(args: argparse.Namespace) -> int:
    result = _call("GET", f"/v1/investigations/{args.run_id}").json()
    _json_output(result)
    return 0 if result.get("state") == "succeeded" else 2


def _serve(args: argparse.Namespace) -> int:
    import asyncio

    import uvicorn

    from knowledge_weaver.api.app import install_windows_selector_policy

    install_windows_selector_policy()
    config = uvicorn.Config(
        "knowledge_weaver.api.app:app",
        host="127.0.0.1",
        port=args.port,
        workers=1,
        log_level="info",
    )
    server = uvicorn.Server(config)
    if os.name == "nt":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(server.serve())
    else:
        server.run()
    return 0


def _ui(args: argparse.Namespace) -> int:
    import subprocess
    from pathlib import Path

    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    env = dict(os.environ)
    if args.api_url:
        env["KW_API_URL"] = args.api_url
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(args.port),
            "--server.headless",
            "true",
        ],
        env=env,
        check=False,
    )
    return completed.returncode


def _mq_bridge(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from knowledge_weaver.api.mq_bridge import MqBridgeConfig, run_mq_bridge

    cfg = MqBridgeConfig.from_environment()
    if args.api_url:
        cfg = replace(cfg, api_url=args.api_url)
    if args.amqp_url:
        cfg = replace(cfg, amqp_url=args.amqp_url)
    run_mq_bridge(cfg)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kw", description="KnowledgeWeaver local product CLI")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="check local runtime and API readiness")
    doctor.set_defaults(handler=_doctor)

    serve = commands.add_parser("serve", help="start the loopback-only API server")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(handler=_serve)

    ui = commands.add_parser("ui", help="start the local Streamlit product UI")
    ui.add_argument("--port", type=int, default=8501)
    ui.add_argument("--api-url")
    ui.set_defaults(handler=_ui)

    mq_bridge = commands.add_parser(
        "mq-bridge", help="run the KnowSphere RabbitMQ kw-external-v1 bridge"
    )
    mq_bridge.add_argument("--amqp-url")
    mq_bridge.add_argument("--api-url")
    mq_bridge.set_defaults(handler=_mq_bridge)

    sources_cmd = commands.add_parser("sources", help="list registered sources and index metadata")
    sources_cmd.add_argument("--corpus-id")
    sources_cmd.add_argument("--kind", choices=("python_repo", "pdf", "docx", "markdown"))
    sources_cmd.add_argument("--status", choices=("indexed", "pending", "deleted", "all"))
    sources_cmd.add_argument("--origin-type", choices=("local", "github"))
    sources_cmd.set_defaults(handler=_sources)

    ingest = commands.add_parser("ingest", help="register and index an approved local folder")
    ingest.add_argument("--path", required=True)
    ingest.add_argument("--kind", choices=("python_repo", "pdf", "docx", "markdown"), required=True)
    ingest.add_argument("--corpus-id")
    ingest.add_argument("--display-name")
    ingest.add_argument("--license")
    ingest.add_argument("--idempotency-key")
    ingest.add_argument("--allow-rejected-files", action="store_true")
    ingest.set_defaults(handler=_ingest)

    search = commands.add_parser("search", help="retrieve generation-scoped evidence")
    search.add_argument("query")
    search.add_argument(
        "--channel",
        choices=("hybrid", "bm25", "dense", "symbol", "entity", "graph"),
        default="hybrid",
    )
    search.add_argument("--top-k", type=int, default=10)
    search.add_argument("--corpus-id")
    search.add_argument("--source-id", action="append")
    search.set_defaults(handler=_search)

    investigate = commands.add_parser(
        "investigate", help="run bounded evidence-grounded investigation"
    )
    investigate.add_argument("query", nargs="?")
    investigate.add_argument("--run-id")
    investigate.add_argument("--corpus-id")
    investigate.add_argument("--idempotency-key")
    investigate.add_argument("--source-id", action="append")
    investigate.add_argument("--max-steps", type=int, default=6)
    investigate.add_argument("--timeout", type=int, default=300)
    investigate.add_argument("--no-wait", dest="wait", action="store_false")
    investigate.set_defaults(handler=_investigate)

    poll = commands.add_parser("investigation-status", help="read a prior investigation run")
    poll.add_argument("run_id")
    poll.set_defaults(handler=_poll_run)

    evaluate = commands.add_parser("evaluate", help="show verified local internal evidence")
    evaluate.set_defaults(handler=_evaluate)

    gh_add = commands.add_parser(
        "github-add", help="register and import a GitHub repository source"
    )
    gh_add.add_argument("repo_url", help="https://github.com/<owner>/<repository>")
    gh_add.add_argument("--corpus-id")
    gh_add.add_argument("--ref-kind", choices=("branch", "tag", "commit"))
    gh_add.add_argument("--ref", help="branch name, tag name, or commit SHA")
    gh_add.add_argument("--kind", choices=("python_repo", "markdown"), default="python_repo")
    gh_add.add_argument("--display-name")
    gh_add.add_argument("--private", action="store_true")
    gh_add.add_argument("--no-ingest", action="store_true")
    gh_add.add_argument("--idempotency-key")
    gh_add.add_argument("--strict", action="store_true", default=False)
    gh_add.add_argument("--allow-rejected-files", dest="strict", action="store_false")
    gh_add.set_defaults(handler=_github_add)

    refresh = commands.add_parser(
        "source-refresh", help="fetch latest commit and re-index a GitHub source"
    )
    refresh.add_argument("source_id")
    refresh.add_argument("--corpus-id")
    refresh.add_argument("--ref-kind", choices=("branch", "tag", "commit"))
    refresh.add_argument("--ref")
    refresh.add_argument("--idempotency-key")
    refresh.add_argument("--strict", action="store_true", default=False)
    refresh.add_argument("--allow-rejected-files", dest="strict", action="store_false")
    refresh.add_argument("--retry-failed", action="store_true", default=False)
    refresh.set_defaults(handler=_source_refresh)

    revisions = commands.add_parser(
        "revisions", help="list historical SourceRevisions for a source"
    )
    revisions.add_argument("source_id")
    revisions.add_argument("--corpus-id")
    revisions.add_argument("--branch")
    revisions.add_argument("--commit-prefix")
    revisions.add_argument("--since", help="ISO-8601 start date/time (inclusive)")
    revisions.add_argument("--until", help="ISO-8601 end date/time (inclusive)")
    revisions.add_argument("--offset", type=int, default=0)
    revisions.add_argument("--limit", type=int, default=20)
    revisions.set_defaults(handler=_revisions)

    diff_cmd = commands.add_parser("diff", help="compare two revisions of a source across 5 layers")
    diff_cmd.add_argument("source_id")
    diff_cmd.add_argument("--corpus-id")
    diff_cmd.add_argument("--from-rev")
    diff_cmd.add_argument("--to-rev")
    diff_cmd.add_argument("--detail", choices=("summary", "standard", "full"), default="standard")
    diff_cmd.add_argument("--path")
    diff_cmd.add_argument("--no-impact", action="store_true")
    diff_cmd.add_argument("--llm-summary", action="store_true")
    diff_cmd.set_defaults(handler=_diff)

    outline_cmd = commands.add_parser("outline", help="browse document/code structure outline")
    outline_cmd.add_argument("--corpus-id")
    outline_cmd.add_argument("--source-id")
    outline_cmd.add_argument("--path")
    outline_cmd.add_argument("--revision-id")
    outline_cmd.add_argument("--max-depth", type=int, default=3)
    outline_cmd.add_argument("--limit", type=int, default=80)
    outline_cmd.set_defaults(handler=_outline)

    ctx_cmd = commands.add_parser(
        "read-context", help="expand chunk context or read explicit line/page range"
    )
    ctx_cmd.add_argument("--corpus-id")
    ctx_cmd.add_argument(
        "--mode", choices=("parent", "surrounding", "range"), default="surrounding"
    )
    ctx_cmd.add_argument("--evidence-id")
    ctx_cmd.add_argument("--source-id")
    ctx_cmd.add_argument("--path")
    ctx_cmd.add_argument("--revision-id")
    ctx_cmd.add_argument("--line-start", type=int)
    ctx_cmd.add_argument("--line-end", type=int)
    ctx_cmd.add_argument("--page-start", type=int)
    ctx_cmd.add_argument("--page-end", type=int)
    ctx_cmd.add_argument("--window", type=int, default=2)
    ctx_cmd.add_argument("--max-chars", type=int, default=6000)
    ctx_cmd.set_defaults(handler=_read_context)

    grep_cmd = commands.add_parser(
        "grep", help="exact literal or regex search across indexed sources"
    )
    grep_cmd.add_argument("pattern")
    grep_cmd.add_argument("--corpus-id")
    grep_cmd.add_argument("--regex", action="store_true")
    grep_cmd.add_argument("--ignore-case", action="store_true")
    grep_cmd.add_argument("--source-id")
    grep_cmd.add_argument("--path-glob")
    grep_cmd.add_argument("--revision-id")
    grep_cmd.add_argument("--context-lines", type=int, default=2)
    grep_cmd.add_argument("--max-matches", type=int, default=20)
    grep_cmd.set_defaults(handler=_grep)

    cg_cmd = commands.add_parser(
        "call-graph", help="trace Python callers/callees across files and revisions"
    )
    cg_cmd.add_argument("symbol")
    cg_cmd.add_argument("--corpus-id")
    cg_cmd.add_argument("--direction", choices=("callers", "callees", "both"), default="both")
    cg_cmd.add_argument("--max-depth", type=int, default=2)
    cg_cmd.add_argument("--source-id")
    cg_cmd.add_argument("--revision-id")
    cg_cmd.set_defaults(handler=_call_graph)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "investigate" and args.run_id:
        exit_code = _poll_run(argparse.Namespace(run_id=args.run_id))
    elif args.command == "investigate" and not args.query:
        parser.error("investigate requires a query unless --run-id is provided")
    else:
        handler = args.handler
        exit_code = handler(args)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
