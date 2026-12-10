"""Native OpenAI-compatible Chat Completions function-calling contracts and parser."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError, ProviderUnavailable
from knowledge_weaver.models import ModelTokenUsage

from ._common import StructuredResponseInvalid, parse_token_usage, validate_json_response

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Function schema registered in the Chat Completions `tools` array."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Parsed `tool_calls` item emitted by the chat model."""

    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolChatRequest:
    """One multi-turn Chat Completions request with native `tools`."""

    messages: list[dict[str, Any]]
    tools: list[ToolSpec]
    tool_choice: Literal["auto", "required", "none"] = "auto"
    response_schema: dict[str, Any] | None = None
    max_output_tokens: int = 1024
    timeout_seconds: float = 60.0


@dataclass(frozen=True, slots=True)
class ToolChatResult:
    """Normalized model turn containing either `tool_calls` or a validated JSON answer."""

    tool_calls: list[ToolCall]
    content: str | None
    parsed_json: dict[str, Any] | None
    assistant_message: dict[str, Any]
    finish_reason: str | None
    usage: ModelTokenUsage
    provider_request_id: str | None
    model: str
    revision: str


@runtime_checkable
class ToolCallingProvider(Protocol):
    """Internal protocol implemented by generation providers supporting native `tools`."""

    async def generate_tool_turn(self, request: ToolChatRequest) -> ToolChatResult: ...


def _decode_json_object(raw: str) -> Any:
    """Decode a JSON object from raw model output, tolerating optional prose or code fences."""
    stripped = raw.strip()
    candidates: list[str] = [stripped]
    fenced = _FENCED_JSON_RE.search(stripped)
    if fenced is not None:
        candidates.append(fenced.group(1).strip())
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        candidates.append(stripped[first : last + 1].strip())

    seen: set[str] = set()
    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
    raise last_error or json.JSONDecodeError("empty JSON content", stripped, 0)


def estimate_tool_request_tokens(request: ToolChatRequest) -> int:
    """Conservatively estimate prompt tokens across messages, tool specs, and schema."""
    parts: list[str] = [json.dumps(request.messages, ensure_ascii=False)]
    if request.tool_choice != "none" and request.tools:
        parts.append(
            json.dumps(
                [spec.to_openai_tool() for spec in request.tools],
                ensure_ascii=False,
            )
        )
    if request.response_schema is not None:
        parts.append(json.dumps(request.response_schema, ensure_ascii=False, sort_keys=True))
    joined = "\n".join(parts)
    return max(1, (len(joined.encode("utf-8")) + 3) // 4)


def parse_openai_tool_chat_response(
    body: dict[str, Any],
    *,
    model: str,
    tool_choice: Literal["auto", "required", "none"],
    response_schema: dict[str, Any] | None,
) -> ToolChatResult:
    """Parse an OpenAI-compatible Chat Completions response into `ToolChatResult`."""
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ProviderUnavailable(
            "provider response did not match the Chat Completions contract",
            category="response_invalid",
            retryable=False,
        )
    choice = choices[0]
    finish_reason_raw = choice.get("finish_reason")
    finish_reason = finish_reason_raw if isinstance(finish_reason_raw, str) else None
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ProviderUnavailable(
            "provider response message must be a JSON object",
            category="response_invalid",
            retryable=False,
        )

    usage = parse_token_usage(body.get("usage"))
    revision_val = body.get("model")
    revision = revision_val if isinstance(revision_val, str) and revision_val else model
    provider_request_id = body.get("id") if isinstance(body.get("id"), str) else None

    raw_tool_calls = message.get("tool_calls")
    if raw_tool_calls is not None and not isinstance(raw_tool_calls, list):
        raise ProviderUnavailable(
            "provider response tool_calls field must be a list",
            category="response_invalid",
            retryable=False,
        )

    if raw_tool_calls:
        if tool_choice == "none":
            raise KnowledgeWeaverError(
                ErrorCode.SCHEMA_INVALID,
                "model emitted tool_calls when tool_choice was set to 'none'",
            )
        parsed_calls: list[ToolCall] = []
        normalized_wire_calls: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for item in raw_tool_calls:
            if not isinstance(item, dict):
                raise KnowledgeWeaverError(
                    ErrorCode.SCHEMA_INVALID,
                    "each item in message.tool_calls must be an object",
                )
            call_id = item.get("id")
            call_type = item.get("type", "function")
            fn = item.get("function")
            if (
                not isinstance(call_id, str)
                or not call_id.strip()
                or call_type != "function"
                or not isinstance(fn, dict)
            ):
                raise KnowledgeWeaverError(
                    ErrorCode.SCHEMA_INVALID,
                    "tool_call entry must include a non-empty id, type='function', and "
                    "function object",
                )
            if call_id in seen_ids:
                raise KnowledgeWeaverError(
                    ErrorCode.SCHEMA_INVALID,
                    "duplicate tool_call_id in assistant response",
                )
            seen_ids.add(call_id)
            fn_name = fn.get("name")
            if not isinstance(fn_name, str) or not fn_name.strip():
                raise KnowledgeWeaverError(
                    ErrorCode.SCHEMA_INVALID,
                    "tool_call function.name must be a non-empty string",
                )
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, dict):
                args_obj = raw_args
                args_raw_str = json.dumps(raw_args, ensure_ascii=False, separators=(",", ":"))
            elif isinstance(raw_args, str):
                args_raw_str = raw_args if raw_args.strip() else "{}"
                try:
                    decoded = json.loads(args_raw_str)
                except json.JSONDecodeError:
                    raise KnowledgeWeaverError(
                        ErrorCode.SCHEMA_INVALID,
                        f"tool_call '{fn_name}' arguments must be valid JSON",
                    ) from None
                if not isinstance(decoded, dict):
                    raise KnowledgeWeaverError(
                        ErrorCode.SCHEMA_INVALID,
                        f"tool_call '{fn_name}' arguments must decode to a JSON object",
                    )
                args_obj = decoded
            else:
                raise KnowledgeWeaverError(
                    ErrorCode.SCHEMA_INVALID,
                    f"tool_call '{fn_name}' arguments must be a JSON string or object",
                )

            parsed_calls.append(
                ToolCall(
                    id=call_id,
                    name=fn_name,
                    arguments_raw=args_raw_str,
                    arguments=args_obj,
                )
            )
            normalized_wire_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": args_raw_str,
                    },
                }
            )

        content_val = message.get("content")
        content_str = content_val if isinstance(content_val, str) else ""
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": content_str,
            "tool_calls": normalized_wire_calls,
        }
        return ToolChatResult(
            tool_calls=parsed_calls,
            content=content_val if isinstance(content_val, str) else None,
            parsed_json=None,
            assistant_message=assistant_msg,
            finish_reason=finish_reason,
            usage=usage,
            provider_request_id=provider_request_id,
            model=model,
            revision=revision,
        )

    if message.get("function_call") is not None:
        raise ProviderUnavailable(
            f"Configured model '{model}' returned legacy function_call without Chat Completions "
            "tool_calls; native function calling is required.",
            category="tool_calling_unsupported",
            retryable=False,
        )

    if tool_choice == "required":
        raise ProviderUnavailable(
            f"Configured model '{model}' did not return tool_calls when tool_choice='required'; "
            "native function calling is not supported.",
            category="tool_calling_unsupported",
            retryable=False,
        )

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        reasoning_exhausted = bool(
            finish_reason == "length"
            and not str(content or "").strip()
            and str(message.get("reasoning_content") or "").strip()
        )
        if reasoning_exhausted:
            raise StructuredResponseInvalid(
                "provider final response exhausted output tokens during reasoning",
                diagnostic={
                    "failure_stage": "content_json_parse",
                    "finish_reason": finish_reason,
                    "content_truncated": True,
                    "reasoning_exhausted": True,
                },
            )
        raise ProviderUnavailable(
            "provider response message contained neither tool_calls nor non-empty content",
            category="response_invalid",
            retryable=False,
        )

    parsed_json: dict[str, Any] | None = None
    if response_schema is not None:
        try:
            decoded_answer = _decode_json_object(content)
        except json.JSONDecodeError:
            raise StructuredResponseInvalid(
                "provider final response content was not valid JSON",
                diagnostic={
                    "failure_stage": "content_json_parse",
                    "finish_reason": finish_reason,
                    "content_truncated": finish_reason == "length",
                },
            ) from None
        parsed_json = validate_json_response(decoded_answer, response_schema)

    return ToolChatResult(
        tool_calls=[],
        content=content,
        parsed_json=parsed_json,
        assistant_message={"role": "assistant", "content": content},
        finish_reason=finish_reason,
        usage=usage,
        provider_request_id=provider_request_id,
        model=model,
        revision=revision,
    )
