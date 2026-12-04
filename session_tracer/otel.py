"""Crosswalk: session-tracer fields -> OpenTelemetry gen_ai.* attributes.

A MAPPING layer, not a rewrite: the open-format trace keeps its own
field names; these helpers turn trace pieces into gen_ai.*-keyed attribute dicts at
EXPORT time. The whole gen_ai semconv is still experimental (0 of 63 attributes
stable as of 2026-11, and the conventions just moved to a dedicated repo), so
keeping the crosswalk a separate layer means a name change upstream touches one
table here, never the stored trace.

Fields OTel has NO standard name for keep an ``anthropic.*`` vendor-namespaced key
(the OTel-sanctioned way to carry vendor extensions) instead of a faked gen_ai.*
name. Every ``anthropic.*`` key is OUR convention, not the standard — a deliberate
choice, not invented silently.

Nothing here is wired into ``build_trace``; the trace schema is unchanged.
"""
from __future__ import annotations

PROVIDER = "anthropic"

# Inspectable mapping table (field path in the trace -> emitted attribute name).
# gen_ai.* = a clean 1:1 with the standard; anthropic.* = vendor extension (ours).
CROSSWALK: dict[str, str] = {
    "scene.session.session_id": "gen_ai.conversation.id",
    "usage[].requested_model": "gen_ai.request.model",
    "usage[].model": "gen_ai.response.model",
    "usage[].tokens.input": "gen_ai.usage.input_tokens",
    "usage[].tokens.output": "gen_ai.usage.output_tokens",
    "usage[].stop_reason": "gen_ai.response.finish_reasons",
    "events[tool_call].payload.name": "gen_ai.tool.name",
    "events[tool_call].ref.block_key": "gen_ai.tool.call.id",
    "subagents[].agent_id": "gen_ai.agent.id",
    # --- no standard gen_ai.* name -> anthropic.* vendor namespace (ours) ---
    "usage[].tokens.cache_read": "anthropic.usage.cache_read_tokens",
    "usage[].tokens.cache_creation": "anthropic.usage.cache_creation_tokens",
    "usage[].tokens.cache_creation_1h": "anthropic.usage.cache_creation_1h_tokens",
    "usage[].tokens.cache_creation_5m": "anthropic.usage.cache_creation_5m_tokens",
    "usage[].tokens.thinking": "anthropic.usage.thinking_tokens",
    "usage[].thinking_ms": "anthropic.response.thinking_ms",
    "usage[].effort": "anthropic.request.effort",
    "usage[].speed": "anthropic.request.speed",
    "usage[].service_tier": "anthropic.request.service_tier",
}


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def conversation_attrs(session_id: str | None) -> dict:
    """Session-level attributes shared by every span of the conversation."""
    return _drop_none({
        "gen_ai.conversation.id": session_id,
        "gen_ai.provider.name": PROVIDER,
    })


def usage_step_to_attrs(step: dict) -> dict:
    """A usage step = one LLM call -> a `chat` operation's attributes."""
    tokens = step.get("tokens") or {}
    out = {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": step.get("requested_model"),
        "gen_ai.response.model": step.get("model"),
        "gen_ai.usage.input_tokens": tokens.get("input"),
        "gen_ai.usage.output_tokens": tokens.get("output"),
        # anthropic.* (ours): OTel has no standard name for these
        "anthropic.usage.cache_read_tokens": tokens.get("cache_read"),
        "anthropic.usage.cache_creation_tokens": tokens.get("cache_creation"),
        "anthropic.usage.cache_creation_1h_tokens": tokens.get("cache_creation_1h"),
        "anthropic.usage.cache_creation_5m_tokens": tokens.get("cache_creation_5m"),
        "anthropic.usage.thinking_tokens": tokens.get("thinking"),
        "anthropic.response.thinking_ms": step.get("thinking_ms"),
        "anthropic.request.effort": step.get("effort"),
        "anthropic.request.speed": step.get("speed"),
        "anthropic.request.service_tier": step.get("service_tier"),
    }
    sr = step.get("stop_reason")
    if sr is not None:
        out["gen_ai.response.finish_reasons"] = [sr]  # OTel finish_reasons is an array
    return _drop_none(out)


def tool_call_to_attrs(event: dict) -> dict:
    """A flat `tool_call` event -> an `execute_tool` operation's attributes."""
    payload = event.get("payload") or {}
    ref = event.get("ref") or {}
    return _drop_none({
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": payload.get("name"),
        "gen_ai.tool.call.id": ref.get("block_key"),  # the native tool_use id
    })


def subagent_to_attrs(sub: dict) -> dict:
    """A subagent entry -> an `invoke_agent` operation's attributes."""
    return _drop_none({
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.id": sub.get("agent_id"),
    })
