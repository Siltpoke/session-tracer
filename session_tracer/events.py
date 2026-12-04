"""Flat ordered events with stable, collision-free ids (the join key for all consumers)."""
from __future__ import annotations

from dataclasses import dataclass, field

from session_tracer.files import redact_deep
from session_tracer.parse import event_id  # re-exported: see parse.event_id (moved to break a cycle)
from session_tracer.turns import Turn

__all__ = ["Event", "event_id", "build_events"]


@dataclass
class Event:
    id: str
    turn_index: int
    kind: str  # user_text | assistant_text | thinking | tool_call | tool_result
    ref: dict  # anchor: {"line_uuid": ..., "block_key": ...}
    payload: dict = field(default_factory=dict)


def build_events(turns: list[Turn]) -> list[Event]:
    """One event per content block, in turn/record/block order.

    block_key is the block index, except tool_use / tool_result which use the
    native tool_use id so several tool_use blocks on one line never collide.
    """
    events: list[Event] = []
    for turn in turns:
        for rec in turn.records:
            line_uuid = rec.uuid or f"line-{rec.line_no}"  # never drop: fallback anchor
            seen: set[str] = set()
            for i, b in enumerate(rec.blocks):
                if not isinstance(b, dict):
                    continue
                t = b.get("type")
                key = str(i)
                if t == "text":
                    kind = "user_text" if rec.type == "user" else "assistant_text"
                    payload = {"text": redact_deep(b.get("text", ""))}
                elif t == "thinking":
                    kind = "thinking"
                    payload = {"thinking": redact_deep(b.get("thinking", ""))}
                elif t == "tool_use":
                    kind = "tool_call"
                    key = str(b.get("id") or i)
                    payload = {"name": b.get("name", ""), "input": redact_deep(b.get("input") or {})}
                elif t == "tool_result":
                    kind = "tool_result"
                    key = str(b.get("tool_use_id") or i)
                    payload = {"tool_use_id": b.get("tool_use_id"), "content": redact_deep(b.get("content"))}
                else:
                    continue
                if key in seen:  # duplicate native id on one line: disambiguate by index
                    key = f"{key}#{i}"
                seen.add(key)
                events.append(
                    Event(
                        id=event_id(line_uuid, key),
                        turn_index=turn.index,
                        kind=kind,
                        ref={"line_uuid": line_uuid, "block_key": key},
                        payload=payload,
                    )
                )
    return events
