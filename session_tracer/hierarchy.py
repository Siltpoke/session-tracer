"""Lightweight session -> turn -> step navigation index.

The flat `events` view is the primary surface; this adds the nesting a consumer
needs to walk the tree. One node per turn, parented at the session, with its leaf
event ids. No new leaf nodes are minted — the `event_ids` reuse the stable ids the
flat view already carries, so nothing is duplicated and nothing is invented (no
synthesised per-step status).
"""
from __future__ import annotations

from session_tracer.events import event_id
from session_tracer.parse import parse_ts
from session_tracer.turns import Turn


def _turn_id(turn: Turn) -> str:
    anchor = (turn.user_record.uuid if turn.user_record else None) or f"turn-{turn.index}"
    return event_id(anchor, "turn")


def _bounds(records) -> tuple[str | None, str | None]:
    # min/max over PARSEABLE timestamps, returning the ORIGINAL strings (order-proof;
    # same unit usage_summary's first_ts/last_ts use). None when no record has a ts.
    parsed = [(dt, r.timestamp) for r in records if (dt := parse_ts(r.timestamp)) is not None]
    if not parsed:
        return None, None
    return min(parsed, key=lambda p: p[0])[1], max(parsed, key=lambda p: p[0])[1]


def build_turn_index(turns: list[Turn], events: list[dict], session_id: str | None) -> list[dict]:
    ids_by_turn: dict[int, list[str]] = {}
    for e in events:
        ids_by_turn.setdefault(e["turn_index"], []).append(e["id"])
    out: list[dict] = []
    for t in turns:
        start, end = _bounds(t.records)
        out.append({
            "id": _turn_id(t),
            "index": t.index,
            "prompt_id": t.prompt_id,
            "parent_id": session_id,
            "start": start,
            "end": end,
            "event_ids": ids_by_turn.get(t.index, []),
        })
    return out
