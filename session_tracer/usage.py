"""Per-step token usage extraction.

One API message spans several JSONL lines sharing one ``message.id`` with identical
``message.usage``; we emit ONE step per distinct message id (first line wins) so
tokens are never multiplied by line count. Main thread only (segment_turns already
drops sidechains; we re-check defensively). Never mutates Record.raw.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .events import event_id
from .files import redact_deep
from .turns import Turn


@dataclass
class UsageStep:
    ref: dict
    turn_index: int
    model: str | None = None
    requested_model: str | None = None
    effort: str | None = None
    service_tier: str | None = None
    speed: str | None = None
    timestamp: str | None = None
    thinking_ms: int | None = None
    stop_reason: str | None = None
    tokens: dict = field(default_factory=dict)
    server_tool_use: dict = field(default_factory=dict)
    iterations: list | None = None
    flags: list[str] = field(default_factory=list)
    id: str = ""  # stable join key = event_id(line_uuid, "usage")


def _dig(d, *path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _num(v):
    # bool is an int subclass; a bool is not a token count.
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    return None


def _usage_steps_from_records(
    records, turn_index: int, *, allow_sidechain: bool, seen: set[str] | None = None
) -> list[UsageStep]:
    # Keep the dedup key + first-line anchor in sync with gate.py's expected_usage derivation.
    # allow_sidechain=True is for a subagent's own file (entirely sidechain); the main thread uses False.
    steps: list[UsageStep] = []
    if seen is None:
        seen = set()
    for rec in records:
            if rec.type != "assistant" or (rec.is_sidechain and not allow_sidechain):
                continue
            raw = rec.raw if isinstance(rec.raw, dict) else {}
            msg = raw.get("message")
            usage = msg.get("usage") if isinstance(msg, dict) else None
            if not isinstance(usage, dict):
                continue
            anchor = rec.uuid or f"line-{rec.line_no}"
            key = msg.get("id") or anchor  # fallback
            if key in seen:
                continue
            seen.add(key)

            partial = False

            # partial_tokens = a required token field (input/output) was missing or
            # non-numeric; optional fields (cache_*, thinking) absent is normal and
            # not flagged. Absent/non-numeric always maps to 0.
            def tok(*path, required=False):
                nonlocal partial
                n = _num(_dig(usage, *path))
                if n is None:
                    if required:
                        partial = True
                    return 0
                return n

            tokens = {
                "input": tok("input_tokens", required=True),
                "output": tok("output_tokens", required=True),
                "cache_read": tok("cache_read_input_tokens"),
                "cache_creation": tok("cache_creation_input_tokens"),
                "cache_creation_1h": tok("cache_creation", "ephemeral_1h_input_tokens"),
                "cache_creation_5m": tok("cache_creation", "ephemeral_5m_input_tokens"),
                "thinking": tok("output_tokens_details", "thinking_tokens"),
            }
            stu = usage.get("server_tool_use")
            server = {
                "web_search": _num(_dig(stu, "web_search_requests")) or 0,
                "web_fetch": _num(_dig(stu, "web_fetch_requests")) or 0,
            }
            iters = usage.get("iterations")
            steps.append(UsageStep(
                ref={"line_uuid": anchor},
                id=event_id(anchor, "usage"),
                turn_index=turn_index,
                model=msg.get("model"),
                requested_model=raw.get("requestedModel"),
                effort=raw.get("effort") or raw.get("perTurnEffort"),
                service_tier=usage.get("service_tier"),
                speed=usage.get("speed"),
                timestamp=rec.timestamp,
                thinking_ms=_num(raw.get("thinkingDurationMs")),
                stop_reason=msg.get("stop_reason"),
                tokens=tokens,
                server_tool_use=server,
                iterations=redact_deep(iters) if isinstance(iters, list) else None,
                flags=["partial_tokens"] if partial else [],
            ))
    return steps


def extract_usage_steps(turns: list[Turn]) -> list[UsageStep]:
    """Main-thread per-step usage, deduped across the whole session by message.id."""
    steps: list[UsageStep] = []
    seen: set[str] = set()
    for turn in turns:
        steps.extend(_usage_steps_from_records(
            turn.records, turn.index, allow_sidechain=False, seen=seen))
    return steps


def rollup_usage(records) -> dict:
    """Token/wall-time rollup over one agent's OWN records (all sidechain) — no turns.

    Reuses the same per-message.id dedup + token mapping as the main thread, but keeps
    the result SEPARATE from the session usage_summary (subagent tokens are not folded in).
    """
    steps = _usage_steps_from_records(records, 0, allow_sidechain=True)
    return {
        "tokens": _sum_tokens(steps),
        "step_count": len(steps),
        "wall_time": _wall_time(steps),
        "models": list(dict.fromkeys(s.model for s in steps if s.model)),
        "efforts": list(dict.fromkeys(s.effort for s in steps if s.effort)),
        "partial_tokens": any("partial_tokens" in s.flags for s in steps),
    }


_TOTAL_KEYS = ("input", "output", "cache_read", "cache_creation", "thinking")


@dataclass
class UsageSummary:
    totals: dict
    cache_hit_rate: float | None
    step_count: int
    by_turn: list[dict]
    wall_time: dict
    derived: bool = True


@dataclass
class UsageResult:
    steps: list[UsageStep]
    summary: UsageSummary


def _sum_tokens(steps: list[UsageStep]) -> dict:
    return {k: sum(s.tokens.get(k, 0) for s in steps) for k in _TOTAL_KEYS}


def _parse_ts(ts):
    if not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:  # naive vs aware cannot be compared; assume UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _wall_time(steps: list[UsageStep]) -> dict:
    # min/max over parseable timestamps (order-proof); duration null with < 2 valid ts.
    parsed = [(dt, s.timestamp) for s in steps if (dt := _parse_ts(s.timestamp)) is not None]
    if not parsed:
        return {"first_ts": None, "last_ts": None, "duration_s": None}
    first = min(parsed, key=lambda p: p[0])
    last = max(parsed, key=lambda p: p[0])
    duration = int((last[0] - first[0]).total_seconds()) if len(parsed) >= 2 else None
    return {"first_ts": first[1], "last_ts": last[1], "duration_s": duration}


def summarize_steps(steps: list[UsageStep]) -> UsageSummary:
    totals = _sum_tokens(steps)
    denom = totals["cache_read"] + totals["cache_creation"] + totals["input"]
    rate = totals["cache_read"] / denom if denom else None

    by_idx: dict[int, list[UsageStep]] = {}
    for s in steps:
        by_idx.setdefault(s.turn_index, []).append(s)
    by_turn = [{"turn_index": i, "tokens": _sum_tokens(g)} for i, g in sorted(by_idx.items())]

    return UsageSummary(totals=totals, cache_hit_rate=rate, step_count=len(steps),
                        by_turn=by_turn, wall_time=_wall_time(steps))


def extract_usage(turns: list[Turn]) -> UsageResult:
    steps = extract_usage_steps(turns)
    return UsageResult(steps=steps, summary=summarize_steps(steps))
