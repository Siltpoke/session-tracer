"""Trust block: a truncated or corrupt transcript is never reported as whole."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from session_tracer.parse import ParseWarning, Record, parse_ts


@dataclass
class Integrity:
    complete: bool
    reasons: list[str] = field(default_factory=list)
    raw_line_count: int = 0
    parsed_line_count: int = 0
    conversation_count: int = 0
    parse_warnings: list[ParseWarning] = field(default_factory=list)
    broken_parent_links: int = 0
    transcript_hash: str = ""
    # --- trust signals v2 ---
    # Clock anomalies are ADVISORY: a skewed clock does not mean the transcript is
    # truncated or corrupt, so these never flip `complete`; they surface separately.
    clock_anomalies: list[str] = field(default_factory=list)
    unparseable_timestamps: int = 0
    clock_causal_violations: int = 0
    # Count cross-check: whether the non-blank byte-split line count matches the
    # parser's object + warning count. A mismatch means a line was silently dropped
    # (a parse regression) -> it DOES break completeness. None when not checked.
    line_count_reconciled: bool = True


def _clock_checks(records: list[Record]) -> tuple[int, int, list[str]]:
    by_uuid = {r.uuid: r for r in records if r.uuid is not None}
    unparseable = 0
    causal = 0
    for r in records:
        if isinstance(r.timestamp, str) and parse_ts(r.timestamp) is None:
            unparseable += 1
        parent = by_uuid.get(r.parent_uuid) if r.parent_uuid is not None else None
        if parent is not None:
            own = parse_ts(r.timestamp)
            pts = parse_ts(parent.timestamp)
            if own is not None and pts is not None and own < pts:
                causal += 1
    anomalies: list[str] = []
    if unparseable:
        anomalies.append("unparseable_timestamp")
    if causal:
        anomalies.append("clock_causal_violation")
    return unparseable, causal, anomalies


def check_integrity(
    path: str,
    records: list[Record],
    warnings: list[ParseWarning],
    raw_object_count: int | None = None,
) -> Integrity:
    with open(path, "rb") as fh:
        data = fh.read()

    reasons: list[str] = []
    for w in warnings:  # any parse warning blocks completeness
        if w.reason not in reasons:
            reasons.append(w.reason)

    stripped = data.rstrip()
    if not stripped.endswith(b"}"):
        reasons.append("trailing_partial_line")

    uuids = {r.uuid for r in records if r.uuid is not None}
    broken = sum(
        1 for r in records if r.parent_uuid is not None and r.parent_uuid not in uuids
    )
    if broken > 0:
        reasons.append("broken_parent_chain")

    raw_lines = sum(1 for ln in data.split(b"\n") if ln.strip())

    # Count cross-check (only when the caller supplies the parser's object count):
    # every non-blank line is either a parsed object or a recorded warning, by
    # construction. A divergence means a line vanished with neither -> silent drop.
    reconciled = True
    if raw_object_count is not None:
        reconciled = raw_lines == raw_object_count + len(warnings)
        if not reconciled:
            reasons.append("line_count_mismatch")

    unparseable_ts, causal, clock_anomalies = _clock_checks(records)

    return Integrity(
        complete=not reasons,
        reasons=reasons,
        raw_line_count=raw_lines,
        parsed_line_count=raw_lines - len(warnings),
        conversation_count=len(records),
        parse_warnings=list(warnings),
        broken_parent_links=broken,
        transcript_hash=hashlib.sha256(data).hexdigest(),
        clock_anomalies=clock_anomalies,
        unparseable_timestamps=unparseable_ts,
        clock_causal_violations=causal,
        line_count_reconciled=reconciled,
    )
