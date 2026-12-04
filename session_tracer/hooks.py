"""Hook / gate event flow.

Two observable FACT streams, never a judgement about whether a hook SHOULD have fired or a
rejection was correct (that is the consumer's call):
- hook firings — from `type: "attachment"` records (which `parse_transcript` skips, so read the raw
  stream). Four statuses, exactly the ones real transcripts carry; a genuine exit-2 block is a status
  we would add the day a sample appears, never fabricated.
- gate decisions — from `permissionDecision` on the `user` tool_result record for the gated call.

Hook output (stdout/stderr/injected content) is stored as a {size, sha256, preview} fingerprint over
REDACTED text, never the full bulk (a session can have hundreds of firings): the fact without the dump; full
content stays reachable from the transcript via the anchor.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

from session_tracer.events import event_id
from session_tracer.files import redact_secrets
from session_tracer.parse import Record
from session_tracer.turns import Turn

_STATUS = {
    "hook_success": "success",
    "hook_additional_context": "additional_context",
    "hook_non_blocking_error": "non_blocking_error",
    "hook_deferred_tool": "deferred",
}

_PREVIEW_CHARS = 200


@dataclass
class OutputRef:
    size: int
    sha256: str
    preview: str


@dataclass
class GateDecision:
    ref: dict
    turn_index: int | None
    decision: str
    source: str | None
    reason_type: str | None
    denial_kind: str | None
    gated_tool_use_id: str | None
    gated_tool_name: str | None = None   # joined from gated_tool_use_id → tool_call event
    gated_tool_input: dict | None = None  # the tool_call's already-redacted input (full, not a summary)
    id: str = ""  # stable join key = event_id(line_uuid, "gate")


@dataclass
class HookEvent:
    ref: dict
    turn_index: int | None
    event: str
    hook_name: str
    status: str
    exit_code: int | None
    duration_ms: int | None
    tool_name: str | None
    gated_tool_use_id: str | None
    permission_mode: str | None
    held_back: bool
    stdout: dict | None
    stderr: dict | None
    content: dict | None
    id: str = ""  # stable join key = event_id(line_uuid, "hook")


def _turn_index_map(turns: list[Turn]) -> dict[str, int]:
    """record uuid -> its turn index (main-thread records only; turns already exclude sidechain)."""
    return {r.uuid: t.index for t in turns for r in t.records if r.uuid}


def _turn_index_for(parent_uuid: str | None, uuid_to_turn: dict[str, int]) -> int | None:
    return uuid_to_turn.get(parent_uuid) if parent_uuid else None


def _output_ref(text) -> dict | None:
    """Fingerprint of a hook output field over REDACTED text; None when the field is empty."""
    if not text or not isinstance(text, str):
        return None
    red = redact_secrets(text)
    # size in BYTES, same unit the sha256 is taken over (red.encode()); preview stays char-bounded.
    return asdict(OutputRef(size=len(red.encode()), sha256=hashlib.sha256(red.encode()).hexdigest(),
                            preview=red[:_PREVIEW_CHARS]))


def _is_hook_attachment(d: dict) -> bool:
    if d.get("type") != "attachment":
        return False
    a = d.get("attachment")
    return isinstance(a, dict) and ("hookEvent" in a or "hookName" in a)


def extract_hook_events(raw_lines: list[dict], turns: list[Turn]) -> list[HookEvent]:
    uuid_to_turn = _turn_index_map(turns)
    events: list[HookEvent] = []
    for n, d in enumerate(raw_lines):
        if not _is_hook_attachment(d) or d.get("isSidechain"):
            continue
        a = d["attachment"]
        status = _STATUS.get(a.get("type"))
        if status is None:  # an unseen attachment type: skip, never invent a status
            continue
        tool_name = a.get("toolName")
        # uuid-less hook lines take a positional fallback (same `… or line-N`
        # convention as events/commands/gate) so two of them never share an id.
        hook_uuid = d.get("uuid") or f"line-{n}"
        events.append(HookEvent(
            ref={"line_uuid": hook_uuid},
            id=event_id(hook_uuid, "hook"),
            turn_index=_turn_index_for(d.get("parentUuid"), uuid_to_turn),
            event=a.get("hookEvent", ""),
            hook_name=a.get("hookName", ""),
            status=status,
            exit_code=a.get("exitCode"),
            duration_ms=a.get("durationMs"),
            tool_name=tool_name,
            gated_tool_use_id=a.get("toolUseID") if tool_name else None,
            permission_mode=a.get("permissionMode"),
            held_back=status == "deferred",
            stdout=_output_ref(a.get("stdout")),
            stderr=_output_ref(a.get("stderr")),
            content=_output_ref(a.get("content")),
        ))
    return events


def _tool_result_use_id(r: Record) -> str | None:
    """The tool_use_id of the tool_result block this gate record carries; sourceToolUseID is
    often null, so read it from the record's own block."""
    for b in r.blocks:
        if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id"):
            return b["tool_use_id"]
    return None


def extract_gate_decisions(records: list[Record], turns: list[Turn],
                           tool_calls: dict | None = None) -> list[GateDecision]:
    """`tool_calls` maps tool_use_id -> the tool_call event's {"name", "input"} (already redacted),
    so a gate row self-describes which tool it gated. An id absent from the map (dangling, or the
    gate carries none) leaves name/input None — never invented."""
    tool_calls = tool_calls or {}
    uuid_to_turn = _turn_index_map(turns)
    out: list[GateDecision] = []
    for r in records:
        if r.is_sidechain:
            continue
        pd = r.raw.get("permissionDecision") if isinstance(r.raw, dict) else None
        if not isinstance(pd, dict):
            continue
        gate_uuid = r.uuid or f"line-{r.line_no}"
        tool_use_id = _tool_result_use_id(r)
        tc = tool_calls.get(tool_use_id) if tool_use_id else None
        out.append(GateDecision(
            ref={"line_uuid": gate_uuid},
            id=event_id(gate_uuid, "gate"),
            turn_index=uuid_to_turn.get(r.uuid),
            decision=pd.get("decision", ""),
            source=pd.get("source"),
            reason_type=pd.get("reasonType"),
            denial_kind=r.raw.get("toolDenialKind"),
            gated_tool_use_id=tool_use_id,
            gated_tool_name=tc.get("name") if tc else None,
            gated_tool_input=tc.get("input") if tc else None,
        ))
    return out
