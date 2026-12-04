"""Assemble the open-format trace and write it to the global trace dir."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from session_tracer.commands import extract_commands
from session_tracer.dependencies import extract_dependencies
from session_tracer.events import build_events
from session_tracer.files import extract_file_changes
from session_tracer.hierarchy import build_turn_index
from session_tracer.hooks import extract_gate_decisions, extract_hook_events
from session_tracer.integrity import check_integrity
from session_tracer.intent import extract_intent
from session_tracer.interaction import extract_interaction
from session_tracer.parse import parse_raw_lines, parse_transcript
from session_tracer.safety import extract_safety
from session_tracer.scene import extract_scene
from session_tracer.subagents import extract_subagents
from session_tracer.touchpoints import extract_touchpoints, summarize_touchpoints
from session_tracer.turns import pair_tool_calls, segment_turns
from session_tracer.usage import extract_usage

SCHEMA_VERSION = "0.20.0"  # 0.20.0: user_asks noise filter — drop isCompactSummary recap, add has_pasted_content flag
# 0.19.0: user_asks[].replying_to — preceding assistant proposal (prose-reply context)
# 0.18.0: intent.user_asks + first_user_intent skips slash-command machinery
# 0.17.0: gate_decisions self-describe — gated_tool_name + gated_tool_input
# 0.16.0: dependencies v0 (subagent DAG: nodes/edges/concurrency)


def _first(records, attr):
    for r in records:
        v = getattr(r, attr)
        if v:
            return v
    return None


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return "" if content is None else str(content)


def _build_result_text_map(event_lists: list[list[dict]]) -> dict[str, str]:
    """Map each tool_call event id → its paired tool_result's redacted text.

    tool_call and tool_result share the native tool_use_id: the tool_call's
    block_key is that id, the tool_result's payload carries it. Spans main +
    every subagent so a subagent WebFetch gets its body hash too.
    """
    by_tuid: dict[str, str] = {}
    for evs in event_lists:
        for e in evs:
            if e.get("kind") == "tool_result":
                tuid = (e.get("payload") or {}).get("tool_use_id")
                if tuid:
                    by_tuid[tuid] = _result_text((e.get("payload") or {}).get("content"))
    out: dict[str, str] = {}
    for evs in event_lists:
        for e in evs:
            if e.get("kind") == "tool_call":
                tuid = (e.get("ref") or {}).get("block_key")
                if tuid in by_tuid:
                    out[e.get("id")] = by_tuid[tuid]
    return out


def build_trace(path: str) -> dict:
    records, warnings = parse_transcript(path)
    raw_lines, _ = parse_raw_lines(path)
    integrity = check_integrity(path, records, warnings, raw_object_count=len(raw_lines))
    turns = segment_turns(records)
    pairs = pair_tool_calls(records)
    usage = extract_usage(turns)
    events_dicts = [asdict(e) for e in build_events(turns)]
    # tool_use_id -> the tool_call event's already-redacted {name, input}; lets a gate row
    # name the tool it gated. block_key of a tool_call event IS the tool_use_id.
    tool_calls_by_id = {
        e["ref"]["block_key"]: e["payload"] for e in events_dicts if e["kind"] == "tool_call"
    }
    subagents_dicts = [asdict(s) for s in extract_subagents(str(path), pairs)]
    commands_dicts = [asdict(c) for c in extract_commands(pairs, turns)]
    result_text_by_id = _build_result_text_map(
        [events_dicts] + [s.get("events") or [] for s in subagents_dicts]
    )
    touchpoints = extract_touchpoints(
        events_dicts, commands_dicts, subagents_dicts, result_text_by_id
    )
    # Full "return to the exact scene" coordinate set, source-tagged per field. This is the
    # single home for session/repo/code/machine coordinates — write_trace derives its output
    # path from here (see cli.py); there is no separate `identity` block.
    scene = extract_scene(records, str(path))
    session_id = ((scene.get("session") or {}).get("session_id") or {}).get("value")
    file_change_objs = extract_file_changes(raw_lines, pairs, session_id)
    usage_summary_dict = asdict(usage.summary)
    return {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "agent": "claude-code",
            "agent_version": _first(records, "version"),
            "transcript_path": str(path),
            "transcript_hash": integrity.transcript_hash,
        },
        "scene": scene,
        "integrity": asdict(integrity),
        # session -> turn -> step navigation index; leaves reuse the flat events' stable ids.
        "turns": build_turn_index(turns, events_dicts, session_id),
        "events": events_dicts,
        "file_changes": [asdict(f) for f in file_change_objs],
        "intent": asdict(extract_intent(turns, pairs)),
        "interaction": asdict(extract_interaction(turns, pairs)),
        "subagents": subagents_dicts,
        "dependencies": extract_dependencies(
            subagents_dicts, events_dicts, usage_summary_dict.get("wall_time")
        ),
        "usage": [asdict(s) for s in usage.steps],
        "usage_summary": usage_summary_dict,
        "commands": commands_dicts,
        "hook_events": [asdict(e) for e in extract_hook_events(raw_lines, turns)],
        "gate_decisions": [asdict(g) for g in extract_gate_decisions(records, turns, tool_calls_by_id)],
        "touchpoints": [asdict(t) for t in touchpoints],
        "touchpoints_summary": summarize_touchpoints(touchpoints),
        "safety": asdict(extract_safety(pairs, turns, session_id)),
    }


def write_trace(trace: dict, out_dir: str | None, session_id: str, project: str) -> Path:
    base = Path(out_dir) if out_dir else Path.home() / ".session-traces"
    dest = base / project / f"{session_id}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(trace, indent=2, ensure_ascii=False))
        os.replace(tmp, dest)  # atomic: never a truncated trace at dest
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return dest
