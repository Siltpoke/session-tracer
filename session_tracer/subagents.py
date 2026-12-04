"""Deterministic per-subagent ledger.

Modern Claude Code stores each subagent in its OWN files beside the main transcript:
``<transcript-stem>/subagents/agent-<id>.jsonl`` + ``agent-<id>.meta.json``. This module
reads them, rolls up each subagent's token/wall-time usage (reusing the usage core),
links the parent via ``meta.toolUseId`` → the main-thread ``Agent`` call, and resolves the
result as a POINTER (never a copied text blob — the text already lives in main-thread events).

Main-thread usage is NOT affected: a subagent's tokens stay inside its own ledger entry.
Every honesty case emits a flag; nothing is ever silently dropped.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from session_tracer.commands import extract_commands
from session_tracer.events import build_events
from session_tracer.files import extract_file_changes, redact_deep
from session_tracer.parse import parse_raw_lines, parse_transcript
from session_tracer.turns import pair_tool_calls, segment_turns
from session_tracer.usage import rollup_usage

META_SUFFIX = ".meta.json"
JSONL_SUFFIX = ".jsonl"
PREFIX = "agent-"
PARENT_TOOLS = frozenset({"Agent", "Task"})
# The stable prefix of a background launch acknowledgement (NOT the subagent's real result).
ASYNC_LAUNCH_ACK = "Async agent launched"


@dataclass
class SubagentEntry:
    agent_id: str
    agent_type: str | None
    description: str | None
    parent_tool_use_id: str | None
    spawn_depth: int | None
    is_built_in: bool | None
    request_shape: str | None
    non_interactive: bool | None
    finished: bool | None
    tokens: dict
    step_count: int
    wall_time: dict
    models: list = field(default_factory=list)
    efforts: list = field(default_factory=list)
    result_kind: str = "none"            # sync_tool_result | async_handback | none
    result_ref: dict | None = None       # {"line_uuid": ...} — a pointer into main-thread events
    prompt_ref: dict | None = None
    flags: list[str] = field(default_factory=list)
    # Deep-dive: the subagent's OWN internal activity, expanded by reusing the main extractors
    # (events / file_changes / commands). Empty when the agent jsonl is unavailable.
    events: list = field(default_factory=list)
    file_changes: list = field(default_factory=list)
    commands: list = field(default_factory=list)


def _subagents_dir(transcript_path: str) -> Path:
    return Path(transcript_path).with_suffix("") / "subagents"


def _strip(name: str, suffix: str) -> str:
    return name[len(PREFIX):-len(suffix)]


def expected_subagent_ids(transcript_path: str) -> set[str]:
    """Union of ids from meta files AND jsonl files (so an orphan jsonl is not invisible)."""
    d = _subagents_dir(transcript_path)
    if not d.is_dir():
        return set()
    ids: set[str] = set()
    for p in d.glob(f"{PREFIX}*{META_SUFFIX}"):
        ids.add(_strip(p.name, META_SUFFIX))
    for p in d.glob(f"{PREFIX}*{JSONL_SUFFIX}"):
        ids.add(_strip(p.name, JSONL_SUFFIX))
    return ids


def _rec_anchor(rec) -> str:
    # same anchor rule as events / usage / gate: a damaged record still gets a line-<n> anchor.
    return rec.uuid or f"line-{rec.line_no}"


def _result_text(result_block) -> str:
    if not isinstance(result_block, dict):
        return ""
    c = result_block.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _handback_uuid(main_records, agent_id: str) -> str | None:
    # A background subagent's real result returns as a main user record framed
    # `agent-message from="<agent_id>"`; point at it (it is already a main-thread event).
    needle = f'agent-message from="{agent_id}"'
    for r in main_records:
        if r.type != "user":
            continue
        for b in r.blocks:
            if isinstance(b, dict) and b.get("type") == "text" and needle in str(b.get("text", "")):
                return _rec_anchor(r)
    return None


def _load_meta(meta_path) -> tuple[dict, list[str]]:
    if not meta_path.is_file():
        return {}, ["meta_missing"]
    try:
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}, ["meta_unreadable"]
    if not isinstance(loaded, dict):
        return {}, ["meta_unreadable"]
    return loaded, []


def _resolve_parent(meta: dict, pairs_by_id: dict, main_records, aid: str):
    """Return (result_kind, result_ref, prompt_ref, flags) — all pointers are MAIN anchors.

    Only runs when the meta carries a toolUseId; an absent id means the meta itself is
    missing/unreadable (already flagged), so no parent flag is added here.
    """
    ptid = meta.get("toolUseId")
    if not ptid:
        return "none", None, None, []
    pair = pairs_by_id.get(ptid)
    if pair is None or pair.name not in PARENT_TOOLS:
        flag = "parent_not_in_main" if (meta.get("spawnDepth") or 0) > 1 else "parent_unmatched"
        return "none", None, None, [flag]
    prompt_ref = {"line_uuid": _rec_anchor(pair.call_record)} if pair.call_record else None
    # prefix match (not substring); lstrip so a leading newline/space is not misread as sync.
    if _result_text(pair.result).lstrip().startswith(ASYNC_LAUNCH_ACK):
        hb = _handback_uuid(main_records, aid)
        if hb:
            return "async_handback", {"line_uuid": hb}, prompt_ref, []
        # KNOWN-finished background agent with no handback: flag the under-report. An absent
        # 'finished' key is UNKNOWN, not finished → result_kind=none is signal enough, no flag.
        return "none", None, prompt_ref, (["handback_unresolved"] if meta.get("finished") is True else [])
    if pair.result_record:
        return "sync_tool_result", {"line_uuid": _rec_anchor(pair.result_record)}, prompt_ref, []
    return "none", None, prompt_ref, []


def _expand_internals(records, jsonl_path: Path) -> tuple[list, list, list]:
    """A subagent's own events / file_changes / commands, by reusing the main extractors.

    The subagent's conversation records are flagged `isSidechain=True` (they ARE a sidechain
    from the PARENT's view), which the main extractors skip. Viewed on their own, they are the
    subagent's main thread, so we flip the flag on this freshly-parsed, non-shared copy before
    extracting. All agent files sit flat in `subagents/`, so iterating them covers nested agents
    too; a parent file does not re-embed a child's records, so there is no double-count."""
    for r in records:
        r.is_sidechain = False
    raw_lines, _ = parse_raw_lines(str(jsonl_path))
    turns = segment_turns(records)
    pairs = pair_tool_calls(records)
    events = [asdict(e) for e in build_events(turns)]
    file_changes = [asdict(f) for f in extract_file_changes(raw_lines, pairs)]
    commands = [asdict(c) for c in extract_commands(pairs, turns)]
    return events, file_changes, commands


def extract_subagents(transcript_path: str, main_pairs) -> list[SubagentEntry]:
    d = _subagents_dir(transcript_path)
    if not d.is_dir():
        return []
    try:
        main_records, _ = parse_transcript(transcript_path)
    except OSError:
        main_records = []
    pairs_by_id = {p.call_id: p for p in (main_pairs or [])}
    entries: list[SubagentEntry] = []
    for aid in sorted(expected_subagent_ids(transcript_path)):
        meta, flags = _load_meta(d / f"{PREFIX}{aid}{META_SUFFIX}")

        jsonl_path = d / f"{PREFIX}{aid}{JSONL_SUFFIX}"
        sub_events: list = []
        sub_files: list = []
        sub_commands: list = []
        if jsonl_path.is_file():
            records, _ = parse_transcript(str(jsonl_path))
            roll = rollup_usage(records)
            # rollup first (it reads tokens regardless of sidechain); THEN expand internals,
            # which flips is_sidechain on this same non-shared record copy.
            sub_events, sub_files, sub_commands = _expand_internals(records, jsonl_path)
        else:
            flags.append("agent_file_unavailable")
            roll = rollup_usage([])

        if meta.get("finished") is False:
            flags.append("unfinished")
        if roll["partial_tokens"]:
            flags.append("partial_tokens")

        result_kind, result_ref, prompt_ref, parent_flags = _resolve_parent(
            meta, pairs_by_id, main_records, aid)
        flags += parent_flags

        entry = SubagentEntry(
            agent_id=aid,
            agent_type=meta.get("agentType"),
            description=redact_deep(meta.get("description")) if meta.get("description") else None,
            parent_tool_use_id=meta.get("toolUseId"),
            spawn_depth=meta.get("spawnDepth"),
            is_built_in=meta.get("isBuiltIn"),
            request_shape=meta.get("requestShape"),
            non_interactive=meta.get("requestNonInteractive"),
            finished=meta.get("finished"),
            tokens=roll["tokens"],
            step_count=roll["step_count"],
            wall_time=roll["wall_time"],
            models=roll["models"],
            efforts=roll["efforts"],
            result_kind=result_kind,
            result_ref=result_ref,
            prompt_ref=prompt_ref,
            flags=flags,
            events=sub_events,
            file_changes=sub_files,
            commands=sub_commands,
        )
        entries.append(entry)
    return entries
