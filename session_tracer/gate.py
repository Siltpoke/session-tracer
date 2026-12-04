"""Deterministic context-loss gate: did the trace lose facts the transcript holds?

No LLM, no network. Three checks: fact coverage, evidence locatability, diff equivalence.
Main-thread facts only: v0 deliberately excludes sidechain events.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from collections import Counter

from session_tracer.files import EDIT_TOOLS, edit_path, redact_secrets
from session_tracer.parse import parse_raw_lines, parse_transcript
from session_tracer.subagents import expected_subagent_ids
from session_tracer.touchpoints import extract_touchpoints


@dataclass
class GateResult:
    passed: bool
    fact_coverage: float
    uncovered: list[str] = field(default_factory=list)
    unlocatable: list[str] = field(default_factory=list)
    diff_mismatches: list[str] = field(default_factory=list)
    usage_uncovered: list[str] = field(default_factory=list)
    subagent_uncovered: list[str] = field(default_factory=list)
    commands_uncovered: list[str] = field(default_factory=list)
    hook_uncovered: list[str] = field(default_factory=list)
    gate_uncovered: list[str] = field(default_factory=list)
    touchpoint_uncovered: list[str] = field(default_factory=list)
    touchpoint_dangling: list[str] = field(default_factory=list)


def check_touchpoint_coverage(trace: dict) -> list[str]:
    """Mapping totality: every recognised outward record maps to exactly one
    touchpoint (one per network segment for commands), keyed by (agent_ref, event_ref,
    segment_index). This proves the recogniser→touchpoint mapping is total and 1:1 — it
    does NOT self-certify the recogniser's outward-set is complete (gate + extractor share
    that predicate; the fixture pins recogniser coverage instead).
    """
    expected = extract_touchpoints(
        trace.get("events", []), trace.get("commands", []),
        trace.get("subagents", []), {},
    )
    want = Counter((t.agent_ref, t.event_ref, t.segment_index) for t in expected)
    got = Counter(
        (tp.get("agent_ref"), tp.get("event_ref"), tp.get("segment_index"))
        for tp in trace.get("touchpoints", [])
    )
    violations: list[str] = []
    for key in want.keys() | got.keys():
        w, g = want.get(key, 0), got.get(key, 0)
        if w != g:
            violations.append(f"touchpoint mapping {key}: expected {w}, emitted {g}")
    return sorted(violations)


def check_touchpoint_integrity(trace: dict) -> list[str]:
    """Referential integrity: every touchpoint's event_ref resolves within its
    OWN scope — the main events ids when agent_ref is None, else that subagent's own
    events ids. A global id set would mask a dangling ref (the line-<n> anchor can
    collide across the main transcript and a subagent file)."""
    main_ids = {e.get("id") for e in trace.get("events", [])}
    sub_ids = {
        s.get("agent_id"): {e.get("id") for e in (s.get("events") or [])}
        for s in trace.get("subagents", [])
    }
    violations: list[str] = []
    for tp in trace.get("touchpoints", []):
        ar = tp.get("agent_ref")
        ids = main_ids if ar is None else sub_ids.get(ar, set())
        if tp.get("event_ref") not in ids:
            violations.append(
                f"touchpoint {tp.get('id')} event_ref {tp.get('event_ref')} "
                f"dangling in scope {ar}"
            )
    return violations


def run_gate(trace: dict, transcript_path: str) -> GateResult:
    records, _ = parse_transcript(transcript_path)
    raw_lines, _ = parse_raw_lines(transcript_path)

    # ---- expected facts (main thread only)
    tool_ids: list[str] = []
    paths: list[str] = []
    user_texts: list[str] = []
    assistant_texts: list[str] = []
    for r in records:
        if r.is_sidechain:
            continue
        for b in r.blocks:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use":
                if b.get("id"):
                    tool_ids.append(b["id"])
                p = edit_path(b["name"], b.get("input")) if b.get("name") in EDIT_TOOLS else None
                if p:
                    paths.append(p)
            elif (b.get("type") == "text" and isinstance(b.get("text"), str) and b["text"].strip()):
                # Events store redacted text, so the expected fact is redacted the same way
                # (a copy: Record.blocks aliases raw, never mutate it).
                if r.type == "user" and not r.raw.get("isMeta"):
                    user_texts.append(redact_secrets(b["text"]))
                elif r.type == "assistant":
                    assistant_texts.append(redact_secrets(b["text"]))

    events = trace.get("events", [])
    covered_tool_ids = {
        re.sub(r"#\d+$", "", str((e.get("ref") or {}).get("block_key", "")))
        for e in events if e.get("kind") == "tool_call"
    }  # tool_result events carry the id too, deliberately not counted
    covered_user_texts = {
        (e.get("payload") or {}).get("text")
        for e in events if e.get("kind") == "user_text"
    }
    covered_assistant_texts = {
        (e.get("payload") or {}).get("text")
        for e in events if e.get("kind") == "assistant_text"
    }
    covered_paths = {c.get("path") for c in trace.get("file_changes", [])}

    expected: list[tuple[str, bool]] = []
    for tid in dict.fromkeys(tool_ids):
        expected.append((tid, tid in covered_tool_ids))
    for p in dict.fromkeys(paths):
        expected.append((p, p in covered_paths))
    for t in dict.fromkeys(user_texts):
        expected.append((t, t in covered_user_texts))
    for t in dict.fromkeys(assistant_texts):
        expected.append((t, t in covered_assistant_texts))
    uncovered = [f for f, ok in expected if not ok]
    coverage = (len(expected) - len(uncovered)) / len(expected) if expected else 1.0
    if not expected and any(not r.is_sidechain for r in records):
        # a non-empty transcript that yields no facts must not pass vacuously
        coverage = 0.0
        uncovered.append("no-facts-derived-from-nonempty-transcript")

    # ---- evidence locatability (real uuids, plus the `line-<n>` fallback anchor)
    valid = {r.uuid for r in records if r.uuid}
    valid |= {d["uuid"] for d in raw_lines if isinstance(d.get("uuid"), str)}
    valid |= {f"line-{r.line_no}" for r in records if not r.uuid}
    unlocatable: list[str] = []
    for e in trace.get("events", []):
        lu = str((e.get("ref") or {}).get("line_uuid"))
        if lu not in valid and lu not in unlocatable:
            unlocatable.append(lu)
    # subagent result_ref / prompt_ref are main-thread pointers (null on an unmatched entry);
    # every non-null one must resolve in main, same as an event anchor.
    for s in trace.get("subagents", []):
        for ref in (s.get("result_ref"), s.get("prompt_ref")):
            if not ref:
                continue
            lu = str(ref.get("line_uuid"))
            if lu not in valid and lu not in unlocatable:
                unlocatable.append(lu)

    # ---- diff equivalence (only edit_tool-sourced "complete" diffs are reconstructable)
    edited = set(paths)
    mismatches = [
        c.get("path") for c in trace.get("file_changes", [])
        if c.get("diff_completeness") == "complete" and c.get("path") not in edited
    ]

    # ---- usage coverage: expected anchors from raw records (mirrors usage.py's
    # first-line-per-message.id anchoring), independent of trace["usage"].
    expected_usage: dict[str, str] = {}
    for r in records:
        if r.type != "assistant" or r.is_sidechain:
            continue
        raw = r.raw if isinstance(r.raw, dict) else {}
        msg = raw.get("message")
        if not (isinstance(msg, dict) and isinstance(msg.get("usage"), dict)):
            continue
        anchor = r.uuid or f"line-{r.line_no}"
        expected_usage.setdefault(msg.get("id") or anchor, anchor)
    covered_usage = {
        (u.get("ref") or {}).get("line_uuid") for u in trace.get("usage", [])
    }
    usage_uncovered = [a for a in expected_usage.values() if a not in covered_usage]

    # ---- subagent coverage: every subagent on disk (meta ids ∪ jsonl ids) must be in the
    # ledger. Absent subagents dir → empty expected → no effect (no subagents is not a loss).
    expected_sub = expected_subagent_ids(transcript_path)
    covered_sub = {s.get("agent_id") for s in trace.get("subagents", [])}
    subagent_uncovered = sorted(expected_sub - covered_sub)

    # ---- commands coverage: every main-thread Bash tool_use id must be in trace["commands"]
    # (orphaned calls with no tool_result are still emitted, so they appear in covered).
    expected_cmd = {
        b["id"] for r in records if not r.is_sidechain
        for b in r.blocks if isinstance(b, dict)
        and b.get("type") == "tool_use" and b.get("name") == "Bash" and b.get("id")
    }
    covered_cmd = {
        (c.get("event_ref") or {}).get("block_key") for c in trace.get("commands", [])
    }
    commands_uncovered = sorted(expected_cmd - covered_cmd)

    # ---- hook coverage: every main-thread hook attachment must be in trace["hook_events"]
    # (keyed by uuid — all are present + unique, measured; no hooks → empty expected → no effect).
    expected_hooks = {
        d["uuid"] for d in raw_lines
        if d.get("type") == "attachment" and not d.get("isSidechain") and d.get("uuid")
        and isinstance(d.get("attachment"), dict)
        and ("hookEvent" in d["attachment"] or "hookName" in d["attachment"])
    }
    covered_hooks = {(e.get("ref") or {}).get("line_uuid") for e in trace.get("hook_events", [])}
    hook_uncovered = sorted(expected_hooks - covered_hooks)

    # ---- gate coverage: every main-thread permissionDecision record must be in trace["gate_decisions"]
    expected_gate = {
        r.uuid for r in records
        if not r.is_sidechain and r.uuid and isinstance(r.raw.get("permissionDecision"), dict)
    }
    covered_gate = {(g.get("ref") or {}).get("line_uuid") for g in trace.get("gate_decisions", [])}
    gate_uncovered = sorted(expected_gate - covered_gate)

    # ---- touchpoint coverage + referential integrity
    touchpoint_uncovered = check_touchpoint_coverage(trace)
    touchpoint_dangling = check_touchpoint_integrity(trace)

    passed = (coverage == 1.0 and not unlocatable and not mismatches
              and not usage_uncovered and not subagent_uncovered
              and not commands_uncovered and not hook_uncovered
              and not gate_uncovered and not touchpoint_uncovered
              and not touchpoint_dangling)
    return GateResult(passed, coverage, uncovered, unlocatable, mismatches,
                      usage_uncovered, subagent_uncovered, commands_uncovered,
                      hook_uncovered, gate_uncovered,
                      touchpoint_uncovered, touchpoint_dangling)
