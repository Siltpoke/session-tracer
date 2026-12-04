"""Subagent dependencies v0 — intra-session subagent dependency DAG, structural fact-core.

BOUNDARY: this module records STRUCTURAL FACTS only — who spawned whom
(spawn edges), whether a parent blocked on the child's result, and whether two subagents'
execution intervals overlapped. It never judges whether a dependency or a parallelization
is reasonable (that is the orchestration consumer's call), and never infers a
content-reference edge ("B used A's output").

Pure assembler over the dicts build_trace already holds (subagents asdict + events asdict +
the session wall_time) — no transcript re-parse. Never mutates its inputs.
"""
from __future__ import annotations

from collections import defaultdict

from session_tracer.usage import _parse_ts

# SubagentEntry flags worth carrying onto a dependency node (honesty markers). NOT
# parent_not_in_main — this module resolves nested parents itself, so that inherited flag
# would be misleading once a sibling parent is found.
_CARRY_FLAGS = {"agent_file_unavailable", "handback_unresolved"}


def _blocking(result_kind: str | None) -> bool | None:
    """Tri-state: sync=True (parent waited on the result), async_handback=False
    (fire-and-forget), none=None (indeterminate — `none` conflates several cases)."""
    return {"sync_tool_result": True, "async_handback": False}.get(result_kind, None)


def _interval(wall: dict | None) -> dict | None:
    if not wall or wall.get("first_ts") is None:
        return None
    return {"first_ts": wall.get("first_ts"), "last_ts": wall.get("last_ts"),
            "duration_s": wall.get("duration_s")}


def _dispatch_pos(events: list, block_key: str) -> tuple[int | None, dict | None]:
    for i, e in enumerate(events):
        if (e.get("ref") or {}).get("block_key") == block_key:
            return i, e
    return None, None


def _resolve_parent(sub: dict, main_events: list, subs: list) -> tuple[str | None, list]:
    """(parent_id, owner_events). parent_id None when unresolvable. Looks in main first,
    then each OTHER subagent's internal events (the nested-parent case)."""
    tu = sub.get("parent_tool_use_id")
    if tu is None:
        return None, []
    _, ev = _dispatch_pos(main_events, tu)
    if ev is not None:
        return "main", main_events
    for other in subs:
        if other["agent_id"] == sub["agent_id"]:
            continue
        _, oev = _dispatch_pos(other.get("events") or [], tu)
        if oev is not None:
            return other["agent_id"], other.get("events") or []
    return None, []


def _concurrency(nodes: list) -> dict:
    """Pairwise, subagents only (main excluded). Half-open overlap on parsed timestamps:
    touching intervals (a.last == b.first) are serial, not concurrent."""
    subs = [n for n in nodes if n["kind"] == "subagent"]
    concurrent, indeterminate = [], []
    for i in range(len(subs)):
        for j in range(i + 1, len(subs)):
            a, b = subs[i], subs[j]
            pair = sorted([a["id"], b["id"]])
            ia, ib = a["interval"], b["interval"]
            af = _parse_ts(ia["first_ts"]) if ia else None
            al = _parse_ts(ia["last_ts"]) if ia else None
            bf = _parse_ts(ib["first_ts"]) if ib else None
            bl = _parse_ts(ib["last_ts"]) if ib else None
            if None in (af, al, bf, bl):
                indeterminate.append(pair)
            elif af < bl and bf < al:
                concurrent.append(pair)
    return {"concurrent_pairs": concurrent, "indeterminate_pairs": indeterminate}


def extract_dependencies(subagents_dicts: list, events_dicts: list,
                         usage_summary_wall_time: dict | None) -> dict:
    subs = [dict(s) for s in subagents_dicts]  # shallow copy; inputs never mutated
    main_events = events_dicts

    # resolve parent + dispatch position per subagent
    resolved: dict[str, dict] = {}
    for s in subs:
        aid = s["agent_id"]
        parent, owner_events = _resolve_parent(s, main_events, subs)
        disp, pos = None, None
        if parent is not None:
            pos, ev = _dispatch_pos(owner_events, s.get("parent_tool_use_id"))
            if ev is not None:
                ref = ev.get("ref") or {}
                disp = {"event_ref": {"line_uuid": ref.get("line_uuid"),
                                      "block_key": ref.get("block_key")},
                        "turn_index": ev.get("turn_index")}
        resolved[aid] = {"parent": parent, "dispatch": disp, "pos": pos}

    # per-parent ordinal: rank siblings by dispatch position in the owner's event stream
    groups: dict[str, list] = defaultdict(list)
    for aid, r in resolved.items():
        if r["dispatch"] is not None:
            groups[r["parent"]].append(aid)
    for parent, aids in groups.items():
        aids.sort(key=lambda a: resolved[a]["pos"])
        for ordinal, a in enumerate(aids):
            resolved[a]["dispatch"]["ordinal"] = ordinal

    # nodes
    nodes = [{"id": "main", "kind": "main", "spawn_depth": 0,
              "interval": _interval(usage_summary_wall_time), "dispatch": None}]
    for s in subs:
        aid = s["agent_id"]
        r = resolved[aid]
        flags = ["parent_unmatched"] if r["parent"] is None else []
        flags += [f for f in (s.get("flags") or []) if f in _CARRY_FLAGS]
        nodes.append({
            "id": aid, "kind": "subagent", "spawn_depth": s.get("spawn_depth"),
            "agent_type": s.get("agent_type"), "description": s.get("description"),
            "dispatch": r["dispatch"], "result_kind": s.get("result_kind"),
            "interval": _interval(s.get("wall_time")), "flags": flags,
        })

    # edges (no edge for an unresolved parent)
    edges = []
    for s in subs:
        r = resolved[s["agent_id"]]
        if r["parent"] is None:
            continue
        edges.append({"parent": r["parent"], "child": s["agent_id"],
                      "relation": "spawned", "blocking": _blocking(s.get("result_kind"))})

    concurrency = _concurrency(nodes)

    depths = [n["spawn_depth"] for n in nodes
              if n["kind"] == "subagent" and n["spawn_depth"] is not None]
    summary = {
        "n_subagents": sum(1 for n in nodes if n["kind"] == "subagent"),
        "max_depth": max(depths) if depths else 0,
        "n_edges": len(edges),
        "n_concurrent_pairs": len(concurrency["concurrent_pairs"]),
        "intervals_unavailable": sum(1 for n in nodes
                                     if n["kind"] == "subagent" and n["interval"] is None),
    }
    return {"nodes": nodes, "edges": edges, "concurrency": concurrency, "summary": summary}
