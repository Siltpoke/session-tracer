"""Outward touchpoints: tag + summarise every outward call.

A tag-and-summarise layer over the already-assembled events[] / commands[]
(main thread) and subagents[].events / .commands (nested). One Touchpoint per
outward action — one per network SEGMENT for chained shell commands. scope and
reached_network are CODE-DERIVED (llm-systems doctrine), never read from an
LLM-written field. Offline only: any live-only field (status) is null.
"""
from __future__ import annotations

import hashlib
import ipaddress
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urlsplit

from session_tracer import commands as _commands
from session_tracer.events import event_id
from session_tracer.files import redact_deep

# always-outward shell verbs (host may or may not be inline)
_NET_ALWAYS = {"curl", "wget", "ssh", "scp", "rsync", "nc", "ping", "nslookup", "dig", "gh"}
# git reaches the network only on these subcommands
_GIT_NET_SUB = {"fetch", "pull", "push", "clone", "ls-remote"}
# package managers reach the network only on these subcommands
_PKG_NET = {
    "pip": {"install"}, "pip3": {"install"},
    "npm": {"install", "add", "ci", "publish"},
    "pnpm": {"install", "add", "ci", "publish"},
    "yarn": {"install", "add", "ci", "publish"},
}


@dataclass
class Touchpoint:
    id: str
    turn_index: int | None
    agent_ref: str | None
    event_ref: str
    segment_index: int | None
    kind: str
    name: str
    scope: str
    reached_network: bool
    status: None
    target: str | None
    http: dict | None = None
    search: dict | None = None
    tool: dict | None = None
    command: dict | None = None


def extract_host(url: str) -> str | None:
    """Hostname via urllib; None if unparseable or no netloc."""
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def classify_scope(host: str | None) -> str:
    """Code-derived scope: loopback / private / external / unknown."""
    if host is None:
        return "unknown"
    h = host.lower()
    if h == "localhost":
        return "loopback"
    if h.endswith(".local"):
        return "private"
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        # a non-IP host that is not localhost / .local is a routable name
        return "external"
    if ip.is_loopback:
        return "loopback"
    if ip.is_private:
        return "private"
    return "external"


def touchpoints_from_events(
    events: list[dict],
    agent_ref: str | None,
    result_text_by_id: dict[str, str],
) -> list[Touchpoint]:
    """One Touchpoint per outward tool_call event (web_fetch / web_search / mcp_tool_call).

    `id` is left "" here; the caller renumbers. segment_index is None for
    these single-action kinds. reached_network is True on every emitted touchpoint.
    """
    out: list[Touchpoint] = []
    for ev in events:
        if ev.get("kind") != "tool_call":
            continue
        payload = ev.get("payload") or {}
        name = payload.get("name") or ""
        inp = payload.get("input") or {}
        ev_id = ev.get("id")
        turn_index = ev.get("turn_index")

        if name == "WebFetch":
            url = inp.get("url")
            host = extract_host(url) if url else None
            body = result_text_by_id.get(ev_id, "")
            tp = Touchpoint(
                id="", turn_index=turn_index, agent_ref=agent_ref, event_ref=ev_id,
                segment_index=None, kind="web_fetch",
                name=f"WebFetch {host or ''}".strip(),
                scope="external", reached_network=True, status=None, target=host,
                http={
                    "method": "GET", "url": url, "host": host,
                    "content_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                },
            )
            out.append(tp)
        elif name == "WebSearch":
            query = inp.get("query")
            out.append(Touchpoint(
                id="", turn_index=turn_index, agent_ref=agent_ref, event_ref=ev_id,
                segment_index=None, kind="web_search",
                name=f"WebSearch {(query or '')[:40]}".strip(),
                scope="external", reached_network=True, status=None, target=None,
                search={"query": query, "provider": None},
            ))
        elif name.startswith("mcp__"):
            parts = name.split("__")
            server = parts[1] if len(parts) > 1 else None
            tool = parts[2] if len(parts) > 2 else None
            # Allowlist, not denylist: of the chrome server, ONLY `navigate` carries a
            # destination, so only it emits. A new chrome tool the author never
            # enumerated can no longer spuriously report reached_network.
            if server == "claude-in-chrome" and tool != "navigate":
                continue
            url = inp.get("url")
            host = extract_host(url) if url else None
            out.append(Touchpoint(
                id="", turn_index=turn_index, agent_ref=agent_ref, event_ref=ev_id,
                segment_index=None, kind="mcp_tool_call",
                name=f"{tool or name} {host or ''}".strip(),
                scope=classify_scope(host), reached_network=True, status=None,
                target=host,
                tool={
                    "server": server, "tool": tool,
                    "url": url if url else None,
                    "args_redacted": redact_deep(inp),
                },
            ))
    return out


# global options that consume the NEXT token as their argument, per verb — so the
# token after them is not the subcommand (e.g. the path in `git -C <dir> push`).
_GIT_ARG_OPTS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}
_PKG_ARG_OPTS = {"--prefix", "--cwd", "-C", "--dir"}


def _subcommand(toks: list[str], head: str, arg_opts: frozenset | set = frozenset()) -> str | None:
    """The effective subcommand after the head verb, skipping flags and the
    arguments that option-consuming flags take. `git -C <dir> push` → 'push',
    not '<dir>'; `git push` → 'push'; `git rev-parse` → 'rev-parse'."""
    try:
        i = toks.index(head) + 1
    except ValueError:
        i = 1
    while i < len(toks):
        t = toks[i]
        if t in arg_opts:          # flag consumes the next token
            i += 2
            continue
        if t.startswith("-"):      # a flag that takes no separate arg (incl. --opt=val)
            i += 1
            continue
        return t
    return None


def _url_from_tokens(toks: list[str]) -> str | None:
    """Recover a URL from a segment's tokens.

    commands._segments tokenizes with punctuation_chars=True, which SPLITS a URL
    into pieces (`http` `:` `//127.0.0.1` `:` `8080/x`). We locate the scheme and
    rejoin everything from it with no separators. urlsplit().hostname stops at the
    first `/`, so any flag that glued onto the path afterward does not corrupt the
    recovered host.
    """
    for i, t in enumerate(toks):
        if "://" in t:
            return "".join(toks[i:])
        if t in ("http", "https", "ftp") and i + 1 < len(toks) and toks[i + 1].startswith(":"):
            return "".join(toks[i:])
    return None


def _net_verb_and_host(toks: list[str], head: str) -> tuple[str, str | None] | None:
    """Return (verb, host|None) if the segment is network-reaching, else None."""
    if head == "git":
        sub = _subcommand(toks, head, _GIT_ARG_OPTS)
        if sub not in _GIT_NET_SUB:
            return None
        host = None
        if sub == "clone":
            url = _url_from_tokens(toks)
            if url:
                host = extract_host(url)
            else:
                # scp-style ssh url: git@host:org/repo (may be split across tokens)
                joined = "".join(toks)
                if "git@" in joined:
                    after = joined.split("git@", 1)[1]
                    host = after.split(":", 1)[0].split("/", 1)[0] or None
        return ("git", host)
    if head in _PKG_NET:
        sub = _subcommand(toks, head, _PKG_ARG_OPTS)
        if sub not in _PKG_NET[head]:
            return None
        url = _url_from_tokens(toks)
        return (head, extract_host(url) if url else None)
    if head == "gh":
        host = None
        for i, t in enumerate(toks):
            if t in ("-R", "--repo") and i + 1 < len(toks):
                host = "github.com"
                break
            if t.startswith("--repo="):
                host = "github.com"
                break
        return ("gh", host)
    if head in _NET_ALWAYS:
        url = _url_from_tokens(toks)
        return (head, extract_host(url) if url else None)
    return None


def touchpoints_from_commands(
    commands: list[dict],
    agent_ref: str | None,
) -> list[Touchpoint]:
    """One Touchpoint per network SEGMENT of each command. segment_index
    counts only the EMITTED network segments of that command."""
    out: list[Touchpoint] = []
    for cmd in commands:
        command = cmd.get("command") or ""
        ref = cmd.get("event_ref") or {}
        ev_ref = event_id(ref.get("line_uuid"), ref.get("block_key"))
        turn_index = cmd.get("turn_index")
        seg_i = 0
        for toks in _commands._segments(command):
            head = _commands._head(toks)
            if head is None:
                continue
            res = _net_verb_and_host(toks, head)
            if res is None:
                continue
            verb, host = res
            out.append(Touchpoint(
                id="", turn_index=turn_index, agent_ref=agent_ref, event_ref=ev_ref,
                segment_index=seg_i, kind="network_command",
                name=f"{verb} {host or ''}".strip(),
                scope=classify_scope(host), reached_network=True, status=None,
                target=host, command={"verb": verb, "host": host},
            ))
            seg_i += 1
    return out


def extract_touchpoints(
    events: list[dict],
    commands: list[dict],
    subagents: list[dict],
    result_text_by_id: dict[str, str],
) -> list[Touchpoint]:
    """Walk the main thread (agent_ref=None) then each subagent (agent_ref=agent_id),
    running the event + command builders over each. Assign sequential ids tp_<n>."""
    out: list[Touchpoint] = []
    out += touchpoints_from_events(events, None, result_text_by_id)
    out += touchpoints_from_commands(commands, None)
    for sub in subagents:
        agent_ref = sub.get("agent_id")
        out += touchpoints_from_events(sub.get("events") or [], agent_ref, result_text_by_id)
        out += touchpoints_from_commands(sub.get("commands") or [], agent_ref)
    for n, tp in enumerate(out):
        tp.id = f"tp_{n}"
    return out


def summarize_touchpoints(tps: list[Touchpoint]) -> dict:
    """Rollup: counts by kind + by scope + deduped sorted list of external hosts."""
    return {
        "by_kind": dict(Counter(t.kind for t in tps)),
        "by_scope": dict(Counter(t.scope for t in tps)),
        "external_hosts": sorted({t.target for t in tps if t.scope == "external" and t.target}),
    }
