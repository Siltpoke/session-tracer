"""Raw intent, final reply, and observable actions.

BOUNDARY: this module stores VERBATIM text and action FACTS only. It never
computes what was accomplished or whether the request was satisfied; that
judgment belongs to a consumer, which composes it from these three raw pieces.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from session_tracer.files import redact_secrets
from session_tracer.parse import Record
from session_tracer.turns import ToolPair, Turn

# Slash-command machinery is a MECHANICAL wrapper, not human prose: an invocation envelope (<command-*> tags) and an
# expansion body (isMeta). Skipping it is structural, never a judgment of meaning.
_CMD_TAG = re.compile(r"<command-(message|name|args)>.*?</command-\1>", re.S)
_CMD_NAME = re.compile(r"<command-name>(.*?)</command-name>", re.S)


def _strip_cmd(text: str) -> str:
    return _CMD_TAG.sub("", text).strip()


def _is_command(text: str) -> bool:
    # A command INVOCATION envelope opens with the tag; a human quoting the tag
    # mid-prose is not a command. Anchor at the start, not a bare substring.
    s = text.lstrip()
    return s.startswith("<command-name>") or s.startswith("<command-message>")


def _command_name(text: str) -> str | None:
    m = _CMD_NAME.search(text)
    return m.group(1).strip() if m else None


@dataclass
class SessionIntent:
    first_user_intent: str
    final_assistant_reply: str
    actions: list[dict] = field(default_factory=list)
    # every genuine human message, in order; a command invocation is flagged, a pasted
    # block is flagged (has_pasted_content), an isMeta expansion body and a compaction
    # summary (isCompactSummary) are excluded (not human-authored). Consumer judges.
    user_asks: list[dict] = field(default_factory=list)


def _text(r: Record) -> str:
    return "\n".join(
        b["text"]
        for b in r.blocks
        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
    )


def _has_text(r: Record) -> bool:
    return any(
        isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        for b in r.blocks
    )


def _human_asks(turns: list[Turn]) -> list[tuple[int, Record]]:
    """Genuine human messages (user record, not sidechain, not isMeta, not a compaction
    summary, has text), in order. isMeta drops command-expansion bodies + caveats;
    isCompactSummary drops the harness-injected "This session is being continued…" recap
    (machine-authored, not a human ask). Both also mean a leading such record is skipped in
    ANY session, not only slash-command ones."""
    return [
        (t.index, r)
        for t in turns
        for r in t.records
        if r.type == "user"
        and not r.is_sidechain
        and not r.raw.get("isMeta")
        and not r.raw.get("isCompactSummary")
        and _has_text(r)
    ]


_REPLYING_CAP = 400


def _replying_to(turns: list[Turn], turn_index: int) -> dict | None:
    """The proposal the user may be answering: the TAIL of the nearest preceding turn's
    main-thread assistant text. MECHANICAL — the tracer does NOT judge whether the ask is a
    reply; it attaches the preceding assistant prose and the consumer decides. The question +
    options sit at the end of that turn (measured), so the tail is kept. None when no preceding
    assistant text exists (e.g. the session's first ask)."""
    for t in reversed(turns):
        if t.index >= turn_index:
            continue
        joined = "\n".join(
            _text(r) for r in t.records
            if r.type == "assistant" and not r.is_sidechain and _has_text(r)
        ).strip()
        if joined:
            return {"turn_index": t.index, "excerpt": redact_secrets(joined[-_REPLYING_CAP:])}
    return None


def _ask_entry(idx: int, r: Record, turns: list[Turn]) -> dict:
    t = _text(r)
    return {
        "turn_index": idx,
        "text": redact_secrets(t),
        "is_command": _is_command(t),
        "command_name": _command_name(t),
        # The message carries a pasted block (harness wraps pastes in <pasted_content>). Kept
        # VERBATIM — this is only a MECHANICAL flag on the tag's presence so the consumer may
        # collapse a large dump; the tracer never judges it noise.
        "has_pasted_content": "<pasted_content" in t,
        "replying_to": _replying_to(turns, idx),
    }


def _first_intent(human_asks: list[tuple[int, Record]]) -> str:
    # First ask with non-empty prose after the command envelope is stripped; a pure
    # invocation is skipped. Fallback: the first ask verbatim (never empty, never worse).
    real = next((r for _, r in human_asks if _strip_cmd(_text(r))), None)
    if real is not None:
        return _text(real)
    return _text(human_asks[0][1]) if human_asks else ""


def extract_intent(turns: list[Turn], pairs: list[ToolPair]) -> SessionIntent:
    human_asks = _human_asks(turns)
    user_asks = [_ask_entry(idx, r, turns) for idx, r in human_asks]
    first = _first_intent(human_asks)

    # Last main-thread assistant record that carries text (a trailing
    # tool_use-only line has no reply text to quote).
    final = ""
    for t in reversed(turns):
        found = False
        for r in reversed(t.records):
            if r.type == "assistant" and not r.is_sidechain and _has_text(r):
                final = _text(r)
                found = True
                break
        if found:
            break

    turn_of: dict[int, int] = {id(r): t.index for t in turns for r in t.records}
    actions = [
        {"turn": turn_of.get(id(p.call_record), -1), "kind": "tool_call", "name": p.name, "call_id": p.call_id}
        for p in pairs
    ]
    return SessionIntent(redact_secrets(first), redact_secrets(final), actions, user_asks)
