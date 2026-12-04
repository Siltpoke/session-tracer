"""Intent & interaction facts.

Observable interaction FACTS only — never a judgement about whether the user "felt pulled
back" or whether a decision was "right" (that is a consumer's call). v0 covers: turn count ·
ask-vs-do · the decision/authorization ledger from AskUserQuestion · interrupts · user-feed
detection · a per-turn `preceding`-event category. Compaction (no structural marker in the
transcript) and correction/rollback (no deterministic signal) are deferred, not faked.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field

from session_tracer.events import event_id
from session_tracer.files import redact_secrets
from session_tracer.turns import ToolPair, Turn

_INTERRUPT_MARKER = "[Request interrupted"
_PASTE_MARKERS = ("[Pasted text", "<pasted_content", "[Image #")
# the AskUserQuestion result text is a machine-stable `"<question>"="<chosen>"` list
_ANSWER = re.compile(r'"([^"]+)"="([^"]*)"')


@dataclass
class DecisionEntry:
    turn_index: int
    event_ref: dict
    questions: list[dict] = field(default_factory=list)  # [{question, header, options:[label], chosen}]
    id: str = ""  # stable join key == the AskUserQuestion tool_call event's id


@dataclass
class UserFeed:
    turn_index: int
    kind: str                 # image | paste
    size: int | None = None
    sha256: str | None = None


@dataclass
class Interaction:
    turn_count: int
    ask_count: int                               # AskUserQuestion calls
    action_count: int                            # other main-thread tool calls (acting without asking)
    decisions: list[dict] = field(default_factory=list)
    interrupts: list[dict] = field(default_factory=list)   # [{turn_index, source}]
    user_feeds: list[dict] = field(default_factory=list)
    pullbacks: list[dict] = field(default_factory=list)    # [{turn_index, preceding}]
    user_feeds_validated: bool = False           # recon found 0 positives — detection unvalidated


def _dict_blocks(r):
    return [b for b in r.blocks if isinstance(b, dict)]


def _text(r) -> str:
    return "\n".join(b["text"] for b in _dict_blocks(r)
                     if b.get("type") == "text" and isinstance(b.get("text"), str))


def _result_text(pair: ToolPair) -> str:
    """The textual content of a tool_result block (string, or concatenated text sub-blocks)."""
    res = pair.result
    if not isinstance(res, dict):
        return ""
    c = res.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c
                         if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _decision(pair: ToolPair) -> dict:
    """Parse one AskUserQuestion into {questions:[{question, header, options, chosen}]}. The
    chosen label is read from the machine-stable result text `"<question>"="<chosen>"`."""
    answers = dict(_ANSWER.findall(_result_text(pair)))  # question -> chosen label
    out = []
    for q in (pair.input.get("questions") or []):
        if not isinstance(q, dict):
            continue
        qtext = q.get("question", "")
        options = [o.get("label", "") for o in (q.get("options") or []) if isinstance(o, dict)]
        out.append({
            "question": redact_secrets(qtext),
            "header": redact_secrets(q.get("header", "") or ""),
            "options": [redact_secrets(o) for o in options],
            "chosen": redact_secrets(answers.get(qtext, "")) or None,
        })
    return {"questions": out}


def _feeds_in(record, turn_index: int) -> list[UserFeed]:
    feeds: list[UserFeed] = []
    for b in _dict_blocks(record):
        if b.get("type") == "image":
            data = (((b.get("source") or {}).get("data")) or "") if isinstance(b.get("source"), dict) else ""
            feeds.append(UserFeed(turn_index, "image",
                                  size=len(data) or None,
                                  sha256=hashlib.sha256(data.encode()).hexdigest() if data else None))
        elif b.get("type") == "text" and isinstance(b.get("text"), str):
            if any(m in b["text"] for m in _PASTE_MARKERS):
                feeds.append(UserFeed(turn_index, "paste"))
    return feeds


def _preceding(prev_turn: Turn) -> str:
    """Classify the tail of the previous turn into the category that preceded this user prompt.
    Reverse scan returns the chronologically-LAST signal: error > interrupted > asked > stop."""
    for r in reversed(prev_turn.records):
        raw = r.raw if isinstance(r.raw, dict) else {}
        tur = raw.get("toolUseResult")
        if isinstance(tur, dict) and tur.get("interrupted"):
            return "interrupted"
        for b in reversed(_dict_blocks(r)):
            if b.get("type") == "tool_result" and b.get("is_error"):
                return "error"
            if b.get("type") == "tool_use" and b.get("name") == "AskUserQuestion":
                return "asked"
    return "stop"


def extract_interaction(turns: list[Turn], pairs: list[ToolPair]) -> Interaction:
    # map each main-thread record to its turn index
    rec_turn = {id(r): t.index for t in turns for r in t.records}

    ask_count = sum(1 for p in pairs if p.name == "AskUserQuestion")
    action_count = sum(1 for p in pairs if p.name != "AskUserQuestion")

    decisions = []
    for p in pairs:
        if p.name == "AskUserQuestion":
            ev = {"line_uuid": p.call_record.uuid or f"line-{p.call_record.line_no}",
                  "block_key": p.call_id}
            d = DecisionEntry(rec_turn.get(id(p.call_record), -1), ev)
            d.questions = _decision(p)["questions"]
            d.id = event_id(ev["line_uuid"], ev["block_key"])
            decisions.append(asdict(d))

    interrupts: list[dict] = []
    user_feeds: list[dict] = []
    pullbacks: list[dict] = []

    real_turns = [t for t in turns if t.user_record is not None]
    prev_by_index = {}
    for i, t in enumerate(turns):
        prev_by_index[id(t)] = turns[i - 1] if i > 0 else None

    seen_first = False
    for t in turns:
        if t.user_record is None:
            continue
        ut = t.user_record
        ut_text = _text(ut)
        # interrupts (from the user prompt text)
        if _INTERRUPT_MARKER in ut_text:
            interrupts.append({"turn_index": t.index, "source": "user_message"})
        # user feeds in the real prompt
        for f in _feeds_in(ut, t.index):
            user_feeds.append(asdict(f))
        # pullback category
        if not seen_first:
            pullbacks.append({"turn_index": t.index, "preceding": None})  # first prompt: nothing before
            seen_first = True
        else:
            prev = prev_by_index.get(id(t))
            preceding = "interrupted" if _INTERRUPT_MARKER in ut_text else (
                _preceding(prev) if prev is not None else "stop")
            pullbacks.append({"turn_index": t.index, "preceding": preceding})

    # interrupts also from tool flags anywhere on the main thread
    for p in pairs:
        rr = p.result_record
        raw = rr.raw if (rr is not None and isinstance(rr.raw, dict)) else {}
        tur = raw.get("toolUseResult")
        if isinstance(tur, dict) and tur.get("interrupted"):
            interrupts.append({"turn_index": rec_turn.get(id(p.call_record), -1), "source": "tool_flag"})

    return Interaction(
        turn_count=len(real_turns),
        ask_count=ask_count,
        action_count=action_count,
        decisions=decisions,
        interrupts=interrupts,
        user_feeds=user_feeds,
        pullbacks=pullbacks,
        user_feeds_validated=False,
    )
