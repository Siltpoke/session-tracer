"""Deterministic reader for Claude Code session transcripts (JSONL)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone

CONVERSATION_TYPES = frozenset({"user", "assistant", "system"})


def event_id(line_uuid, block_key) -> str:
    """The shared stable-id scheme: hash(line_uuid + block/sub-event key), 16 hex.

    The low-level home for the join key every extractor derives its id from (events,
    commands, gate/hook, usage, decisions, turns, file changes). Lives here, not in
    events.py, so files.py can use it without an events<->files import cycle.
    """
    return hashlib.sha256(f"{line_uuid}:{block_key}".encode("utf-8")).hexdigest()[:16]


def parse_ts(ts):
    """ISO-8601 transcript timestamp -> aware datetime, or None if absent/unparseable.

    Naive values are assumed UTC so comparisons never mix naive and aware.
    (usage.py keeps its own private copy; this is the shared low-level home.)
    """
    if not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


@dataclass
class ParseWarning:
    line_no: int
    reason: str


@dataclass
class Record:
    line_no: int
    type: str
    uuid: str | None = None
    parent_uuid: str | None = None
    role: str | None = None
    timestamp: str | None = None
    is_sidechain: bool = False
    cwd: str | None = None
    git_branch: str | None = None
    version: str | None = None
    entrypoint: str | None = None
    prompt_id: str | None = None
    turn_position: int | None = None
    blocks: list[dict] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


def parse_raw_lines(path: str) -> tuple[list[dict], list[ParseWarning]]:
    """Every JSON-object line as a dict (noise and file-history included); bad lines become warnings."""
    return _read(path, with_line_no=False)  # type: ignore[return-value]


def _read(path: str, with_line_no: bool):
    out: list = []
    warnings: list[ParseWarning] = []
    with open(path, "rb") as fh:
        data = fh.read()
    for n, raw in enumerate(data.split(b"\n"), start=1):
        if not raw.strip():
            continue
        try:
            line = raw.decode("utf-8")  # strict per line: damage is flagged, never crashes
        except UnicodeDecodeError:
            warnings.append(ParseWarning(n, "invalid_utf8"))
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            warnings.append(ParseWarning(n, "json_decode_error"))
            continue
        if not isinstance(obj, dict):
            warnings.append(ParseWarning(n, "not_an_object"))
            continue
        out.append((n, obj) if with_line_no else obj)
    return out, warnings


def _turn_index(tp) -> int | None:
    # Real transcripts carry {"promptIndex": int, "turnIndex": int}.
    if isinstance(tp, int) and not isinstance(tp, bool):
        return tp
    if isinstance(tp, dict) and isinstance(tp.get("turnIndex"), int):
        return tp["turnIndex"]
    return None


def parse_transcript(path: str) -> tuple[list[Record], list[ParseWarning]]:
    numbered, warnings = _read(path, with_line_no=True)
    records: list[Record] = []
    for n, d in numbered:
        if d.get("type") not in CONVERSATION_TYPES:
            continue
        msg = d.get("message")
        msg = msg if isinstance(msg, dict) else {}
        content = msg.get("content")
        if content is None and "message" not in d:
            content = d.get("content")  # system lines: top-level string content
        if isinstance(content, str):
            blocks = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            blocks = content
        else:
            blocks = []
        records.append(
            Record(
                line_no=n,
                type=d["type"],
                uuid=d.get("uuid"),
                parent_uuid=d.get("parentUuid"),
                role=msg.get("role"),
                timestamp=d.get("timestamp"),
                is_sidechain=bool(d.get("isSidechain", False)),
                cwd=d.get("cwd"),
                git_branch=d.get("gitBranch"),
                version=d.get("version"),
                entrypoint=d.get("entrypoint"),
                prompt_id=d.get("promptId"),
                turn_position=_turn_index(d.get("turnPosition")),
                blocks=blocks,
                raw=d,
            )
        )
    return records, warnings
