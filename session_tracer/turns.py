"""Turn segmentation and tool call/result pairing (main thread only)."""
from __future__ import annotations

from dataclasses import dataclass, field

from session_tracer.parse import Record


@dataclass
class Turn:
    index: int
    prompt_id: str | None
    user_record: Record | None
    records: list[Record] = field(default_factory=list)


@dataclass
class ToolPair:
    call_id: str
    name: str
    input: dict
    result: dict | None
    call_record: Record
    result_record: Record | None


def _dict_blocks(r: Record):
    return (b for b in r.blocks if isinstance(b, dict))


def _is_real_prompt(r: Record) -> bool:
    # tool_result user lines also carry prompt_id; they are not new prompts.
    if r.type != "user" or not r.prompt_id:
        return False
    bs = list(_dict_blocks(r))
    return not (bs and all(b.get("type") == "tool_result" for b in bs))


def segment_turns(records: list[Record]) -> list[Turn]:
    """Split main-thread records at each user line carrying a prompt_id that is not purely tool_result.

    Main-thread records before the first prompt form a leading turn with
    prompt_id=None / user_record=None. Sidechain records are excluded.
    """
    turns: list[Turn] = []
    for r in records:
        if r.is_sidechain:
            continue
        if _is_real_prompt(r):
            turns.append(Turn(len(turns), r.prompt_id, r, [r]))
        else:
            if not turns:
                turns.append(Turn(0, None, None, []))
            turns[-1].records.append(r)
    return turns


def pair_tool_calls(records: list[Record]) -> list[ToolPair]:
    """Pair main-thread tool_use blocks with tool_result blocks by native id."""
    results: dict[str, tuple[dict, Record]] = {}
    for r in records:
        for b in _dict_blocks(r):
            if b.get("type") == "tool_result" and b.get("tool_use_id"):
                results.setdefault(b["tool_use_id"], (b, r))
    pairs: list[ToolPair] = []
    for r in records:
        if r.is_sidechain:
            continue
        for b in _dict_blocks(r):
            if b.get("type") == "tool_use" and b.get("id"):
                res, res_rec = results.get(b["id"], (None, None))
                pairs.append(
                    ToolPair(b["id"], b.get("name", ""), b.get("input") or {}, res, r, res_rec)
                )
    return pairs


def sidechain_records(records: list[Record]) -> list[Record]:
    return [r for r in records if r.is_sidechain]
