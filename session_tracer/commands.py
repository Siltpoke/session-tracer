"""Commands / tests / git extraction.

One CommandEntry per main-thread Bash tool call. Outcome is honest: there is no
reliable `ok` inferred from the absence of a failure signal. Test/git facts
are read ONLY from machine-stable summary lines, each tagged with provenance.
No live git probing — every fact traces to transcript bytes.

Per-command duration is NOT in the transcript: `durationMs`
is a whole-turn `system` record, not per-command. `duration_ms` stays in the schema
as int|null and is None in v0; turn-level wall-time already lives in usage_summary.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field

from session_tracer.events import event_id
from session_tracer.files import _SEPS, _strip_heredocs, redact_deep, redact_secrets
from session_tracer.turns import ToolPair, Turn

_EXIT_CODE = re.compile(r"Exit code:\s*(\d+)")

_GIT_TOKENS = {"git", "gh"}
_TEST_TOKENS = {"pytest", "jest", "npm", "cargo"}  # v0 top-level runners (NOT vitest/mocha — npm-delegated only)
# Exec wrappers that take the real command as their following token: `find … | xargs pytest`,
# `time pytest`. Skipped when locating a segment's effective head so the runner behind them is
# still seen. `cd` is here too (a `cd`-only segment has no command head).
_LEADING_SKIP = {"cd", "xargs", "time", "nice", "nohup"}


def _head(toks: list[str]) -> str | None:
    """A segment's effective head: the first token that is not an exec wrapper. None for a
    segment that is only wrappers (e.g. a bare `cd dir`)."""
    for t in toks:
        if t not in _LEADING_SKIP:
            return t
    return None


def _segments(command: str) -> list[list[str]]:
    """Split a (possibly compound) command into its sub-command token lists, quote- and
    heredoc-aware (reuses files.py's shell tokenization). A `;`/`&&`/`|` INSIDE a quoted
    arg or a heredoc body is NOT a separator, so `echo "a; pytest"` is ONE segment headed
    `echo` — never a fabricated test run. Unparseable (unbalanced quotes) → conservative:
    the bare first token only, so we never scan into unparsed content."""
    segs: list[list[str]] = []
    seg: list[str] = []
    for line in _strip_heredocs(command or "").split("\n"):
        if not line.strip():
            continue
        try:
            lex = shlex.shlex(line, posix=True, punctuation_chars=True)
            lex.whitespace_split = False
            toks = list(lex)
        except ValueError:
            toks = line.split()[:1]
        for t in toks:
            if t in _SEPS:
                if seg:
                    segs.append(seg)
                    seg = []
            else:
                seg.append(t)
    if seg:
        segs.append(seg)
    return segs


def classify(command: str) -> list[str]:
    """Kinds present in a (possibly compound) command, first-seen order.

    Scans every sub-command segment (quote/heredoc-aware) so `cd repo && pytest` and
    `git add && git commit` classify correctly, while a runner/git token inside a
    quoted arg does not. `cd` segments are skipped. `["generic"]` when nothing matches.
    """
    kinds: list[str] = []
    for toks in _segments(command):
        head = _head(toks)  # skips cd + exec wrappers (xargs/time/…), so `find | xargs pytest` is seen
        if head is None:
            continue
        if head in _GIT_TOKENS and "git" not in kinds:
            kinds.append("git")
        elif head in _TEST_TOKENS and "test_build" not in kinds:
            kinds.append("test_build")
    return kinds or ["generic"]


@dataclass
class CommandEntry:
    event_ref: dict
    turn_index: int | None
    command: str
    duration_ms: int | None = None
    outcome: str = "unknown"            # ok | error_flagged | interrupted | unknown
    outcome_source: str | None = None   # parsed | is_error_flag | interrupted_flag | test_fail_count
    kinds: list[str] = field(default_factory=lambda: ["generic"])
    test: dict | None = None
    git: dict | None = None
    id: str = ""                        # stable join key == the Bash tool_call event's id


def _turn_index_by_line(turns: list[Turn]) -> dict[int, int]:
    # Record is an unfrozen dataclass (unhashable); key the lookup by line_no (unique per record).
    return {rec.line_no: turn.index for turn in turns for rec in turn.records}


# A pytest final-summary line ends with an ` in <float>s` duration tail — this is what
# separates it from a mid-run "12 passed" in a retry/collection log.
_PYTEST_FINAL = re.compile(r"^.*?\bin \d+\.\d+s\b.*$", re.M)
_COUNT = {
    "passed": re.compile(r"(\d+) passed"),
    "failed": re.compile(r"(\d+) failed"),
    "skipped": re.compile(r"(\d+) skipped"),
}
_JEST_LINE = re.compile(r"^Tests:.*$", re.M)          # "Tests: 3 passed, 3 total"
_JEST_COUNT = {
    "passed": re.compile(r"(\d+) passed"),
    "failed": re.compile(r"(\d+) failed"),
    "skipped": re.compile(r"(\d+) skipped"),
}
_CARGO_LINE = re.compile(r"^test result:.*$", re.M)   # "test result: ok. 5 passed; 0 failed; 2 ignored; ..."
# cargo reports skips as "ignored", not "skipped" — map it so the skipped count is not silently 0.
_CARGO_COUNT = {
    "passed": re.compile(r"(\d+) passed"),
    "failed": re.compile(r"(\d+) failed"),
    "skipped": re.compile(r"(\d+) ignored"),
}


def _runner_of(command: str) -> str | None:
    for toks in _segments(command):
        head = _head(toks)  # same wrapper-skip as classify, so `xargs pytest` resolves to pytest
        if head in _TEST_TOKENS:
            return head
    return None


def _unavailable(runner: str) -> dict:
    return {"runner": runner, "ran": True, "passed": None, "failed": None,
            "skipped": None, "result_source": "unavailable", "confidence": "low",
            "raw_ref": None}


def _counts(line: str, table) -> dict:
    out = {}
    for key, rx in table.items():
        m = rx.search(line)
        out[key] = int(m.group(1)) if m else 0
    return out


def parse_test(output: str, command: str, *, interrupted: bool,
               no_output_expected: bool, line_uuid: str) -> dict | None:
    """TestFact from the FINAL machine-stable summary line only. PURE: never
    mutates outcome (the fail override lives in extract_commands). None when not test_build."""
    if "test_build" not in classify(command):
        return None
    runner = _runner_of(command) or "npm"
    if interrupted or no_output_expected:
        return _unavailable(runner)
    text = output or ""
    if runner == "cargo":
        # cargo prints ONE `test result:` line per test binary PLUS a trailing Doc-tests
        # line (often `0 passed`): picking the last line hides real counts / failures.
        # Sum across every result line; anchor raw_ref at the first.
        lines = _CARGO_LINE.findall(text)
        if not lines:
            return _unavailable(runner)
        counts = {k: 0 for k in _CARGO_COUNT}
        for ln in lines:
            for k, v in _counts(ln, _CARGO_COUNT).items():
                counts[k] += v
        line = lines[0]
    else:
        # pytest / jest(+npm delegating): a single FINAL summary line
        if runner == "pytest":
            finals, table = _PYTEST_FINAL.findall(text), _COUNT
        else:
            finals, table = _JEST_LINE.findall(text), _JEST_COUNT
        if not finals:
            return _unavailable(runner)
        line = finals[-1]
        counts = _counts(line, table)
    start = text.find(line)
    return {"runner": runner, "ran": True, **counts,
            "result_source": "parsed", "confidence": "high",
            "raw_ref": {"line_uuid": line_uuid, "span": [start, start + len(line)]}}


# Capture the hex sha as the LAST token before `]`, so `[main (root-commit) abc1234]` and
# `[detached HEAD abc1234]` are read too (the old `\[\S+ …` only matched a one-token branch name).
_COMMIT_SHA = re.compile(r"\[.+ ([0-9a-f]{7,40})\]")
_PUSH_TO = re.compile(r"^To (.+)$", re.M)
_URL = re.compile(r"https?://\S+")
_DEFERRED = {"head_before": "unavailable: deferred", "head_after": "unavailable: deferred",
             "dirty_at_command": "unavailable: deferred", "uncommitted_diff_hash": "unavailable: deferred"}


def _git_segments(command: str):
    for toks in _segments(command):
        if toks and toks[0] in _GIT_TOKENS:
            yield toks


def parse_git(output: str, command: str, *, branch: str | None, cwd: str | None,
              event_ref: dict) -> dict | None:
    """Visible git facts from transcript bytes only — NO live probe. Deferred
    state fields are present-as-`unavailable`. Snapshots carry at-record-time
    provenance. Any stored substring is redacted."""
    if "git" not in classify(command):
        return None
    segs = list(_git_segments(command))
    last = segs[-1] if segs else ["git"]
    tool = last[0]  # git | gh
    sub = last[1] if len(last) > 1 else ""
    subcommand = f"gh-{sub}" if tool == "gh" else (sub or "git")

    text = output or ""
    commit_sha = None
    m = _COMMIT_SHA.search(text)
    if m:
        commit_sha = redact_secrets(m.group(1))
    push_target = None
    mp = _PUSH_TO.search(text)
    if mp:
        push_target = redact_secrets(mp.group(1).strip())
    pr_url = None
    if tool == "gh":
        mu = _URL.search(text)
        if mu:
            pr_url = redact_secrets(mu.group(0))

    observed_state = None
    if "--porcelain" in command:
        observed_state = {"dirty": bool(text.strip()), "at_record": event_ref}
    elif "rev-parse" in command and "HEAD" in command:
        sha = text.strip().splitlines()[0].strip() if text.strip() else ""
        if sha:
            observed_state = {"head": redact_secrets(sha), "at_record": event_ref}

    return {
        "subcommand": subcommand,
        "branch": branch,
        "commit_sha": commit_sha,
        "committing": ("--dry-run" not in command) if subcommand == "commit" else None,
        "push_target": push_target,
        "pr_url": pr_url,
        "pr_confidence": "low" if pr_url else None,  # gh output varies
        "observed_state": observed_state,
        "deferred": dict(_DEFERRED),
        "cwd": cwd,
        "cwd_is_repo_root": None,  # not reliably knowable offline
    }


def _tool_use_result(pair: ToolPair) -> dict:
    rec = pair.result_record
    raw = rec.raw if (rec is not None and isinstance(rec.raw, dict)) else {}
    tur = raw.get("toolUseResult")
    return tur if isinstance(tur, dict) else {}


def resolve_outcome(pair: ToolPair) -> tuple[str, str | None]:
    """Honest command outcome. There is NO `ok` inferred from the absence of a
    failure signal; `ok` is reachable ONLY from a literal `Exit code: 0`.

    Order: interrupted flag -> tool-level is_error -> literal `Exit code: N` -> unknown.
    """
    tur = _tool_use_result(pair)
    if tur.get("interrupted"):
        return "interrupted", "interrupted_flag"
    if isinstance(pair.result, dict) and pair.result.get("is_error"):
        return "error_flagged", "is_error_flag"
    text = f"{tur.get('stdout', '') or ''}\n{tur.get('stderr', '') or ''}"
    matches = _EXIT_CODE.findall(text)
    if matches:  # a literal, present success/failure byte is a fact, not inference
        return ("ok" if matches[-1] == "0" else "error_flagged"), "parsed"
    return "unknown", None


def apply_test_fail_override(outcome: str, outcome_source: str | None, test: dict | None
                             ) -> tuple[str, str | None]:
    """A parsed, high-confidence failing test run flips an UNKNOWN command outcome to
    error_flagged — surfacing a failure that left no exit byte.

    It deliberately does NOT override a RESOLVED outcome: a literal
    `Exit code: 0` is a real command-level fact (e.g. `pytest || true` exits 0 on purpose), and
    command-outcome is a separate fact from test-pass/fail. A failing test is never lost — it
    lives in `test.failed` regardless of `outcome`. Conflating the two would both mislabel an
    intentional `|| true` and merge two orthogonal facts into one field."""
    if (test and test.get("result_source") == "parsed" and test.get("confidence") == "high"
            and (test.get("failed") or 0) > 0 and outcome == "unknown"):
        return "error_flagged", "test_fail_count"
    return outcome, outcome_source


def extract_commands(pairs: list[ToolPair], turns: list[Turn]) -> list[CommandEntry]:
    """One entry per main-thread Bash tool call. `pairs` is already main-thread only."""
    turn_of = _turn_index_by_line(turns)
    entries: list[CommandEntry] = []
    for p in pairs:
        if p.name != "Bash":
            continue
        call_rec = p.call_record
        anchor = call_rec.uuid or f"line-{call_rec.line_no}"
        raw_command = (p.input or {}).get("command", "") or ""
        kinds = classify(raw_command)
        outcome, outcome_source = resolve_outcome(p)
        tur = _tool_use_result(p)
        result_rec = p.result_record
        result_anchor = (result_rec.uuid or f"line-{result_rec.line_no}") if result_rec else anchor
        # Raw output to the parsers; each parser redacts the substrings IT stores.
        output = f"{tur.get('stdout', '') or ''}\n{tur.get('stderr', '') or ''}"
        this_event_ref = {"line_uuid": anchor, "block_key": p.call_id}

        test = None
        if "test_build" in kinds:
            test = parse_test(
                output, raw_command,
                interrupted=bool(tur.get("interrupted")),
                no_output_expected=bool(tur.get("noOutputExpected")),
                line_uuid=result_anchor,
            )
            # Fail override applies only to an UNKNOWN outcome, never to a
            # resolved one — command-outcome and test-pass/fail are kept as separate facts.
            outcome, outcome_source = apply_test_fail_override(outcome, outcome_source, test)

        git = None
        if "git" in kinds:
            git = parse_git(output, raw_command, branch=call_rec.git_branch,
                            cwd=call_rec.cwd, event_ref=this_event_ref)

        entries.append(CommandEntry(
            event_ref=this_event_ref,
            turn_index=turn_of.get(call_rec.line_no),
            command=redact_deep(raw_command),
            outcome=outcome,
            outcome_source=outcome_source,
            kinds=kinds,
            test=test,
            git=git,
            id=event_id(anchor, p.call_id),
        ))
    return entries
