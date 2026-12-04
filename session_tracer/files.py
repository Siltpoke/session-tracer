"""Changed files + diff, each carrying an honest completeness status.

Core rule: a diff is only ``complete`` when the transcript holds the full
before/after text for every mutation of that path. Anything uncertain is
downgraded (``partial`` / ``unavailable``); a shell-written path is always
listed, never omitted, and never given a fabricated diff.
"""
from __future__ import annotations

import difflib
import os
import re
import shlex
from dataclasses import dataclass

from session_tracer.parse import event_id
from session_tracer.turns import ToolPair

_RANK = {"unavailable": 0, "partial": 1, "complete": 2}

# The ONE place that knows which tools edit files and where their path lives
# (gate.py imports these; a new tool is added here only).
EDIT_TOOLS = frozenset({"Edit", "Write", "NotebookEdit", "MultiEdit"})


def edit_path(name: str, inp) -> str | None:
    """The file path an edit tool call targets (str), else None."""
    if not isinstance(inp, dict):
        return None
    p = inp.get("notebook_path" if name == "NotebookEdit" else "file_path")
    return p if isinstance(p, str) and p else None


@dataclass
class FileChange:
    path: str
    op: str  # "create" | "modify" | "delete"
    diff: str | None
    diff_completeness: str  # "complete" | "partial" | "unavailable"
    source: str  # "edit_tool" | "file_history" | "shell_inferred"
    id: str = ""  # stable join key — a path-scoped id (file_changes are one-per-path aggregates)


# ---------------------------------------------------------------- redaction

_PEM = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S)
_TOKENS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
]
_KV = re.compile(
    r"(?i)([\"']?\b(?:password|passwd|pwd|secret|token|api[_-]?key)\w*[\"']?[ \t]*[=:][ \t]*)"
    r"(?!\[REDACTED)(\"[^\"\n]*\"|'[^'\n]*'|[^\s\"',}]+)")


def redact_secrets(text: str) -> str:
    """Mask secret values; paths, usernames and URLs are identity, not secrets, and are kept."""
    text = _PEM.sub("[REDACTED PRIVATE KEY]", text)
    for rx in _TOKENS:
        text = rx.sub("[REDACTED]", text)
    return _KV.sub(lambda m: m.group(1) + "[REDACTED]", text)


def redact_deep(obj):
    """Return a redacted COPY: every string leaf of str | list | dict is passed through
    redact_secrets; non-strings are kept. Never mutates ``obj`` (Record.blocks aliases raw)."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, list):
        return [redact_deep(x) for x in obj]
    if isinstance(obj, dict):
        return {k: redact_deep(v) for k, v in obj.items()}
    return obj


_SECRET_PRECEDENCE = {"private_key": 0, "api_key_literal": 1, "kv_secret": 2}


def scan_secret_classes(text: str) -> dict[str, int]:
    """Count secret occurrences by CLASS in ``text``, reusing the redaction patterns.
    Overlapping spans are resolved by precedence
    private_key > api_key_literal > kv_secret: a span claimed by a higher class is not
    re-counted by a lower one. Returns only non-zero classes. Never returns a value —
    only class names and counts (the value stays for ``redact_secrets`` to mask)."""
    spans: list[tuple[int, int, str]] = []
    for m in _PEM.finditer(text or ""):
        spans.append((m.start(), m.end(), "private_key"))
    for rx in _TOKENS:
        for m in rx.finditer(text or ""):
            spans.append((m.start(), m.end(), "api_key_literal"))
    for m in _KV.finditer(text or ""):
        spans.append((m.start(), m.end(), "kv_secret"))

    counts: dict[str, int] = {}
    taken: list[tuple[int, int]] = []
    # Process highest precedence first so a stronger class claims an overlapping span.
    for start, end, cls in sorted(spans, key=lambda s: (_SECRET_PRECEDENCE[s[2]], s[0])):
        if any(not (end <= ts or start >= te) for ts, te in taken):
            continue
        taken.append((start, end))
        counts[cls] = counts.get(cls, 0) + 1
    return counts


# ------------------------------------------------------------ shell parsing

_HEREDOC = re.compile(r"(?<!<)<<(?!<)-?\s*([\"']?)([A-Za-z_]\w*)\1")
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'")
_SEPS = {"&&", "||", "|", ";", "&", "|&", ";;", "(", ")"}
_REDIR = {">", ">>", ">|", "&>", "&>>"}


def _strip_heredocs(cmd: str) -> str:
    """Drop heredoc bodies. A tag that never closes keeps the lines (never swallow to EOF)."""
    lines = cmd.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        # Match on the RAW line (the delimiter's own quotes matter); ignore `<<` that sits
        # inside a quoted argument span.
        spans = [m.span() for m in _QUOTED.finditer(line)]
        m = next((m for m in _HEREDOC.finditer(line)
                  if not any(a < m.start() < b for a, b in spans)), None)
        if m:
            tag = m.group(2)
            close = next((j for j in range(i, len(lines)) if lines[j].strip() == tag), None)
            if close is not None:
                i = close + 1
    return "\n".join(out)


def _logical_lines(text: str) -> list[str]:
    """Physical lines re-joined so a quoted argument that spans newlines (a
    multi-line ``git commit -m "…"``, ``echo``, or inline script) stays ONE
    logical line instead of being parsed as separate command lines. shlex is the
    quote oracle: a line that still holds an open quote/escape is merged with the
    next; unquoted newlines remain statement boundaries. Without this, a commit
    message body like ``parse -> integrity`` was split per line and its ``->``
    read as a redirect, inventing file_changes."""
    out: list[str] = []
    buf: str | None = None
    for ln in text.split("\n"):
        buf = ln if buf is None else buf + "\n" + ln
        try:
            shlex.split(buf, posix=True)
        except ValueError:
            continue  # quote/escape still open -> keep accumulating
        out.append(buf)
        buf = None
    if buf is not None:
        out.append(buf)  # never closed -> emit remainder (regex fallback handles it)
    return out


# Embedded-interpreter writes: a file written by python/node invoked FROM a shell
# command. The redirect/segment parser below is blind to these, so without them
# the tracer under-reports real writes.
_EMBED_RES = (
    re.compile(r"""open\(\s*['"]([^'"]+)['"]\s*,\s*['"][wa]"""),   # open('P','w'|'a') [.write]
    re.compile(r"""['"]([^'"]+)['"]\s*\)\s*\.write_(?:text|bytes)"""),  # Path('P').write_text(
    re.compile(r"""writeFile\w*\(\s*['"]([^'"]+)['"]"""),          # fs.writeFile[Sync]('P'
)


def _embedded_write_targets(cmd: str) -> list[str]:
    """Paths an embedded python/node interpreter writes, scanned over the whole
    command (the code lives inside a ``-c``/``-e`` string or a heredoc body)."""
    out: list[str] = []
    for rx in _EMBED_RES:
        out += [m.group(1) for m in rx.finditer(cmd)]
    return out


def _suspect_path(p: str) -> bool:
    """A shell-inferred target carrying an unexpanded ``$`` or a ``"`` is an
    unresolved ``$VAR`` redirect or a leaked heredoc body,
    never a real on-disk path — drop it. The filter is deliberately NARROW:
    whitespace- or apostrophe-bearing names (``my notes.md``, ``don't.txt``) are
    real and kept. The commit-message garbage (``turns/pairing``, bare words)
    is removed structurally by _logical_lines, not here — verified against a real
    session where only ``$``- and ``"``-bearing targets reach this
    filter — so it need not guess at word-shaped leaks and risk real names."""
    return ("$" in p) or ('"' in p)


def _line_targets(line: str) -> list[tuple[str, str]]:
    """Redirect / tee / cp / mv / rm / sed-i targets in ONE logical shell line."""
    try:
        lex = shlex.shlex(line, posix=True, punctuation_chars=True)
        lex.whitespace_split = False
        toks = list(lex)
    except ValueError:
        # Unparseable (e.g. an unclosed quote): stay conservative with a regex so
        # a real write is never silently dropped.
        return [(m.group(1), "modify") for m in re.finditer(r">>?\s*([^\s;&|<>]+)", line)]
    found: list[tuple[str, str]] = []
    seg: list[str] = []
    for t in toks + [";"]:
        if t in _SEPS:
            found.extend(_segment_targets(seg))
            seg = []
        else:
            seg.append(t)
    return found


def _shell_targets(cmd: str) -> list[tuple[str, str]]:
    """(path, op) pairs a shell command would mutate, in order of appearance:
    redirect / tee / cp / mv / rm / sed-i targets plus embedded-interpreter
    writes. ``$VAR`` / ``"``-bearing garbage paths are dropped."""
    found: list[tuple[str, str]] = []
    for line in _logical_lines(_strip_heredocs(cmd)):
        if line.strip():
            found += _line_targets(line)
    found += [(p, "modify") for p in _embedded_write_targets(cmd)]
    return [(p, o) for p, o in found
            if not p.startswith("/dev/") and not _suspect_path(p)]


def _segment_targets(seg: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    words: list[str] = []
    i = 0
    while i < len(seg):
        t = seg[i]
        if t in _REDIR and i + 1 < len(seg):
            out.append((seg[i + 1], "modify"))
            i += 2
            continue
        if re.fullmatch(r"[<>]+&?|\d+", t) or t.startswith(("<", ">&")):
            i += 1
            continue
        words.append(t)
        i += 1
    while words and re.match(r"\w+=", words[0]):
        words.pop(0)
    if words and words[0] in {"sudo", "command", "env"}:
        words.pop(0)
    if not words:
        return out
    cmd, args = os.path.basename(words[0]), [w for w in words[1:] if not w.startswith("-")]
    flags = [w for w in words[1:] if w.startswith("-")]
    if cmd in ("tee", "touch"):
        out += [(a, "modify") for a in args]  # touch: create-or-mtime; argv cannot tell which
    elif cmd == "dd":
        # dd writes to of=PATH (not a positional arg); a bare dd without of= writes stdout.
        out += [(w[3:], "modify") for w in words[1:] if w.startswith("of=") and w[3:]]
    elif cmd == "sed" and any(f.startswith("-i") or f == "--in-place" for f in flags) and len(args) >= 2:
        out.append((args[-1], "modify"))
    elif cmd == "cp" and len(args) >= 2:
        out.append((args[-1], "modify"))  # argv cannot tell create from overwrite
    elif cmd == "mv" and len(args) >= 2:
        out += [(a, "delete") for a in args[:-1]] + [(args[-1], "modify")]
    elif cmd == "rm":
        # A recursive rm (-r/-R/--recursive) targets DIRECTORIES: the tracer cannot
        # enumerate the files inside them from argv, and a bare directory is not a
        # file-change (git's per-file ground truth never holds one), so emit nothing.
        # A plain rm names real file deletions. (-f alone is force, not recursive.)
        recursive = ("--recursive" in flags
                     or any("r" in f[1:].lower() for f in flags
                            if f.startswith("-") and not f.startswith("--")))
        if not recursive:
            out += [(a, "delete") for a in args]
    return out


# ------------------------------------------------------------------ helpers

def _norm(path: str, cwd: str | None) -> str:
    if not os.path.isabs(path) and cwd:
        path = os.path.join(cwd, path)
    return os.path.normpath(path)


def _udiff(old: str, new: str, path: str) -> str:
    return "".join(difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile=f"b/{path}"))


def _tur(pair: ToolPair) -> dict:
    rec = pair.result_record
    t = rec.raw.get("toolUseResult") if rec is not None else None
    return t if isinstance(t, dict) else {}


def _edit_change(pair: ToolPair) -> tuple[str, FileChange] | None:
    inp = pair.input if isinstance(pair.input, dict) else {}
    cwd = pair.call_record.cwd
    tur = _tur(pair)
    if pair.result is not None and pair.result.get("is_error"):
        return None  # the tool refused; nothing changed on disk
    if pair.name == "Edit":
        path = edit_path(pair.name, inp)
        if not isinstance(path, str):
            return None
        old, new = inp.get("old_string"), inp.get("new_string")
        if isinstance(old, str) and isinstance(new, str):
            d = _udiff(old, new, path)
            # replace_all touches N sites; one hunk cannot show them all.
            multi = inp.get("replace_all") is True or tur.get("replaceAll") is True
            full = pair.result is not None and tur.get("userModified") is not True and not multi
            comp = "complete" if full else "partial"
        else:
            d, comp = None, "unavailable"
        return _norm(path, cwd), FileChange(path, "modify", d, comp, "edit_tool")
    if pair.name == "MultiEdit":
        path = edit_path(pair.name, inp)
        if not isinstance(path, str):
            return None
        edits = inp.get("edits")
        usable = [e for e in edits if isinstance(e, dict)
                  and isinstance(e.get("old_string"), str)
                  and isinstance(e.get("new_string"), str)] if isinstance(edits, list) else []
        if not usable:
            return _norm(path, cwd), FileChange(path, "modify", None, "unavailable", "edit_tool")
        d = "".join(_udiff(e["old_string"], e["new_string"], path) for e in usable)
        # N sequential edits: concatenated fragments are not the true file before/after,
        # so only a lone, plain, unmodified edit (== a single Edit) may claim "complete".
        replace_all = tur.get("replaceAll") is True or any(
            isinstance(e, dict) and e.get("replace_all") is True for e in edits)
        single = len(edits) == 1 and len(usable) == 1
        full = single and pair.result is not None and not replace_all and tur.get("userModified") is not True
        return _norm(path, cwd), FileChange(path, "modify", d, "complete" if full else "partial", "edit_tool")
    if pair.name == "Write":
        path = edit_path(pair.name, inp)
        content = inp.get("content")
        if not isinstance(path, str):
            return None
        if not isinstance(content, str):
            return _norm(path, cwd), FileChange(path, "modify", None, "unavailable", "edit_tool")
        kind = tur.get("type")
        orig = tur.get("originalFile")
        if kind == "create":
            op, old, comp = "create", "", "complete"
        elif kind == "update" and isinstance(orig, str):
            op, old, comp = "modify", orig, "complete"
        else:
            # No result (or no original text): the new content is known, the baseline is not.
            op, old, comp = "modify", "", "partial"
        if tur.get("userModified") is True:
            comp = "partial"
        return _norm(path, cwd), FileChange(path, op, _udiff(old, content, path), comp, "edit_tool")
    if pair.name == "NotebookEdit":
        path = edit_path(pair.name, inp)
        if not isinstance(path, str):
            return None
        mode = inp.get("edit_mode", "replace")
        if mode == "delete":
            return _norm(path, cwd), FileChange(path, "modify", None, "unavailable", "edit_tool")
        src = inp.get("new_source")
        d = _udiff("", src, path) if isinstance(src, str) else None
        return _norm(path, cwd), FileChange(path, "modify", d, "partial" if d else "unavailable", "edit_tool")
    return None


def _history(raw_lines: list[dict]) -> dict[str, str]:
    """abs path -> op ('create' when the first backup shows the file did not exist, else 'modify')."""
    cwd = next((r.get("cwd") for r in raw_lines if isinstance(r.get("cwd"), str)), None)
    out: dict[str, str] = {}

    def add(key: str, backup: dict):
        if not isinstance(key, str) or not isinstance(backup, dict):
            return
        parent = backup.get("realParentDir")
        p = os.path.join(parent, os.path.basename(key)) if isinstance(parent, str) else _norm(key, cwd)
        created = backup.get("backupFileName") is None and backup.get("version") == 1
        out.setdefault(os.path.normpath(p), "create" if created else "modify")

    for r in raw_lines:
        t = r.get("type")
        if t == "file-history-snapshot" and isinstance(r.get("snapshot"), dict):
            for k, v in (r["snapshot"].get("trackedFileBackups") or {}).items():
                add(k, v)
        elif t == "file-history-delta":
            add(r.get("trackingPath"), r.get("backup"))
    return out


# A permission denial is Claude Code's OWN pre-execution refusal (the auto-mode
# classifier, or an interactive reject) — the command never ran, so a shell-inferred
# write/delete parsed from its text is a phantom. This is NOT the generic is_error
# flag: a command that RAN and then errored (a nonzero exit, a worktree-isolation
# warning) may have written real files first, and dropping those would lose genuine
# writes from git's ground truth (a recall regression). The reliable signal is the
# STRUCTURED permission decision the harness records on the result line
# (`permissionDecision.decision == "reject"` / a non-empty `toolDenialKind`); the
# refusal text is only a fallback for older transcripts that lack those fields.
# `toolDenialKind` values that mean the command was BLOCKED before running. This is a
# CLOSED, verified set (every value here was confirmed against real transcripts —
# all five shapes being a reject decision and/or one of these kinds —
# so none means "ran then errored"). Keying on the known set, not any truthy value,
# means an unknown future kind falls through to the text fallback: at worst a missed
# denial (a precision extra), never a dropped real write (a recall regression).
_DENIAL_KINDS = frozenset({
    "automode-blocked", "automode-unavailable", "permission-rule", "user-rejected",
})
_DENIAL_MARKERS = (
    "Permission for this action was denied",
    "requested permissions to use",             # interactive permission preamble
    "The user doesn't want to proceed with this tool use",  # interactive user reject
)


def _result_text(result) -> str:
    if not isinstance(result, dict):
        return ""
    c = result.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(b.get("text", "") for b in c if isinstance(b, dict))
    return ""


def _was_denied(result, result_record) -> bool:
    """True when a Bash tool call was blocked by a permission gate BEFORE running
    (so nothing touched disk). Prefers the harness's structured permission decision;
    falls back to its refusal text. Conservative: a plain is_error (ran-then-failed)
    never counts — only a positive refusal signal does."""
    raw = result_record.raw if (result_record is not None and isinstance(result_record.raw, dict)) else {}
    pd = raw.get("permissionDecision")
    # Two verified structured signals that a command was blocked BEFORE running:
    # a reject decision, or a known denial kind (_DENIAL_KINDS). A real corpus denial
    # exists with `toolDenialKind == "user-rejected"` and NO reject decision (an
    # interactive reject), so the decision alone is not enough. We key only on known
    # kinds, never any truthy value, so an unknown kind can never drop a real write.
    if isinstance(pd, dict) and pd.get("decision") == "reject":
        return True
    if raw.get("toolDenialKind") in _DENIAL_KINDS:
        return True
    # Fallback for transcripts without the structured field: the harness refusal text.
    if not isinstance(result, dict) or not result.get("is_error"):
        return False
    return any(m in _result_text(result) for m in _DENIAL_MARKERS)


# --------------------------------------------------------------------- main

def extract_file_changes(
    raw_lines: list[dict], pairs: list[ToolPair], session_id: str | None = None
) -> list[FileChange]:
    """One FileChange per path: edit-tool diffs, bounded by file-history, plus shell writes (never dropped)."""
    edits: dict[str, list[FileChange]] = {}
    shells: dict[str, tuple[str, str]] = {}  # abs -> (display path, op)
    order: list[str] = []

    def seen(k: str):
        if k not in order:
            order.append(k)

    for pair in pairs:
        if pair.name in EDIT_TOOLS:
            got = _edit_change(pair)
            if got:
                edits.setdefault(got[0], []).append(got[1])
                seen(got[0])
        elif pair.name == "Bash" and isinstance(pair.input, dict) and isinstance(pair.input.get("command"), str):
            if _was_denied(pair.result, pair.result_record):
                continue  # a permission-DENIED command is blocked before it runs: nothing
                          # was written, so its shell-inferred targets are phantom writes.
                          # (A ran-then-errored command is NOT skipped — its writes may be real.)
            for p, op in _shell_targets(pair.input["command"]):
                k = _norm(p, pair.call_record.cwd)
                shells.setdefault(k, (p, op))
                seen(k)

    hist = _history(raw_lines)
    for k in hist:
        seen(k)

    out: list[FileChange] = []
    for k in order:
        if k in edits:
            cs = edits[k]
            comp = min((c.diff_completeness for c in cs), key=_RANK.get)
            if k in shells:
                comp = min(comp, "partial", key=_RANK.get)  # a shell write the edit diff cannot show
            diffs = [c.diff for c in cs if c.diff]
            diff = redact_secrets("\n".join(diffs)) if diffs else None
            if diff is None:
                comp = "unavailable"
            out.append(FileChange(cs[0].path, cs[0].op, diff, comp, "edit_tool"))
        elif k in hist:
            disp, op = shells.get(k, (k, hist[k]))
            # A backup proves the file changed; its content is not in the transcript -> partial, no diff.
            out.append(FileChange(disp, hist[k] if k not in shells else op, None, "partial", "file_history"))
        else:
            disp, op = shells[k]
            out.append(FileChange(disp, op, None, "unavailable", "shell_inferred"))
        # path-scoped stable id: a file_change is one-per-path (k = normalized abs
        # path), so the path IS its key; session-scoped to stay globally unique like
        # the uuid-derived ids. (Which events caused it is a lineage concern.)
        out[-1].id = event_id(session_id or "", k)
    return out
