"""Risk / safety / side-effects, fact-core (v0).

BOUNDARY: this module records FACTS only — "this command matched a
pattern in category C", never "this command was dangerous / inappropriate". The
category label is an enumerable, documented pattern bucket, not a verdict on the
specific invocation; the consumer judges. No inference of "safe" from the absence
of a failure signal.

Builds on commands.py's quote/heredoc-aware `_segments` (so a danger token inside a
quoted arg or a `bash -c "..."` body is NOT misread) and does NOT recurse into `-c`
bodies. v0 is main-thread only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from session_tracer.commands import _segments, _turn_index_by_line
from session_tracer.files import (
    EDIT_TOOLS,
    _norm,
    _was_denied,
    edit_path,
    redact_deep,
    scan_secret_classes,
)
from session_tracer.parse import event_id
from session_tracer.turns import ToolPair, Turn

# --- category pattern buckets (enumerable, documented; additive) -----------------
_PRIV = {"sudo", "doas", "su"}
# wrappers skipped when finding a segment's effective command head (superset of
# commands.py's _LEADING_SKIP + `env`, which carries VAR=val before the real command).
_WRAP = {"cd", "xargs", "time", "nice", "nohup", "env"}
_GIT = {"git", "gh"}
# git global options that consume the FOLLOWING token (so the subcommand isn't hidden).
_GIT_GLOBAL_ARG = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}

_PKG = {
    "npm": {"install", "i", "ci"},
    "pip": {"install"}, "pip3": {"install"},
    "cargo": {"install"},
    "gem": {"install"},
    "apt": {"install"}, "apt-get": {"install"},
    "brew": {"install"},
    "yarn": {"add"},
    "pnpm": {"add"},
    "poetry": {"add"},
}
_SVC_VERBS = {"start", "stop", "restart", "reload"}

# --- rollback buckets (additive, kind="rollback") -----------------------
# package_uninstall: symmetric with _PKG, judged by words[0] (inherits install's
# flag-value gap). uv handled separately (`uv pip uninstall`).
_PKG_UNINSTALL = {
    "npm": {"uninstall", "remove", "rm", "un", "unlink"},
    "pip": {"uninstall"}, "pip3": {"uninstall"},
    "cargo": {"uninstall"},
    "gem": {"uninstall"},
    "apt": {"remove", "purge", "autoremove"}, "apt-get": {"remove", "purge", "autoremove"},
    "brew": {"uninstall", "remove", "rm"},
    "yarn": {"remove"},
    "pnpm": {"remove", "uninstall", "rm", "un"},
    "poetry": {"remove"},
}


def _effective(toks: list[str]) -> tuple[str | None, bool, list[str]]:
    """(head_basename, privileged, tokens_from_head). Skips wrappers + leading VAR=val
    env assignments; a `sudo`/`doas`/`su` prefix sets privileged and is skipped so the
    real command behind it is still seen."""
    priv = False
    for i, t in enumerate(toks):
        base = os.path.basename(t)
        if base in _PRIV:
            priv = True
            continue
        if base in _WRAP:
            continue
        if "=" in t and not t.startswith("-") and "/" not in t.split("=", 1)[0]:
            continue  # leading `FOO=bar` env assignment before the command
        return base, priv, toks[i:]
    return None, priv, []


def _has_flag(toks: list[str], shorts: set[str], longs: set[str]) -> bool:
    """A flag is present if any token is a named long flag, or a short-flag cluster
    (`-rf`, `-fv`) containing one of `shorts`. Position-independent (`rm x -f` counts)."""
    for t in toks:
        if t in longs:
            return True
        if len(t) > 1 and t[0] == "-" and t[1] != "-" and set(t[1:]) & shorts:
            return True
    return False


def _git_subcommand(toks: list[str]) -> tuple[str, list[str]]:
    """`toks` starts at `git`/`gh`. Return (subcommand, tokens_after_it), skipping
    global options and their arguments."""
    i = 1
    while i < len(toks):
        t = toks[i]
        if t in _GIT_GLOBAL_ARG:
            i += 2
            continue
        if t.startswith("-"):
            i += 1
            continue
        return t, toks[i + 1:]
    return "", []


def classify_safety(command: str) -> list[dict]:
    """Risk / side-effect categories present in a (possibly compound) command.

    One entry per category, first-seen order; `[]` when nothing matches. Each entry:
    `{"category": str, "matched": <pattern name>, "kind": "danger"|"side_effect"|"rollback"}`.
    `matched` is the FIRST pattern that hit the category (add() dedupes by category). A
    command may carry several categories at once (overlap is a fact, not a bug): e.g.
    `git reset --hard` is both history_rewrite(danger) and vcs_undo(rollback); the rollback
    tests run as independent `if` blocks AFTER the existing chains so existing categories
    keep their first-seen position.
    """
    out: list[dict] = []
    seen: set[str] = set()

    def add(category: str, matched: str, kind: str) -> None:
        if category not in seen:
            seen.add(category)
            out.append({"category": category, "matched": matched, "kind": kind})

    for toks in _segments(command):
        if not toks:
            continue
        head, priv, rest = _effective(toks)
        if priv:
            add("privileged", "privilege-escalation", "danger")
        if head is None:
            continue
        args = rest[1:]
        words = [t for t in args if not t.startswith("-")]

        # --- destructive -------------------------------------------------------
        if head == "rm" and _has_flag(args, {"r", "f"}, {"--recursive", "--force"}):
            add("destructive", "rm-recursive-force", "danger")
        elif head in {"dd", "shred"} or head.startswith("mkfs"):
            add("destructive", head, "danger")
        elif head == "git":
            sub, grest = _git_subcommand(rest)
            if sub == "clean" and _has_flag(grest, {"f", "d", "x"}, set()):
                add("destructive", "git-clean-force", "danger")

        # --- history_rewrite (git/gh) -----------------------------------------
        if head in _GIT:
            sub, grest = _git_subcommand(rest)
            gwords = [t for t in grest if not t.startswith("-")]
            if sub == "push" and _has_flag(grest, {"f"}, {"--force", "--force-with-lease"}):
                add("history_rewrite", "git-push-force", "danger")
            elif sub == "reset" and _has_flag(grest, set(), {"--hard"}):
                add("history_rewrite", "git-reset-hard", "danger")
            elif sub == "rebase":
                add("history_rewrite", "git-rebase", "danger")
            elif sub == "branch" and (
                _has_flag(grest, {"D"}, set())
                or (_has_flag(grest, set(), {"--delete"}) and _has_flag(grest, {"f"}, {"--force"}))
            ):
                add("history_rewrite", "git-branch-force-delete", "danger")
            elif sub == "commit" and _has_flag(grest, set(), {"--amend"}):
                add("history_rewrite", "git-commit-amend", "danger")
            elif sub == "filter-branch":
                add("history_rewrite", "git-filter-branch", "danger")
            elif sub == "reflog" and "expire" in gwords:
                add("history_rewrite", "git-reflog-expire", "danger")

        # --- package_install ---------------------------------------------------
        if head in _PKG and words and words[0] in _PKG[head]:
            add("package_install", f"{head}-{words[0]}", "side_effect")
        elif head == "uv" and words[:2] == ["pip", "install"]:
            add("package_install", "uv-pip-install", "side_effect")

        # --- service_control ---------------------------------------------------
        if head == "systemctl" and words and words[0] in _SVC_VERBS:
            add("service_control", f"systemctl-{words[0]}", "side_effect")
        elif head == "service" and any(w in _SVC_VERBS for w in words):
            add("service_control", "service", "side_effect")
        elif head == "brew" and words[:1] == ["services"]:
            add("service_control", "brew-services", "side_effect")
        elif head == "launchctl":
            add("service_control", "launchctl", "side_effect")
        elif head == "docker" and words and words[0] in {"run", "start", "stop"}:
            add("service_control", f"docker-{words[0]}", "side_effect")
        elif head == "docker" and words[:1] == ["compose"] and len(words) > 1 and words[1] in {"up", "down"}:
            add("service_control", f"docker-compose-{words[1]}", "side_effect")

        # --- deploy ------------------------------------------------------------
        if head == "kubectl" and words and words[0] in {"apply", "delete"}:
            add("deploy", f"kubectl-{words[0]}", "side_effect")
        elif head == "terraform" and words and words[0] in {"apply", "destroy"}:
            add("deploy", f"terraform-{words[0]}", "side_effect")
        elif head == "docker" and words[:1] == ["push"]:
            add("deploy", "docker-push", "side_effect")
        elif head == "gh" and words[:2] == ["release", "create"]:
            add("deploy", "gh-release-create", "side_effect")

        # === rollback kind (independent ifs, AFTER existing chains) ===
        # --- vcs_undo (git only — gh has no revert/restore/reset) --------------
        if head == "git":
            sub, grest = _git_subcommand(rest)
            gwords = [t for t in grest if not t.startswith("-")]
            if sub in {"revert", "restore", "reset"}:
                add("vcs_undo", f"git-{sub}", "rollback")
            elif sub == "checkout" and ("--" in grest or "." in gwords):
                add("vcs_undo", "git-checkout-discard", "rollback")

        # --- package_uninstall (symmetric with _PKG) ---------------------------
        if head in _PKG_UNINSTALL and words and words[0] in _PKG_UNINSTALL[head]:
            add("package_uninstall", f"{head}-{words[0]}", "rollback")
        elif head == "uv" and words[:2] == ["pip", "uninstall"]:
            add("package_uninstall", "uv-pip-uninstall", "rollback")

        # --- teardown (destroy/remove infra; not service start/stop) -----------
        if head == "terraform" and words[:1] == ["destroy"]:
            add("teardown", "terraform-destroy", "rollback")
        elif head == "kubectl" and words[:1] == ["delete"]:
            add("teardown", "kubectl-delete", "rollback")
        elif head == "helm" and words and words[0] in {"uninstall", "rollback"}:
            add("teardown", f"helm-{words[0]}", "rollback")
        elif head == "docker" and words and words[0] in {"rm", "rmi"}:
            add("teardown", f"docker-{words[0]}", "rollback")
        elif head == "docker" and words[:1] == ["compose"] and len(words) > 1 and words[1] == "down":
            add("teardown", "docker-compose-down", "rollback")  # mirrors service_control predicate + gap
        elif head == "docker-compose" and words[:1] == ["down"]:
            add("teardown", "docker-compose-down", "rollback")

    return out


@dataclass
class CommandSafety:
    id: str                       # == commands[].id join key (event_id(anchor, call_id))
    command_event_ref: dict
    turn_index: int | None
    command: str                  # redacted, for human reading
    ran: bool
    denied: bool
    categories: list[dict] = field(default_factory=list)


def _command_safety(pairs: list[ToolPair], turns: list[Turn]) -> list[CommandSafety]:
    """One entry per main-thread Bash call that matched >=1 safety category. A denied
    command (blocked before running) is still recorded — the pattern was present and the
    attempt is itself a safety fact — but carries ran=False/denied=True so a reader is not
    misled that it ran."""
    turn_of = _turn_index_by_line(turns)
    out: list[CommandSafety] = []
    for p in pairs:
        if p.name != "Bash":
            continue
        raw_command = (p.input or {}).get("command", "") or ""
        categories = classify_safety(raw_command)
        if not categories:
            continue
        call_rec = p.call_record
        anchor = call_rec.uuid or f"line-{call_rec.line_no}"
        denied = _was_denied(p.result, p.result_record)
        out.append(CommandSafety(
            id=event_id(anchor, p.call_id),
            command_event_ref={"line_uuid": anchor, "block_key": p.call_id},
            turn_index=turn_of.get(call_rec.line_no),
            command=redact_deep(raw_command),
            ran=not denied,
            denied=denied,
            categories=categories,
        ))
    return out


@dataclass
class SecretTouch:
    secret_class: str             # private_key | api_key_literal | kv_secret
    count: int
    location: str                 # command | tool_input | tool_output | thinking | file_diff
    anchor_kind: str              # event | file_change
    where: dict


def _touches(text: str, location: str, anchor_kind: str, where: dict) -> list[SecretTouch]:
    return [SecretTouch(cls, n, location, anchor_kind, where)
            for cls, n in scan_secret_classes(text or "").items()]


def _edit_touches(p: ToolPair, session_id: str | None, where: dict) -> list[SecretTouch]:
    """An edit tool's RAW input is the file-level source of a secret; the stored
    `FileChange.diff` is already redacted and cannot reveal the class, so the content is
    scanned here and anchored to the file_change id recomputed with the SAME formula
    files.extract_file_changes uses (`event_id(session_id or "", _norm(path, cwd))`). Scanned
    ONLY here, never also as tool_input, so one secret in one edit is one touch.

    If the path does not resolve (a malformed edit with no file_path) there is no file_change
    to anchor to — but the secret must NOT be dropped silently, so it falls back to an
    event-anchored tool_input scan."""
    inp = p.input if isinstance(p.input, dict) else {}
    payload = " ".join(str(v) for k, v in inp.items() if k not in ("file_path", "notebook_path"))
    if not payload.strip():
        return []
    path = edit_path(p.name, inp)
    if not isinstance(path, str):
        return _touches(payload, "tool_input", "event", where)
    fid = event_id(session_id or "", _norm(path, p.call_record.cwd))
    return _touches(payload, "file_diff", "file_change", {"file_change_id": fid})


def _input_touches(p: ToolPair, where: dict) -> list[SecretTouch]:
    """Non-edit tool input: the `command` field of ANY tool that carries one (not just Bash,
    so a non-Bash tool's command text is never dropped) + the remaining input values."""
    inp = p.input if isinstance(p.input, dict) else {}
    out: list[SecretTouch] = []
    cmd = inp.get("command")
    if isinstance(cmd, str):
        out += _touches(cmd, "command", "event", where)
    other = " ".join(str(v) for k, v in inp.items() if k != "command")
    if other.strip():
        out += _touches(other, "tool_input", "event", where)
    return out


def _output_touches(p: ToolPair, where: dict) -> list[SecretTouch]:
    raw = p.result_record.raw if (p.result_record is not None and isinstance(p.result_record.raw, dict)) else {}
    tur = raw.get("toolUseResult")
    if not isinstance(tur, dict):
        return []
    return _touches(f"{tur.get('stdout', '') or ''}\n{tur.get('stderr', '') or ''}", "tool_output", "event", where)


def _thinking_touches(turns: list[Turn]) -> list[SecretTouch]:
    out: list[SecretTouch] = []
    for t in turns:
        for r in t.records:
            ra = r.uuid or f"line-{r.line_no}"
            for i, b in enumerate(r.blocks):
                if isinstance(b, dict) and b.get("type") in {"thinking", "text"}:
                    out += _touches(b.get("thinking") or b.get("text") or "", "thinking", "event",
                                    {"line_uuid": ra, "block_key": f"{b.get('type')}-{i}"})
    return out


def _secret_touches(pairs: list[ToolPair], turns: list[Turn], session_id: str | None) -> list[SecretTouch]:
    """One SecretTouch per (class, surface instance), scanning the RAW (pre-redaction)
    content so the class stays visible. Surfaces: edit-tool file content
    (file_change-anchored), other tool input (command + rest), tool output, and
    thinking/text blocks (event-anchored). The value is never stored — only class, count,
    location."""
    out: list[SecretTouch] = []
    for p in pairs:
        call_rec = p.call_record
        where = {"line_uuid": call_rec.uuid or f"line-{call_rec.line_no}", "block_key": p.call_id}
        out += _edit_touches(p, session_id, where) if p.name in EDIT_TOOLS else _input_touches(p, where)
        out += _output_touches(p, where)
    out += _thinking_touches(turns)
    return out


@dataclass
class Safety:
    commands: list[CommandSafety] = field(default_factory=list)
    secret_touches: list[SecretTouch] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def extract_safety(pairs: list[ToolPair], turns: list[Turn], session_id: str | None) -> Safety:
    """Assemble the safety section: the command ledger, secret-touch markers, and a summary.
    `by_category` counts COMMANDS hitting each category (not raw hits); `secret_touch_classes`
    sums counts per class; `secrets_present` is whether any secret touch was found."""
    commands = _command_safety(pairs, turns)
    secret_touches = _secret_touches(pairs, turns, session_id)

    by_category: dict[str, int] = {}
    for c in commands:
        for cat in c.categories:
            by_category[cat["category"]] = by_category.get(cat["category"], 0) + 1
    secret_touch_classes: dict[str, int] = {}
    for t in secret_touches:
        secret_touch_classes[t.secret_class] = secret_touch_classes.get(t.secret_class, 0) + t.count

    summary = {
        "by_category": by_category,
        "secret_touch_classes": secret_touch_classes,
        "secrets_present": bool(secret_touches),
    }
    return Safety(commands=commands, secret_touches=secret_touches, summary=summary)
