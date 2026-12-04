"""Scene coordinates ("return to the exact scene") — pin + reproduce a session.

Four coordinate groups: session · repo · code_state · machine. The job is to let a
consumer resume to this exact session and know where its code stood.

GOVERNING honesty rule ("source attribution"): every field carries a `source`:
  - from_transcript : the byte is IN the transcript — always reliable.
  - live_probe      : observed by a git/OS probe AT EXTRACT TIME. NOT guaranteed to equal
                      session-time (the repo may have moved); the tag says so. Structurally
                      stable facts only (repo root, remote, OS) are probed this way.
  - unavailable     : not recoverable. `value` is null and `reason` says why.

The username is NOT probed: it is read from the home segment of a recorded path
(`/Users/<user>/…`), a transcript fact that is session-accurate. That path-user gives a
ONE-WAY machine check: a path-user that DISAGREES with the extract-machine user proves a
different machine (different account), so hostname/os/timezone degrade to `unavailable`
rather than misreport. The converse does NOT hold — two machines can share a username
(e.g. two of one person's Macs), so a MATCH proves nothing. On a match host/os/timezone
stay `live_probe`: honest extract-time observations that MAY differ from session time, never
a claim of "same machine". Offline we cannot do better — the session's hostname is not in
the transcript — so the honesty rests on the `live_probe` tag, not on a guess.

VOLATILE session-time state — dirty worktree, HEAD sha, uncommitted-diff hash — is NEVER
probed in offline v0 and is always `unavailable`. A live probe would report EXTRACT-TIME
state and pass it off as SESSION-TIME state: that is the fabricated scene this design most wants to avoid.
Session-time HEAD, when it exists, is recoverable from visible `git` calls in the commands section
(`commands[].git.observed_state`), not fabricated here.

IDENTITY fields (repo root / remote / cwd / transcript path / slug / user / hostname) are
stored in cleartext in the private dev trace — that is exactly what "return to the exact scene" needs — and
marked `identity: true` so the public-snapshot scrubber can wipe them. They are NOT
pre-scrubbed here (scrub it and you can no longer return to the scene). Over-marking identity
is safe (the scrubber wipes more); under-marking leaks, so anything holding a filesystem path
or a personal name is marked.

NOTE (scrubber coverage): the public-snapshot scrubber now EXISTS — `publish.scrub_public_snapshot`.
It walks the whole trace and wipes every field marked `identity: true` (not just
`scene`, so a mark anywhere is caught), returning a public copy and leaving the private trace
untouched; coverage is `tests/test_publish.py`. A private trace still holds cleartext identity by
design (this is a private dev trace) — that is intended, not a leak — but a public snapshot must
never be produced without running the scrubber first.
"""
from __future__ import annotations

import getpass
import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from session_tracer.files import redact_secrets

# Volatile session-time state: always unavailable offline. Probing it would fabricate the scene.
_HEAD_REASON = ("offline-v0: an extract-time HEAD is not the session-time HEAD; "
                "session-time HEAD may appear in commands[].git.observed_state")
_DIFF_REASON = "offline-v0: session-time uncommitted diff is not recoverable"
_DIRTY_REASON = "offline-v0: session-time worktree cleanliness is not recoverable"
_TAG_REASON = "deferred (latest tag is a later field)"


def _field(value, source, *, identity: bool = False, reason: str | None = None) -> dict:
    out: dict = {"value": value, "source": source}
    if identity:
        out["identity"] = True
    if reason:
        out["reason"] = reason
    return out


def _unavailable(reason: str, *, identity: bool = False) -> dict:
    return _field(None, "unavailable", identity=identity, reason=reason)


def _first(records, attr):
    for r in records:
        v = getattr(r, attr, None)
        if v:
            return v
    return None


# macOS/Linux home roots carry non-user entries (shared/system dirs). A path under one of
# these is NOT a real user home, so it must not be read as a username (e.g. /Users/Shared → "Shared").
_NON_USER_HOMES = frozenset({"shared", "guest", "lost+found"})


def _user_from_path(cwd: str | None) -> str | None:
    """The session-time username, read from the home segment of a recorded path
    (`/Users/<user>/…` on macOS, `/home/<user>/…` on Linux). This is a TRANSCRIPT fact —
    session-accurate — so it beats probing getpass on the extract machine. None for a
    non-home-rooted path or a known non-user home entry (then the caller falls back to the
    probe)."""
    if not cwd:
        return None
    parts = PurePosixPath(cwd).parts  # ('/', 'Users', 'alice', …)
    if len(parts) >= 3 and parts[1] in ("Users", "home"):
        candidate = parts[2]
        if candidate.lower() in _NON_USER_HOMES:
            return None
        return candidate
    return None


def _git(cwd: str, *args: str) -> str | None:
    """One read-only git call from `cwd`. Any failure (not a repo, git missing, timeout,
    non-zero exit) → None. No shell; bounded; never raises."""
    try:
        r = subprocess.run(
            ["git", "-C", cwd, *args],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    out = r.stdout.strip()
    return out or None


def live_probe(cwd: str | None) -> dict:
    """Probe structurally-stable repo/OS facts AT EXTRACT TIME. Returns a dict of value|None
    plus `cwd_resolved` / `repo_resolved` flags. Volatile session-time state is never probed
    here. Every value is None when it cannot be read; the caller maps None → unavailable."""
    cwd_resolved = bool(cwd) and Path(cwd).is_dir()
    repo_root = _git(cwd, "rev-parse", "--show-toplevel") if cwd_resolved else None
    repo_resolved = repo_root is not None
    remote = _git(cwd, "remote", "get-url", "origin") if repo_resolved else None
    upstream = (_git(cwd, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
                if repo_resolved else None)
    try:
        hostname = socket.gethostname() or None
    except OSError:
        hostname = None
    try:
        user = getpass.getuser() or None
    except (OSError, KeyError):
        user = None
    try:
        osname = f"{platform.system()} {platform.release()}".strip() or None
    except OSError:
        osname = None
    try:
        tz = datetime.now(timezone.utc).astimezone().tzname() or None
    except (OSError, ValueError):
        tz = None
    return {
        "repo_root": repo_root,
        "repo_name": Path(repo_root).name if repo_root else None,
        "remote_url": redact_secrets(remote) if remote else None,
        "upstream": upstream,
        "hostname": hostname,
        "os": osname,
        "user": user,
        "timezone": tz,
        "cwd_resolved": cwd_resolved,
        "repo_resolved": repo_resolved,
    }


def _probed(probe: dict, key: str, *, identity: bool = False) -> dict:
    """Map one live_probe result into a field dict: a value → live_probe, a None → unavailable
    with a reason that names why the probe could not reach it."""
    v = probe.get(key)
    if v is not None:
        return _field(v, "live_probe", identity=identity)
    if not probe.get("cwd_resolved"):
        reason = "probe: transcript cwd no longer exists"
    elif key in ("repo_root", "repo_name", "remote_url", "upstream") and not probe.get("repo_resolved"):
        reason = "probe: cwd is not inside a git repo"
    else:
        reason = "probe: not available on this machine"
    return _unavailable(reason, identity=identity)


def extract_scene(records, transcript_path: str, *, prober=live_probe) -> dict:
    """Build the four scene-coordinate groups. `prober` is the live-probe callable, injectable
    for tests; pass None to disable all probing (every live_probe field → unavailable)."""
    path = Path(transcript_path)
    cwd = _first(records, "cwd")
    if prober is None:
        probe = {"cwd_resolved": False, "repo_resolved": False}
        for k in ("repo_root", "repo_name", "remote_url", "upstream",
                  "hostname", "os", "user", "timezone"):
            probe[k] = None
        probe_disabled = True
    else:
        probe = prober(cwd)
        probe_disabled = False

    def probed(key, *, identity=False):
        if probe_disabled:
            return _unavailable("probe: disabled", identity=identity)
        return _probed(probe, key, identity=identity)

    # Username is a transcript fact (home segment of cwd) — session-accurate, so prefer it
    # over the extract-machine getpass probe. It gives a ONE-WAY machine check: a path-user
    # that disagrees with the extract-machine user PROVES a different machine, so its
    # hostname/os/timezone must not be passed off as the session's. A MATCH proves nothing
    # (two Macs can share a username), so on a match host/os/timezone stay live_probe —
    # honest extract-time values, never a "same machine" claim.
    path_user = _user_from_path(cwd)
    if path_user is not None:
        user_field = _field(path_user, "from_transcript", identity=True)
    else:
        user_field = probed("user", identity=True)
    different_machine_proven = bool(path_user and probe.get("user") and path_user != probe["user"])

    def machine_probed(key, *, identity=False):
        if different_machine_proven:
            return _unavailable(
                "probe: session user (from cwd path) != extract-machine user — a different machine",
                identity=identity,
            )
        return probed(key, identity=identity)

    return {
        "session": {
            # session_id == the --resume id. The resume COMMAND is deliberately not stored:
            # a consumer composes it from session_id + repo root, keeping the
            # tracer free of consumer logic.
            "session_id": _field(path.stem, "from_transcript"),
            "transcript_path": _field(str(path), "from_transcript", identity=True),
            "project_slug": _field(path.parent.name, "from_transcript", identity=True),
            "entrypoint": _field(_first(records, "entrypoint"), "from_transcript"),
        },
        "repo": {
            "repo_name": probed("repo_name"),
            "remote_url": probed("remote_url", identity=True),
            "repo_root": probed("repo_root", identity=True),
            "branch": _field(_first(records, "git_branch"), "from_transcript"),
            "upstream": probed("upstream"),
            "dirty": _unavailable(_DIRTY_REASON),
            "latest_tag": _unavailable(_TAG_REASON),
        },
        "code_state": {
            "head_sha": _unavailable(_HEAD_REASON),
            "uncommitted_diff_hash": _unavailable(_DIFF_REASON),
        },
        "machine": {
            "hostname": machine_probed("hostname", identity=True),
            "cc_version": _field(_first(records, "version"), "from_transcript"),
            "cwd": _field(cwd, "from_transcript", identity=True),
            "os": machine_probed("os"),
            "user": user_field,
            "timezone": machine_probed("timezone"),
        },
        "probe": {
            "attempted": not probe_disabled,
            "cwd_resolved": bool(probe.get("cwd_resolved")),
            "repo_resolved": bool(probe.get("repo_resolved")),
        },
    }
