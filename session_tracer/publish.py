"""The public-snapshot scrubber.

A private dev trace stores identity coordinates in cleartext — repo root / remote /
cwd / transcript path / project slug / user / hostname — because "return to the exact scene" needs
them, each marked ``identity: true`` by scene.py. This turns such a trace into a
PUBLIC copy with every identity value wiped, leaving the private trace untouched.

Export-time only: it is NOT wired into build_trace. A private trace is meant to
hold cleartext identity (that is the design); a public snapshot must never be
produced without running this first.

SCOPE — structured coordinates, not free text. It wipes the MARKED identity fields
(mark-driven, walking the whole trace, so a mark anywhere is caught — over-scrubbing
is safe per scene.py). It does NOT scrub identity that may appear inside free-text
command/event content; that is the separate content-redaction track
(hash-by-default), deliberately out of scope here.
"""
from __future__ import annotations

import copy
import re

# A home-directory path (/Users/<name>, /home/<name>, /root) embedded in free-text body
# content (file_path, git cwd, command strings, prompt text) — the username leak that
# survives scene-scrubbing. Boundaries keep it from over-matching:
#   (?<![\w/])  left boundary — so /root does NOT match inside /opt/root/x, and a path is
#               only taken at a real start (string start, whitespace, quote, …).
#   [^/\s]+     the user segment stops at a slash OR whitespace — so a home path mentioned
#               in prose ("... is /Users/alice and ...") masks ONLY the path, not the rest
#               of the sentence, and a trailing /Users/alice2 is taken whole (no "~2").
#   (?=[/\s]|$) right boundary — the path ends at a slash, whitespace, or end of string.
_HOME_RE = re.compile(r"(?<![\w/])(/Users/[^/\s]+|/home/[^/\s]+|/root)(?=[/\s]|$)")


def _scrub_node(node) -> None:
    if isinstance(node, dict):
        if node.get("identity") is True and node.get("value") is not None:
            node["value"] = None
            node["redacted"] = True  # wiped by the scrubber, distinct from an absent value
        for v in node.values():
            _scrub_node(v)
    elif isinstance(node, list):
        for v in node:
            _scrub_node(v)


def scrub_public_snapshot(trace: dict) -> dict:
    """Return a public copy of ``trace`` with every identity value removed.

    The input is not mutated (deep-copied first), so the private trace keeps its
    cleartext coordinates.
    """
    pub = copy.deepcopy(trace)
    _scrub_node(pub)
    # source.transcript_path is a cleartext filesystem path that is NOT in _field
    # form (so it carries no identity mark) — blank it explicitly. Everything else
    # in source (agent, agent_version, transcript_hash) is non-identity and kept.
    src = pub.get("source")
    if isinstance(src, dict) and src.get("transcript_path"):
        src["transcript_path"] = None
    return pub


def _mask_str(s: str) -> str:
    """Replace every home-directory path in one string with ``~``."""
    return _HOME_RE.sub("~", s)


def _walk_mask(node) -> None:
    """Mask home-dir paths in every string value of ``node``, recursively, in place.
    Dict keys are schema field names (never paths), so they are left untouched."""
    if isinstance(node, dict):
        items = node.items()
    elif isinstance(node, list):
        items = enumerate(node)
    else:
        return
    for key, value in items:
        if isinstance(value, str):
            node[key] = _mask_str(value)
        else:
            _walk_mask(value)


def public_export(trace: dict) -> dict:
    """A public copy safe to share AFTER a glance: structured identity scrubbed
    (``scrub_public_snapshot``) AND every home-dir path (``/Users/<name>``, ``/home/<name>``,
    ``/root``) masked to ``~`` throughout the free-text body (file paths, git cwd, command
    strings, prompt text) — regardless of whether a home could be derived from scene coords.

    NOT anonymous: it deliberately keeps non-home absolute paths and the user's own
    prompt text — a trace is a record of the session, so the user reviews before sharing.
    The input trace is not mutated.
    """
    pub = scrub_public_snapshot(trace)  # deep copy; scene coordinates nulled
    _walk_mask(pub)
    return pub
