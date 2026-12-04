"""CLI: python -m session_tracer <transcript.jsonl> [--out DIR]."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from session_tracer.publish import public_export
from session_tracer.trace import build_trace, write_trace


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="session_tracer")
    ap.add_argument("transcript")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--raw",
        action="store_true",
        help="write the unscrubbed trace with identity coordinates (username, hostname, "
        "cwd, repo root, git remote, transcript path) — for your own machine only. "
        "Default output is identity-scrubbed.",
    )
    args = ap.parse_args(argv)
    try:
        trace = build_trace(args.transcript)
    except OSError as e:
        print(f"cannot read {args.transcript}: {e}", file=sys.stderr)
        return 2
    # Derive the output path from the scene coordinates (the single source since 0.5.0):
    # session_id names the file, the cwd basename names the project folder (preserving the
    # pre-fold layout). Both are from_transcript facts. Read them from the raw `trace` here:
    # public_export returns a COPY whose identity-marked cwd is nulled, so deriving the
    # folder name from the export would degrade it to "unknown".
    scene = trace["scene"]
    session_id = scene["session"]["session_id"]["value"]
    cwd = scene["machine"]["cwd"]["value"]
    project = Path(cwd).name if cwd else "unknown"
    out_trace = trace if args.raw else public_export(trace)
    path = write_trace(out_trace, args.out, session_id, project)
    print(path)
    return 0


def run() -> None:
    """Console-script entry point (``session-tracer``). Zero-arg wrapper so the
    ``[project.scripts]`` entry can call it; forwards argv to ``main`` like ``__main__``."""
    sys.exit(main(sys.argv[1:]))
