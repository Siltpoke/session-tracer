# session-tracer

Turn a Claude Code session into one open-format JSON **trace** — a machine-readable record of
what the agent actually did: files changed, commands run, tests, git activity, plus the general
session facts (intent, interaction, safety). session-tracer only *reads* a raw transcript and
*writes* the trace. It renders nothing and depends on nothing at runtime. The file is the endpoint:
feed it to your own tools, archive it, or have your agent render it for you.

**Status:** working. **Reads Claude Code transcripts only today** — other agents will be added as
people ask for them.

## Install

```bash
pip install git+https://github.com/Siltpoke/session-tracer
```

Pure Python, 3.10+, zero third-party dependencies.

## Use

```bash
session-tracer <transcript.jsonl> [--out DIR]
```

It prints the path of the JSON it writes.

**The default output removes machine identity, but is not anonymous — glance before sharing.**
It does two things: (1) wipes the structured identity coordinates (hostname, username, repo root,
git remote URL, transcript path); (2) masks home-directory paths
(`/Users/<name>`, `/home/<name>`, `/root`) to `~` everywhere in the body, so no path reveals a
username. Secrets like API keys are masked
regardless. **What stays:** your own verbatim prompts (`intent`, `interaction`) and non-home
absolute paths (e.g. `/work`, `/tmp`) — a trace is a record of your session, not an anonymous
artifact. Read it before posting it somewhere public.

Pass **`--raw`** to keep the full identity coordinates (username, hostname, absolute home paths)
in the output. A `--raw` trace identifies you and your machine — use it only locally.

```bash
session-tracer <transcript.jsonl>          # scrubbed (default) — shareable
session-tracer <transcript.jsonl> --raw    # with identity — your machine only
```

## Let your own agent do it

You do not need to hunt for the transcript file. Paste this to your Claude Code agent and it will
find the session, run the tool, and show you the result:

```text
Install and run session-tracer on THIS session, then show me the trace.

1. Find my current transcript. It lives at:
     ~/.claude/projects/<CWD>/$CLAUDE_CODE_SESSION_ID.jsonl
   where <CWD> is my current working directory with every "/" replaced by "-"
   (e.g. /Users/me/proj -> -Users-me-proj). Claude Code also rewrites some other
   punctuation (like "." and "_") to "-", so if that exact file is not there,
   use the NEWEST *.jsonl in that project folder instead — that fallback is the
   reliable path. $CLAUDE_CODE_SESSION_ID is in your env.
2. Run:  pip install git+https://github.com/Siltpoke/session-tracer
3. Run:  session-tracer <that transcript path> --out ./session-trace
   (default output masks machine identity + home paths; it still holds my own
    prompts and non-home paths, so glance at it before sharing it anywhere.)
4. Print where the JSON landed, then open it and turn it into a readable
   artifact for me (a summary of files changed, commands run, tests, and git).
```

## What's in the trace

`scene` (session coordinates) · `intent` (first user intent, user asks) · `interaction`
(decisions/questions) · `commands` (with test runs) · files changed · `safety` (command
categories, secret touches) · git activity. Consumers loose-pick the keys they need; a missing key
degrades to nothing, never an error.

## License

**PolyForm Perimeter License 1.0.1** — Copyright (c) 2026 Jiaqi Duan. This is **source-available,
not OSI open-source**: any use is permitted *except* building a product that competes with
session-tracer. See [`LICENSE`](LICENSE) for the terms.
