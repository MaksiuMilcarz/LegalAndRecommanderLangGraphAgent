#!/usr/bin/env python3
"""Minimal single-file state & iteration helper for zero-to-one-problem-solving.

Zero external dependencies (Python 3.9+ stdlib only).
Avoids premature multi-file boilerplate: manages ONE living STATE.md + optional
archived snapshots in iterations/iter_XX.md when advancing iterations.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ITER_HEADER_RE = re.compile(r"^## 3\. Current Iteration — Iter (\d+):.*$", re.MULTILINE)


def state_template(name: str, domain: str) -> str:
    return (
        f"# Project State: {name}\n\n"
        "## 1. Goal & Constraints\n"
        f"- **Domain & Mapping:** ({domain}) \n"
        "- **Trivial Baseline:** \n"
        "- **Verifier Commands:** smoke `` | eval ``\n"
        "- **Explicit Non-Goals:** \n"
        "- **Top Riskiest Unknowns:** \n"
        "- **Data / Legitimacy Policy:** \n\n"
        "## 2. Data & Verified Facts\n"
        "- **Source & EDA:** `python3 src/eda/inspect_data.py` -> `artifacts/eda/`\n"
        "- **What Data IS:** \n"
        "- **What Data IS NOT:** \n"
        "- **Leakage Axis (MUST split by):** \n"
        "- **Verified Findings:** \n\n"
        "## 3. Current Iteration — Iter 01: Minimal end-to-end vertical slice\n"
        "- **Status:** aligning\n"
        "- **Single New Ingredient:** \n"
        "- **Hypothesis:** \n"
        "- **I/O Contract:** \n"
        "- **Sanity Gates:** boundary check + overfit-1-batch / synthetic ground truth\n"
        "- **Visual & Digest Outputs:** `artifacts/iter_01/` (PNGs + `diagnostics.json`)\n"
        "- **Kill Criterion:** \n"
        "- **Parking Lot (Deferred):** \n\n"
        "## 4. History & Decisions\n"
        "<!-- Append 5-8 lines per completed iteration with metric delta, top failure bucket & commit SHA -->\n"
    )


def eda_stub() -> str:
    return (
        '#!/usr/bin/env python3\n'
        '"""Stage-1 reusable EDA script.\n\n'
        'Emit BOTH:\n'
        '  1. Compact text/JSON summary (<=2 KB stdout + artifacts/eda/summary.json) for text-only & multimodal agents.\n'
        '  2. Native-modality visual montages saved to artifacts/eda/ for human/multimodal inspection.\n'
        '"""\n\n'
        'import json\n'
        'from pathlib import Path\n\n\n'
        'def main() -> None:\n'
        '    out_dir = Path("artifacts/eda")\n'
        '    out_dir.mkdir(parents=True, exist_ok=True)\n'
        '    summary = {"status": "stub", "out_dir": str(out_dir)}\n'
        '    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")\n'
        '    print(json.dumps(summary))\n\n\n'
        'if __name__ == "__main__":\n'
        '    main()\n'
    )


def current_iter_num(state_text: str) -> int:
    m = ITER_HEADER_RE.search(state_text)
    return int(m.group(1)) if m else 1


def cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.dir).resolve()
    (root / "src/eda").mkdir(parents=True, exist_ok=True)
    (root / "artifacts/eda").mkdir(parents=True, exist_ok=True)

    created = []
    state_path = root / "STATE.md"
    if not state_path.exists():
        state_path.write_text(state_template(args.name, args.domain), encoding="utf-8")
        created.append("STATE.md")

    eda_path = root / "src/eda/inspect_data.py"
    if not eda_path.exists():
        eda_path.write_text(eda_stub(), encoding="utf-8")
        created.append("src/eda/inspect_data.py")

    print(f"Initialized at {root} (created: {', '.join(created) or 'none'})")
    print("Next: align on Section 1 of STATE.md before writing solution code.")
    return 0


def cmd_next_iter(args: argparse.Namespace) -> int:
    root = Path(args.dir).resolve()
    state_path = root / "STATE.md"
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing {state_path}. Run `init` first.")

    text = state_path.read_text(encoding="utf-8")
    curr = current_iter_num(text)
    nxt = curr + 1

    # Snapshot current STATE.md before advancing so history is never lost.
    snap_dir = root / "iterations"
    snap_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    snap_path = snap_dir / f"iter_{curr:02d}_{ts}.md"
    snap_path.write_text(text, encoding="utf-8")

    # Update Section 3 header & artifact path in STATE.md.
    new_header = f"## 3. Current Iteration — Iter {nxt:02d}: {args.goal}"
    if ITER_HEADER_RE.search(text):
        updated = ITER_HEADER_RE.sub(new_header, text, count=1)
    else:
        updated = text + f"\n{new_header}\n"
    updated = updated.replace(f"artifacts/iter_{curr:02d}/", f"artifacts/iter_{nxt:02d}/")
    updated = re.sub(r"^(- \*\*Status:\*\* ).*$", r"\1aligning", updated, count=1, flags=re.MULTILINE)
    state_path.write_text(updated, encoding="utf-8")

    (root / f"artifacts/iter_{nxt:02d}").mkdir(parents=True, exist_ok=True)
    print(f"Snapshotted -> {snap_path.relative_to(root)}")
    print(f"Advanced STATE.md -> Iter {nxt:02d}: {args.goal}")
    print("Tip: consider starting a fresh chat (/clear) once Iter spec is aligned.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    root = Path(args.dir).resolve()
    state_path = root / "STATE.md"
    if not state_path.is_file():
        print(f"No STATE.md in {root}")
        return 0
    text = state_path.read_text(encoding="utf-8")
    m = ITER_HEADER_RE.search(text)
    headline = m.group(0) if m else "Iteration header not found"
    status_m = re.search(r"^- \*\*Status:\*\* (.+)$", text, re.MULTILINE)
    status = status_m.group(1) if status_m else "unknown"
    print(f"{root.name} | {headline} | status={status}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Single-file STATE.md & iteration helper")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Create STATE.md and src/eda/inspect_data.py")
    p_init.add_argument("dir", nargs="?", default=".")
    p_init.add_argument("--name", default="Untitled Project")
    p_init.add_argument("--domain", default="general")
    p_init.set_defaults(func=cmd_init)

    p_next = sub.add_parser("next-iter", help="Snapshot STATE.md and advance to Iter N+1")
    p_next.add_argument("dir", nargs="?", default=".")
    p_next.add_argument("--goal", required=True)
    p_next.set_defaults(func=cmd_next_iter)

    p_stat = sub.add_parser("status", help="Print 1-line project iteration status")
    p_stat.add_argument("dir", nargs="?", default=".")
    p_stat.set_defaults(func=cmd_status)

    args = p.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
