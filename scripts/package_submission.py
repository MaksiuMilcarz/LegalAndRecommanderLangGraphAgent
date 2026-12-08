"""Build a clean, minimal, test-free OLAT submission bundle matching `old/README.md`.

Output layout (`submission/`):
  submission/
  ├── main.py                        # Self-contained entry point (auto-starts Speakeasy when configured)
  ├── requirements.txt               # Exact pinned speakeasypy + portable 4-bit MLX / CUDA deps
  ├── .env.example                   # Clean config template (ZERO secrets copied!)
  ├── README.md                      # Crisp grader quick-start guide
  ├── explaination.md                # Full system architecture, design rationale & runbook
  ├── langgraph_execution_flow.png   # Annotated high-resolution LangGraph 1.2 execution diagram
  └── additional_files/
      ├── src/                       # Runtime modules ONLY (no tests/, no eval/, no eda/, no old/)
      ├── dataset/                   # graph.nt + 4 CSVs (380 MB, truly standalone; optional --no-dataset)
      └── rag_docs/                  # primary_doc.pdf, fallback_doc.pdf, script.pdf (optional --no-docs)

Usage:
  .venv/bin/python scripts/package_submission.py [--zip] [--no-dataset] [--no-script]
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RUNTIME_SRC_FILES = [
    "__init__.py",
    "config.py",
    "llm_client.py",
    "speakeasy_adapter.py",
]
RUNTIME_SRC_DIRS = [
    "graph",
    "guardrails",
    "kg",
    "rag",
]

SUBMISSION_MAIN_SHIM = '''"""ATAI HS26 Submission Entry Point (Speakeasy-ready, zero-config fallback LLM).

Usage:
  1. pip install -r requirements.txt
  2. cp .env.example .env   # add SPEAKEASY_USERNAME and SPEAKEASY_PASSWORD
  3. python main.py         # connects directly to https://speakeasy.ifi.uzh.ch
     python main.py --cli   # interactive terminal chat
     python main.py --setup # pre-build KG + Legal KB indexes & verify backend
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_BASE = Path(__file__).resolve().parent
_ADD = _BASE / "additional_files"
if str(_ADD) not in sys.path:
    sys.path.insert(0, str(_ADD))
from dotenv import load_dotenv as _load_env
_load_env(_BASE / ".env", override=False)

os.environ.setdefault("BUILD_CACHE_DIR", str(_BASE / "build_cache"))
os.environ.setdefault("ARTIFACTS_DIR", str(_BASE / "artifacts"))
if (_ADD / "dataset" / "graph.nt").exists():
    os.environ.setdefault("DATASET_DIR", str(_ADD / "dataset"))
if (_ADD / "rag_docs" / "primary_doc.pdf").exists():
    os.environ.setdefault("RAG_DOCS_DIR", str(_ADD / "rag_docs"))

'''

SUBMISSION_README = """# ATAI HS26 — Legal & Movie Conversational Agent (Submission Bundle)

Clean, runnable, test-free submission structured according to the UZH ATAI HS26 template.

## Directory Structure
```text
submission/
├── main.py                        # Entry point (Speakeasy default, or --cli / --ask / --setup / --health)
├── requirements.txt               # All dependencies incl. pinned speakeasypy commit
├── .env.example                   # Configuration template (copy to .env with Speakeasy credentials)
├── README.md                      # This quick-start guide
├── explaination.md                # Architecture explanation, design decisions & runbook
├── langgraph_execution_flow.png   # Annotated LangGraph 1.2 execution flow diagram
├── additional_files/
│   ├── src/                       # Runtime LangGraph, Guardrails, KG/SPARQL, Recommender & Legal RAG code
│   ├── dataset/                   # Self-contained KG & ratings data (graph.nt + 4 CSVs, 380 MB)
│   └── rag_docs/                  # primary_doc.pdf (EU AI Act), fallback_doc.pdf (Magnifica Humanitas), script.pdf
├── report.pdf                     # (Add before final OLAT upload)
└── presentation.pdf               # (Add before final OLAT upload)
```

## Quick Start (Any Machine — macOS Apple Silicon, Linux CUDA GPU, or Windows)

```bash
# 1. Install dependencies (includes pinned speakeasypy commit)
pip install -r requirements.txt

# 2. Configure Speakeasy bot credentials (never committed to git)
cp .env.example .env
# Edit .env and set SPEAKEASY_USERNAME and SPEAKEASY_PASSWORD

# 3. (Optional one-time warm setup) Build fast local KG + Legal KB caches
python main.py --setup

# 4. Run on UZH Speakeasy (https://speakeasy.ifi.uzh.ch)
python main.py
# Or pass credentials explicitly:
python main.py --speakeasy --username YOUR_BOT --password YOUR_PASSWORD

# 5. Interactive local terminal chat (with latency/route/citation trace)
python main.py --cli --trace
```

## Deterministic Model Selection (100% Local Open-Weight, Zero External APIs)
1. **Embedding Model (`BAAI/bge-small-en-v1.5`, 133 MB):** auto-downloads from HuggingFace on first run and caches locally.
2. **Local LLM (`LLM_BACKEND=auto`, default):**
   - **Priority 1 (`oMLX` / OpenAI-compat at `http://localhost:8000/v1`):** probed in `1.0 s`; always used when running (fastest, lock-free continuous batching).
   - **Priority 2 (Apple Silicon `macOS arm64`):** `mlx-community/Qwen3.5-9B-4bit` via `mlx-lm` (`5.98 GB`, auto-downloaded once and cached locally).
   - **Priority 3 (Linux / Windows CUDA / CPU):** `Qwen/Qwen3.5-9B` (official post-trained Instruct checkpoint) via HuggingFace `transformers`, automatically quantized to **4-bit NF4 (`bitsandbytes`)** on CUDA GPUs (~6 GB VRAM).
   - Override anytime with `ATAI_MODEL=<hf_repo_id>` (identical to the legacy submission) or `--backend {auto,openai,mlx,transformers,offline}`.

## Data Auto-Discovery
`graph.nt` and CSV files (`item_ratings.csv`, `user_ratings.csv`, `plots.csv`, `user_comments.csv`) are auto-discovered across `./dataset/`, `./data/space_mounts/atai-hs26/dataset/`, `/files/data/space_mounts/atai-hs26/dataset/`, `/space-mounts/atai-hs26/dataset/`, and `/space_mounts/atai-hs26/dataset/`, or via `DATASET_DIR=/path/to/dataset`.
"""


def _ignore_junk(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n in ("__pycache__", ".DS_Store") or n.endswith((".pyc", ".pyo"))}


DATASET_FILES = (
    "graph.nt",
    "item_ratings.csv",
    "plots.csv",
    "user_comments.csv",
    "user_ratings.csv",
)
PRESERVE_USER_FILES = (".env", "report.pdf", "presentation.pdf")


def build_bundle(
    out_dir: Path,
    include_docs: bool = True,
    include_script: bool = True,
    include_dataset: bool = True,
    make_zip: bool = False,
    include_env_in_zip: bool = False,
) -> Path:
    # Preserve user-placed files (.env, report.pdf, presentation.pdf) across rebuilds
    preserved: dict[str, bytes] = {}
    if out_dir.exists():
        for name in PRESERVE_USER_FILES:
            fp = out_dir / name
            if fp.is_file():
                preserved[name] = fp.read_bytes()
        shutil.rmtree(out_dir)
    add_src = out_dir / "additional_files" / "src"
    add_src.mkdir(parents=True, exist_ok=True)
    for name, raw in preserved.items():
        (out_dir / name).write_bytes(raw)

    # Copy ONLY runtime Python modules (zero tests, zero eval scripts, zero EDA, zero secrets)
    for fname in RUNTIME_SRC_FILES:
        src_f = ROOT / "src" / fname
        if src_f.exists():
            shutil.copy2(src_f, add_src / fname)
    for dname in RUNTIME_SRC_DIRS:
        shutil.copytree(ROOT / "src" / dname, add_src / dname, ignore=_ignore_junk)
    # Remove visualization helper from minimal runtime package? Keep graph/visualize.py only if called by --visualize;
    # keeping it (6 KB) ensures `python main.py --visualize` still works out of the box!

    # Write self-contained main.py by prepending sys.path shim for additional_files/
    orig_main = (ROOT / "main.py").read_text(encoding="utf-8")
    # Strip module docstring header so shim docstring stays on top
    body_start = orig_main.find("from __future__ import annotations")
    main_body = orig_main[body_start:] if body_start != -1 else orig_main
    main_body = main_body.replace("from __future__ import annotations\n", "", 1)
    (out_dir / "main.py").write_text(SUBMISSION_MAIN_SHIM + main_body, encoding="utf-8")

    # Copy requirements.txt, .env.example (NEVER real .env!), README.md, explaination.md, LangGraph PNG
    shutil.copy2(ROOT / "requirements.txt", out_dir / "requirements.txt")
    shutil.copy2(ROOT / ".env.example", out_dir / ".env.example")
    (out_dir / "README.md").write_text(SUBMISSION_README, encoding="utf-8")

    lg_png = ROOT / "artifacts" / "langgraph_execution_flow.png"
    if lg_png.exists():
        shutil.copy2(lg_png, out_dir / "langgraph_execution_flow.png")
    exp_src = ROOT / "explaination.md"
    if exp_src.exists():
        exp_text = exp_src.read_text(encoding="utf-8")
        # Rewrite relative diagram link so `explaination.md` renders cleanly inside submission/
        exp_text = exp_text.replace(
            "(artifacts/langgraph_execution_flow.png)",
            "(langgraph_execution_flow.png)",
        ).replace(
            "[`artifacts/langgraph_execution_flow.png`]",
            "[`langgraph_execution_flow.png`]",
        )
        (out_dir / "explaination.md").write_text(exp_text, encoding="utf-8")

    # Copy RAG PDF documents if requested
    if include_docs:
        rag_src = ROOT / "old" / "additional_files" / "rag_docs"
        rag_dst = out_dir / "additional_files" / "rag_docs"
        rag_dst.mkdir(parents=True, exist_ok=True)
        for pdf in ("primary_doc.pdf", "fallback_doc.pdf", "script.pdf"):
            if pdf == "script.pdf" and not include_script:
                continue
            p = rag_src / pdf
            if p.exists():
                shutil.copy2(p, rag_dst / pdf)

    # Copy raw KG dataset files if requested (truly self-contained copy-and-paste folder)
    if include_dataset:
        ds_src = ROOT / "data" / "space_mounts" / "atai-hs26" / "dataset"
        ds_dst = out_dir / "additional_files" / "dataset"
        ds_dst.mkdir(parents=True, exist_ok=True)
        for fname in DATASET_FILES:
            p = ds_src / fname
            if p.exists():
                shutil.copy2(p, ds_dst / fname)

    if make_zip:
        zpath = out_dir.with_suffix(".zip")
        if zpath.exists():
            zpath.unlink()
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in sorted(out_dir.rglob("*")):
                if fp.is_file() and (include_env_in_zip or fp.name != ".env"):
                    zf.write(fp, fp.relative_to(out_dir.parent))
        return zpath
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Package clean test-free OLAT submission bundle.")
    ap.add_argument("--out", type=Path, default=ROOT / "submission", help="Target output directory.")
    ap.add_argument("--no-docs", action="store_true", help="Skip copying rag_docs PDFs.")
    ap.add_argument("--no-script", action="store_true", help="Skip copying 135 MiB script.pdf.")
    ap.add_argument("--no-dataset", action="store_true", help="Skip copying 380 MB graph.nt + CSVs.")
    ap.add_argument("--zip", action="store_true", help="Also write submission.zip.")
    ap.add_argument("--include-env-in-zip", action="store_true", help="Include submission/.env inside submission.zip.")
    args = ap.parse_args()

    res = build_bundle(
        args.out,
        include_docs=not args.no_docs,
        include_script=not args.no_script,
        include_dataset=not args.no_dataset,
        make_zip=args.zip,
        include_env_in_zip=args.include_env_in_zip,
    )
    py_count = sum(1 for _ in (args.out / "additional_files" / "src").rglob("*.py"))
    tot_mb = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[package] Built clean submission bundle: {args.out} ({py_count} runtime .py files, {tot_mb:.2f} MB)")
    if args.zip:
        print(f"[package] Created zip archive: {res} ({res.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
