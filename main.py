"""Single unified entry point for the ATAI HS26 Legal + Movie LangGraph Agent.

Compatible with UZH Speakeasy (`old/main.py` drop-in contract) AND portable across
any machine without requiring oMLX:
  - Deterministic LLM backend selection (`--backend auto`, default):
      1. Local OpenAI-compatible server (`oMLX` / vLLM / llama-server) at `LLM_BASE_URL`
         (`http://localhost:8000/v1`, fast 1.0 s probe — always used first when running)
      2. Apple Silicon (`macOS arm64`): native 4-bit `mlx-community/Qwen3.5-9B-4bit` (`mlx-lm`)
      3. Linux / Windows CUDA / CPU: `Qwen/Qwen3.5-9B` (official post-trained Instruct)
         via PyTorch `transformers` with automatic 4-bit NF4 (`bitsandbytes`) on CUDA
      4. Graceful offline deterministic + extractive mode (`--offline`)
      (Override fallback model anytime via `ATAI_MODEL=<repo_id>`, matching `old/main.py`;
       explicit `--backend ollama` is also supported.)
  - Embedding model (`BAAI/bge-small-en-v1.5`, 133 MB) auto-downloads from HuggingFace
    on first run and caches locally for zero-network startups thereafter.

Examples:
  First-time portable bootstrap:    python main.py --setup [--download-hf]
  Run on UZH Speakeasy (env/.env):  python main.py --speakeasy
  Interactive terminal chat:        python main.py --cli --trace
  Force native MLX 4-bit fallback:  python main.py --cli --backend mlx --trace
  Force HuggingFace transformers:   python main.py --cli --backend transformers
  Single question JSON trace:       python main.py --ask "What is Article 51(2)?" --trace
  Check active LLM backend health:  python main.py --health
  Build offline KG + Legal indexes: python main.py --build
  Export LangGraph diagram:         python main.py --visualize
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys

from src.config import get_settings
from src.graph.agent import ConversationalAgent
from src.kg.store import KGStore
from src.llm_client import LocalLLMClient
from src.rag.store import LegalKBStore
from src.speakeasy_adapter import SpeakeasyBot


def build_indexes(force: bool = False, with_dense: bool = True, rag_only: bool = False, kg_only: bool = False) -> None:
    s = get_settings()
    if not kg_only:
        print(f"[build] Building Hierarchical Legal KB from {s.rag_docs_dir} (auto-downloads {s.embedding_model} if uncached)...")
        lstore = LegalKBStore(s.legal_db_path, s.legal_emb_path, embedding_model_name=s.embedding_model)
        lstats = lstore.ensure_ready(s.rag_docs_dir, with_dense=with_dense, force_rebuild=force)
        lstore.close()
        print("[build] Legal KB:", json.dumps(lstats, indent=2))
    if not rag_only:
        print(f"[build] Building Oxigraph KG + SQLite FTS5 + dense CF matrix from {s.dataset_dir}...")
        kstore = KGStore(s.oxigraph_dir, s.kg_sqlite_path, s.cf_npz_path, s.kg_manifest_path)
        kstats = kstore.ensure_ready(s.dataset_dir, force_rebuild=force)
        kstore.close()
        print("[build] KG Store:", json.dumps(kstats, indent=2))


def run_setup(download_hf: bool = False, hf_model: str = "", force_build: bool = False) -> None:
    """One-command grader/machine bootstrap: models + pre-built offline indexes."""
    s = get_settings()
    print("[setup] Checking discovered paths:")
    print(f"  dataset_dir  : {s.dataset_dir} (graph.nt={'OK' if (s.dataset_dir / 'graph.nt').exists() else 'MISSING'})")
    print(f"  rag_docs_dir : {s.rag_docs_dir} (primary_doc.pdf={'OK' if (s.rag_docs_dir / 'primary_doc.pdf').exists() else 'MISSING'})")
    print(f"  cache_dir    : {s.cache_dir}")

    # 1. Build offline Legal KB (auto-downloads BAAI/bge-small-en-v1.5) & Oxigraph KG
    build_indexes(force=force_build, with_dense=True)

    # 2. Check available local LLM backend
    cli = LocalLLMClient(
        base_url=s.llm_base_url,
        api_key=s.llm_api_key,
        model=s.llm_model,
        backend="auto",
        mlx_model=s.mlx_llm_model,
        hf_model=(hf_model or s.hf_llm_model),
        hf_load_in_4bit=s.hf_load_in_4bit,
        ollama_base_url=s.ollama_base_url,
        ollama_model=s.ollama_model,
    )
    print(f"[setup] Deterministic LLM backend: {cli.describe()} ({cli.backend_info})")

    # 3. Optionally pre-download the deterministic 4-bit Instruct fallback model
    if download_hf:
        repo_name = cli.mlx_model if cli.active_backend == "mlx" else cli.hf_model
        print(f"[setup] Pre-downloading fallback model '{repo_name}' (one-time)...")
        local_dir = cli.download_fallback_model()
        print(f"[setup] Cached fallback model at: {local_dir}")
    elif cli.active_backend in ("mlx", "transformers"):
        print(
            f"[setup] Note: oMLX not running. On first query, '{cli.model}' ({cli.active_backend}) will "
            "auto-download (or run `python main.py --setup --download-hf` now)."
        )
    print("[setup] Ready! Run `python main.py --cli --trace` or `python main.py --speakeasy`.")


def run_speakeasy(
    agent: ConversationalAgent,
    host: str = "",
    username: str = "",
    password: str = "",
) -> None:
    s = agent.settings
    bot = SpeakeasyBot(
        agent=agent,
        host=host or s.speakeasy_host,
        username=username or s.speakeasy_username,
        password=password or s.speakeasy_password,
    )
    bot.listen()


def main() -> None:
    ap = argparse.ArgumentParser(description="ATAI HS26 Legal + Movie LangGraph Agent")
    ap.add_argument("--cli", action="store_true", help="Interactive multi-turn terminal chat.")
    ap.add_argument("--speakeasy", action="store_true", help="Connect to UZH Speakeasy server (reads SPEAKEASY_* env/.env).")
    ap.add_argument("--host", type=str, default="", help="Override Speakeasy host URL.")
    ap.add_argument("--username", type=str, default="", help="Override Speakeasy bot username.")
    ap.add_argument("--password", type=str, default="", help="Override Speakeasy bot password.")
    ap.add_argument("--ask", type=str, default=None, help="Answer a single message and exit.")
    ap.add_argument("--room", type=str, default="cli", help="Room/thread ID for checkpointed state.")
    ap.add_argument("--offline", action="store_true", help="Run without LLM calls (deterministic + extractive).")
    ap.add_argument(
        "--backend",
        choices=("auto", "openai", "mlx", "transformers", "ollama", "offline"),
        default=None,
        help="Deterministic local LLM backend (default: auto -> oMLX -> mlx 4-bit [Mac] -> transformers 4-bit NF4 [CUDA/Linux]).",
    )
    ap.add_argument("--hf-model", type=str, default="", help="Override fallback model ID (same as ATAI_MODEL env var).")
    ap.add_argument("--reasoning", choices=("off", "auto", "always"), default=None, help="Adaptive CoT mode for RAG (default: auto).")
    ap.add_argument("--routing", choices=("semantic", "fast"), default=None, help="Router mode: semantic (LLM-first) or fast (deterministic-first).")
    ap.add_argument("--no-tags", action="store_true", help="Disable [FACTUAL]/[REC.]/[RAG]/[GUARDRAILS] prefix tags.")
    ap.add_argument("--parallel-rag", action="store_true", help="Split RAG evidence extraction across 2 parallel LLM calls.")
    ap.add_argument("--trace", action="store_true", help="Print latency/token/citation telemetry per turn.")
    ap.add_argument("--health", action="store_true", help="Check active local LLM backend health and exit.")
    ap.add_argument("--setup", action="store_true", help="Bootstrap indexes & verify/download models on a fresh machine.")
    ap.add_argument("--download-hf", action="store_true", help="With --setup, pre-download HuggingFace open-weight LLM weights.")
    ap.add_argument("--visualize", action="store_true", help="Export compiled LangGraph Mermaid + PNG diagram and exit.")
    ap.add_argument("--build", action="store_true", help="Build offline Legal KB & Oxigraph KG stores.")
    ap.add_argument("--rag-only", action="store_true", help="With --build, rebuild only Legal KB.")
    ap.add_argument("--kg-only", action="store_true", help="With --build, rebuild only KG Store.")
    ap.add_argument("--force", action="store_true", help="With --build/--setup, force rebuild even if cache matches.")
    ap.add_argument("--no-dense", action="store_true", help="With --build, skip dense embeddings.")
    args, _ = ap.parse_known_args()

    if args.setup:
        run_setup(download_hf=args.download_hf, hf_model=args.hf_model, force_build=args.force)
        return

    if args.build:
        build_indexes(force=args.force, with_dense=not args.no_dense, rag_only=args.rag_only, kg_only=args.kg_only)
        return

    if args.visualize:
        from src.graph.visualize import generate_visualizations

        mmd, png = generate_visualizations()
        print(f"Saved: {mmd}\nSaved: {png}")
        return

    if args.health:
        s = get_settings()
        cli = LocalLLMClient(
            base_url=s.llm_base_url,
            api_key=s.llm_api_key,
            model=s.llm_model,
            timeout_s=s.llm_timeout_s,
            backend=(args.backend or s.llm_backend),
            mlx_model=s.mlx_llm_model,
            hf_model=(args.hf_model or s.hf_llm_model),
            hf_load_in_4bit=s.hf_load_in_4bit,
            ollama_base_url=s.ollama_base_url,
            ollama_model=s.ollama_model,
        )
        ok, models, info = cli.health_check()
        print(json.dumps({
            "ok": ok,
            "active_backend": cli.active_backend,
            "active_model": cli.model,
            "base_url": cli.base_url if cli.active_backend in ("openai", "ollama") else "in-process",
            "models": models,
            "info": info,
            "dataset_dir": str(s.dataset_dir),
            "rag_docs_dir": str(s.rag_docs_dir),
            "speakeasypy_installed": importlib.util.find_spec("speakeasypy") is not None,
            "speakeasy_configured": bool(s.speakeasy_username and s.speakeasy_password),
        }, indent=2))
        sys.exit(0 if ok else 1)

    backend_choice = "offline" if args.offline else args.backend
    agent = ConversationalAgent(
        enable_llm=not args.offline,
        enable_tags=not args.no_tags,
        reasoning_mode=args.reasoning,
        routing_mode=args.routing,
        llm_backend=backend_choice,
        hf_llm_model=args.hf_model or None,
        parallel_rag_extract=args.parallel_rag,
    )
    try:
        if args.ask is not None:
            res = agent.respond(args.ask, room_id=args.room)
            print(res.reply)
            if args.trace:
                print(json.dumps({
                    "route": res.route,
                    "routing_mode": res.routing_mode,
                    "backend": agent.llm.describe(),
                    "topic_action": res.topic_action,
                    "safety_labels": res.safety_labels,
                    "tier_used": res.tier_used,
                    "citations": res.citations,
                    "sparql": res.sparql,
                    "total_ms": res.total_ms,
                    "llm_ms": res.llm_ms,
                    "llm_calls": res.llm_calls,
                    "llm_retries": res.llm_retries,
                    "used_thinking": res.used_thinking,
                    "tokens": {"prompt": res.prompt_tokens, "completion": res.completion_tokens},
                    "node_timings_ms": res.node_timings_ms,
                    "verifier_notes": res.verifier_notes,
                    "startup_s": agent.startup_timings_s,
                }, indent=2))
            return

        # Match legacy `old/main.py`: bare `python main.py` launches Speakeasy if installed & configured, else CLI!
        s = agent.settings
        has_se_creds = bool((args.username or s.speakeasy_username) and (args.password or s.speakeasy_password))
        has_se_pkg = importlib.util.find_spec("speakeasypy") is not None
        if args.speakeasy or (not args.cli and has_se_creds and has_se_pkg):
            run_speakeasy(agent, host=args.host, username=args.username, password=args.password)
            return

        if not args.cli and not has_se_pkg:
            print("[info] `speakeasypy` not installed — launching interactive CLI (pass --speakeasy after installing).")
        elif not args.cli and not has_se_creds:
            print("[info] SPEAKEASY_USERNAME/PASSWORD not set in .env — launching interactive CLI.")

        mode_str = f"{agent.llm.describe()} | routing={agent.routing_mode} | reasoning={agent.reasoning_mode}"
        print(f"Agent ready in {agent.startup_timings_s['total_startup']:.2f}s ({mode_str}).")
        print("Commands: /clear (reset room), /trace (toggle telemetry), /quit")
        show_trace = args.trace
        while True:
            try:
                line = input("\nYOU> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.lower() in ("/quit", "/exit"):
                break
            if line.lower() in ("/clear", "/reset"):
                agent.reset_room(args.room)
                print("[room state cleared]")
                continue
            if line.lower() == "/trace":
                show_trace = not show_trace
                print(f"[trace={'on' if show_trace else 'off'}]")
                continue
            res = agent.respond(line, room_id=args.room)
            print(f"BOT> {res.reply}")
            if show_trace:
                print(
                    f"  [trace] route={res.route} topic={res.topic_action or '-'} routing={res.routing_mode} "
                    f"labels={res.safety_labels} tier={res.tier_used or '-'} "
                    f"total={res.total_ms:.1f}ms llm={res.llm_ms:.1f}ms({res.llm_calls}c/{res.llm_retries}r, "
                    f"{res.prompt_tokens}+{res.completion_tokens} tok, think={res.used_thinking}) action={res.action}"
                )
    finally:
        agent.close()


if __name__ == "__main__":
    main()
