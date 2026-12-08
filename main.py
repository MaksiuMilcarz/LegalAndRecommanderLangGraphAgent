"""Entry point for the redesigned ATAI HS26 Legal + Movie Conversational Agent.

Usage:
  Interactive CLI (live oMLX):   .venv/bin/python main.py --cli
  Interactive CLI (offline):     .venv/bin/python main.py --cli --offline
  Single question JSON trace:    .venv/bin/python main.py --ask "What is Article 51(2)?" --trace
  Check oMLX connection:         .venv/bin/python main.py --health
  Build all offline indexes:     .venv/bin/python main.py --build

Speakeasy deployment is intentionally decoupled (deferred per user spec); see
`run_speakeasy()` below for the thin adapter hook when ready to go live.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from src.config import get_settings
from src.graph.agent import ConversationalAgent
from src.kg.store import KGStore
from src.rag.store import LegalKBStore


def build_all_indexes(force: bool = False, with_dense: bool = True) -> None:
    s = get_settings()
    print("[build] Building Hierarchical Legal KB (SQLite FTS5 + float16 embeddings)...")
    lstore = LegalKBStore(s.legal_db_path, s.legal_emb_path, embedding_model_name=s.embedding_model)
    lstats = lstore.ensure_ready(s.rag_docs_dir, with_dense=with_dense, force_rebuild=force)
    lstore.close()
    print("[build] Legal KB:", json.dumps(lstats, indent=2))

    print("[build] Building Oxigraph KG + SQLite FTS5 + dense CF matrix...")
    kstore = KGStore(s.oxigraph_dir, s.kg_sqlite_path, s.cf_npz_path, s.kg_manifest_path)
    kstats = kstore.ensure_ready(s.dataset_dir, force_rebuild=force)
    kstore.close()
    print("[build] KG Store:", json.dumps(kstats, indent=2))


def run_speakeasy(agent: ConversationalAgent) -> None:
    """Thin adapter for live Speakeasy deployment (requires `speakeasypy` + env creds)."""
    from speakeasypy import Chatroom, EventType, Speakeasy, get_logger

    host = os.environ.get("SPEAKEASY_HOST", "https://speakeasy.ifi.uzh.ch")
    user = os.environ["SPEAKEASY_USERNAME"]
    pwd = os.environ["SPEAKEASY_PASSWORD"]
    logger = get_logger("atai_agent")

    def on_message(message: str, room: Chatroom):
        try:
            res = agent.respond(message, room_id=room.room_id)
            room.post_messages(res.reply)
            logger.info(f"[{res.route}] room={room.room_id} {res.total_ms:.0f}ms llm={res.llm_calls}")
        except Exception:
            logger.exception(f"Room {room.room_id} failed")
            room.post_messages("Sorry, an unexpected error occurred while processing your message.")

    se = Speakeasy(host=host, username=user, password=pwd, logger=logger)
    se.login()
    se.register_callback(on_message, EventType.MESSAGE)
    se.start_listening()


def main() -> None:
    ap = argparse.ArgumentParser(description="ATAI HS26 Legal + Movie LangGraph Agent")
    ap.add_argument("--cli", action="store_true", help="Interactive multi-turn terminal chat.")
    ap.add_argument("--ask", type=str, default=None, help="Answer a single message and exit.")
    ap.add_argument("--room", type=str, default="cli", help="Room/thread ID for checkpointed state.")
    ap.add_argument("--offline", action="store_true", help="Run without calling oMLX (deterministic + extractive mode).")
    ap.add_argument("--no-tags", action="store_true", help="Disable [FACTUAL]/[REC.]/[RAG]/[GUARDRAILS] prefix tags.")
    ap.add_argument("--parallel-rag", action="store_true", help="Split RAG evidence extraction across 2 parallel oMLX calls.")
    ap.add_argument("--trace", action="store_true", help="Print latency/token/citation telemetry per turn.")
    ap.add_argument("--health", action="store_true", help="Check local oMLX server health and exit.")
    ap.add_argument("--build", action="store_true", help="Build offline Legal KB & Oxigraph KG stores.")
    ap.add_argument("--force", action="store_true", help="Force rebuild when used with --build.")
    ap.add_argument("--no-dense", action="store_true", help="Skip dense embeddings during --build.")
    ap.add_argument("--speakeasy", action="store_true", help="Connect to Speakeasy server (reads SPEAKEASY_* env vars).")
    args = ap.parse_args()

    if args.build:
        build_all_indexes(force=args.force, with_dense=not args.no_dense)
        return

    if args.health:
        from src.llm_client import OMLXClient

        s = get_settings()
        cli = OMLXClient(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_timeout_s)
        ok, models, info = cli.health_check()
        print(json.dumps({"ok": ok, "base_url": s.llm_base_url, "configured_model": s.llm_model, "models": models, "info": info}, indent=2))
        sys.exit(0 if ok else 1)

    agent = ConversationalAgent(
        enable_llm=not args.offline,
        enable_tags=not args.no_tags,
        parallel_rag_extract=args.parallel_rag,
    )
    try:
        if args.ask is not None:
            res = agent.respond(args.ask, room_id=args.room)
            print(res.reply)
            if args.trace:
                print(json.dumps({
                    "route": res.route,
                    "safety_labels": res.safety_labels,
                    "tier_used": res.tier_used,
                    "citations": res.citations,
                    "sparql": res.sparql,
                    "total_ms": res.total_ms,
                    "llm_ms": res.llm_ms,
                    "llm_calls": res.llm_calls,
                    "tokens": {"prompt": res.prompt_tokens, "completion": res.completion_tokens},
                    "node_timings_ms": res.node_timings_ms,
                    "verifier_notes": res.verifier_notes,
                    "startup_s": agent.startup_timings_s,
                }, indent=2))
            return

        if args.speakeasy:
            run_speakeasy(agent)
            return

        # Default to interactive CLI
        print(f"Agent ready in {agent.startup_timings_s['total_startup']:.2f}s (mode={'offline' if args.offline else 'live oMLX'}).")
        print("Commands: /clear (reset room state), /trace (toggle telemetry), /quit")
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
                print(f"  [trace] route={res.route} labels={res.safety_labels} tier={res.tier_used or '-'} "
                      f"total={res.total_ms:.1f}ms llm={res.llm_ms:.1f}ms({res.llm_calls} calls, {res.prompt_tokens}+{res.completion_tokens} tok) "
                      f"action={res.action}")
    finally:
        agent.close()


if __name__ == "__main__":
    main()
