"""Single unified entry point for the ATAI HS26 Legal + Movie LangGraph Agent.

Examples:
  Interactive CLI (live oMLX):      .venv/bin/python main.py --cli --trace
  Interactive CLI (always think):   .venv/bin/python main.py --cli --reasoning always
  Single question JSON trace:       .venv/bin/python main.py --ask "What is Article 51(2)?" --trace
  Check local oMLX server:          .venv/bin/python main.py --health
  Build all offline indexes:        .venv/bin/python main.py --build
  Export LangGraph visualization:   .venv/bin/python main.py --visualize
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


def build_indexes(force: bool = False, with_dense: bool = True, rag_only: bool = False, kg_only: bool = False) -> None:
    s = get_settings()
    if not kg_only:
        print("[build] Building Hierarchical Legal KB (SQLite FTS5 + float16 embeddings)...")
        lstore = LegalKBStore(s.legal_db_path, s.legal_emb_path, embedding_model_name=s.embedding_model)
        lstats = lstore.ensure_ready(s.rag_docs_dir, with_dense=with_dense, force_rebuild=force)
        lstore.close()
        print("[build] Legal KB:", json.dumps(lstats, indent=2))
    if not rag_only:
        print("[build] Building Oxigraph KG + SQLite FTS5 + dense CF matrix...")
        kstore = KGStore(s.oxigraph_dir, s.kg_sqlite_path, s.cf_npz_path, s.kg_manifest_path)
        kstats = kstore.ensure_ready(s.dataset_dir, force_rebuild=force)
        kstore.close()
        print("[build] KG Store:", json.dumps(kstats, indent=2))


def run_speakeasy(agent: ConversationalAgent) -> None:
    """Thin adapter for live Speakeasy deployment (reads SPEAKEASY_* env vars)."""
    from speakeasypy import Chatroom, EventType, Speakeasy, get_logger

    host = os.environ.get("SPEAKEASY_HOST", "https://speakeasy.ifi.uzh.ch")
    user = os.environ["SPEAKEASY_USERNAME"]
    pwd = os.environ["SPEAKEASY_PASSWORD"]
    logger = get_logger("atai_agent")

    def on_message(message: str, room: Chatroom):
        try:
            res = agent.respond(message, room_id=room.room_id)
            room.post_messages(res.reply)
            logger.info(f"[{res.route}] room={room.room_id} {res.total_ms:.0f}ms llm={res.llm_calls} think={res.used_thinking}")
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
    ap.add_argument("--offline", action="store_true", help="Run without calling oMLX (deterministic + extractive).")
    ap.add_argument("--reasoning", choices=("off", "auto", "always"), default=None, help="Adaptive CoT mode for RAG (default: auto).")
    ap.add_argument("--routing", choices=("semantic", "fast"), default=None, help="Router mode: semantic (DB-grounded LLM-first, default) or fast (deterministic-first).")
    ap.add_argument("--no-tags", action="store_true", help="Disable [FACTUAL]/[REC.]/[RAG]/[GUARDRAILS] prefix tags.")
    ap.add_argument("--parallel-rag", action="store_true", help="Split RAG evidence extraction across 2 parallel oMLX calls.")
    ap.add_argument("--trace", action="store_true", help="Print latency/token/citation telemetry per turn.")
    ap.add_argument("--health", action="store_true", help="Check local oMLX server health and exit.")
    ap.add_argument("--visualize", action="store_true", help="Export compiled LangGraph Mermaid + PNG diagram and exit.")
    ap.add_argument("--build", action="store_true", help="Build offline Legal KB & Oxigraph KG stores.")
    ap.add_argument("--rag-only", action="store_true", help="With --build, rebuild only Legal KB.")
    ap.add_argument("--kg-only", action="store_true", help="With --build, rebuild only KG Store.")
    ap.add_argument("--force", action="store_true", help="With --build, force rebuild even if cache matches.")
    ap.add_argument("--no-dense", action="store_true", help="With --build, skip dense embeddings.")
    ap.add_argument("--speakeasy", action="store_true", help="Connect to Speakeasy server (reads SPEAKEASY_* env vars).")
    args = ap.parse_args()

    if args.build:
        build_indexes(force=args.force, with_dense=not args.no_dense, rag_only=args.rag_only, kg_only=args.kg_only)
        return

    if args.visualize:
        from src.graph.visualize import generate_visualizations

        mmd, png = generate_visualizations()
        print(f"Saved: {mmd}\nSaved: {png}")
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
        reasoning_mode=args.reasoning,
        routing_mode=args.routing,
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

        if args.speakeasy:
            run_speakeasy(agent)
            return

        mode_str = "offline" if args.offline else f"live oMLX | routing={agent.routing_mode} | reasoning={agent.reasoning_mode}"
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
