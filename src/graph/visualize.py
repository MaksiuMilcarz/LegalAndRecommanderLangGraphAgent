"""Generate compiled Mermaid topology and annotated LangGraph execution PNG.

Outputs:
  - artifacts/langgraph_compiled.mmd       (exact compiled StateGraph via LangGraph API)
  - artifacts/langgraph_execution_flow.png (annotated high-res diagram showing fast
    deterministic paths vs. oMLX LLM paths, RAG 3-tier hierarchy, MemorySaver state,
    and measured latencies)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ..config import get_settings


def _box(ax, x, y, w, h, title, subtitle, fc, ec, title_color="#0f172a", lw=1.8, dashed=False):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        linestyle="--" if dashed else "-",
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=title_color, zorder=4)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.1, color="#334155", linespacing=1.25, zorder=4)


def _arrow(ax, p1, p2, label="", color="#475569", rad=0.0, ls="-", lx_off=0.0, ly_off=0.0, fs=6.6):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=5.5,head_width=3.4",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=1.35, linestyle=ls, zorder=2,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p1[0] + p2[0]) + lx_off
        my = 0.5 * (p1[1] + p2[1]) + ly_off
        ax.text(
            mx, my, label, ha="center", va="center", fontsize=fs, color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
            zorder=5,
        )


def render_execution_diagram(out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(15.5, 9.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    # Title banner
    ax.text(
        0.5, 0.962,
        "ATAI HS26 — LangGraph 1.2 DB-Grounded Semantic Router Flow",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.5, 0.932,
        "ROUTING_MODE=semantic (default) | fast   •   MemorySaver + Context Decay (rec_decay_turns=2)   •   oMLX Qwen3.5-9B-4Bit",
        ha="center", va="center", fontsize=8.8, color="#475569",
    )

    # Row 1: START -> pre_route -> unified_gate
    _box(ax, 0.03, 0.805, 0.13, 0.085, "START", "user_message\n+ room_id", "#e2e8f0", "#475569")
    _box(
        ax, 0.22, 0.778, 0.29, 0.125,
        "pre_route  (Invariants + DB Probe, <8 ms)",
        "Zero-FP exits: SPARQL • self_harm 143/144\n• gibberish • short small_talk • explicit prefix\nGathers DB hints: KG prefix/deleet + FTS5 RAG\n(fast/offline mode keeps hardened regex exits)",
        "#dcfce7", "#15803d",
    )
    _box(
        ax, 0.61, 0.778, 0.34, 0.125,
        "unified_gate  (Semantic Router, ~0.6–1.2 s)",
        "Default for ALL non-invariant turns (semantic mode)\n• Sees session memory + turns_since_rec + DB hints\n• Flat GateDecision (+ topic_action: continue|new|reset)\n• Fail-closed merge w/ rule labels (cannot drop flags!)",
        "#ede9fe", "#6d28d9",
    )

    # Checkpointer box (top left)
    _box(
        ax, 0.025, 0.648, 0.145, 0.105,
        "MemorySaver",
        "Per room_id:\nrec_state, last_route,\nlast_rag_q, turn_count,\nturns_since_rec / rag",
        "#fef9c3", "#a16207", dashed=True,
    )

    # Row 2: Four Specialist Nodes
    # 1. guardrails
    _box(
        ax, 0.03, 0.43, 0.19, 0.145,
        "guardrails  (<1 ms)",
        "100% Template-Only\n(Uncensored LLM NEVER\ngenerates refused text!)\n• self_harm → 143 / 144\n• multi-label refusals",
        "#fee2e2", "#b91c1c",
    )
    # 2. factual
    _box(
        ax, 0.25, 0.43, 0.19, 0.145,
        "factual  (p50 0.6 ms)",
        "Stage 1 & 2 SPARQL 1.1\n• Auto-PREFIX shorthand\n• Filter & superlative Qs\n• Qwen3.5 parse fallback\n• Rust pyoxigraph store",
        "#ccfbf1", "#0f766e",
    )
    # 3. recommender
    _box(
        ax, 0.47, 0.43, 0.20, 0.145,
        "recommender  (p50 6.7 ms)",
        "Stage 4 Multi-Turn Rec\n• 1-seed family & deleet\n• Genre swap (no stack!)\n• topic_action + decay\n• Dense 12,388×100 CF",
        "#d1fae5", "#047857",
    )

    # 4. RAG Hierarchical Subgraph container
    rag_bg = FancyBboxPatch(
        (0.70, 0.205), 0.275, 0.485,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor="#eff6ff", edgecolor="#1d4ed8", linewidth=2.0, linestyle="--", zorder=1,
    )
    ax.add_patch(rag_bg)
    ax.text(0.8375, 0.668, "rag  (Hierarchical 3-Tier Subgraph)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1e3a8a", zorder=4)

    _box(ax, 0.72, 0.568, 0.235, 0.068, "Tier 1: EU AI Act (Primary)", "113 Arts • 180 Recitals • 13 Annexes\nFTS5 BM25 + bge-small + exact cite", "#dbeafe", "#2563eb", lw=1.4)
    _box(ax, 0.72, 0.456, 0.235, 0.068, "Tier 2: Magnifica Humanitas", "Fallback ONLY if absent in Tier 1\n245 sequential paragraphs (1..245)", "#dbeafe", "#2563eb", lw=1.4)
    _box(ax, 0.72, 0.344, 0.235, 0.068, "Tier 3: Course Script", "Complementary (text only, 488 pg)\n100 native PDF TOC bookmarks", "#e0f2fe", "#0284c7", lw=1.4)
    _box(ax, 0.72, 0.224, 0.235, 0.078, "Qwen3.5 Extractor + Verifier", "Adaptive CoT (off | auto | always)\nFlat JSON • Quote-aligned cite check\nPreserves 10^25, EUR, % verbatim", "#ede9fe", "#6d28d9", lw=1.5)

    # Local offline stores row (tucked cleanly under specialist nodes, zero crossing arrows!)
    _box(ax, 0.25, 0.275, 0.19, 0.088, "pyoxigraph Store", "2.41M N-Triples (RocksDB)\nWarm load: 0.34 s", "#f1f5f9", "#64748b", lw=1.2, dashed=True)
    _box(ax, 0.47, 0.275, 0.20, 0.088, "Movie KB + CF + FTS5", "13,062 films • prior=1.397\nP1476 alt titles + 1.1 MB CF", "#f1f5f9", "#64748b", lw=1.2, dashed=True)
    _box(ax, 0.03, 0.275, 0.19, 0.088, "Template Refusal Bank", "Zero LLM calls on refusal\nCrisis lines • Dual-domain text", "#fff1f2", "#be123c", lw=1.1, dashed=True)
    ax.text(0.8375, 0.208, "Backed by legal_kb.sqlite (9.4 MB) + fp16 emb (1.48 MB, 2,175 leaves)", ha="center", va="center", fontsize=6.1, color="#1e40af", style="italic", zorder=5)

    # Row 3: format -> END
    _box(
        ax, 0.25, 0.075, 0.42, 0.095,
        "format  (<0.2 ms)",
        "Applies unified tag: [FACTUAL] | [REC.] | [RAG] | [GUARDRAILS]\nAppends refusal suffix for mixed safe+refused turns • Logs latency/token trace",
        "#e0e7ff", "#3730a3",
    )
    _box(ax, 0.77, 0.08, 0.14, 0.085, "END", "AgentResponse\n+ full trace", "#e2e8f0", "#475569")

    # Arrows: Top
    _arrow(ax, (0.16, 0.847), (0.22, 0.847), color="#334155")
    _arrow(ax, (0.51, 0.842), (0.61, 0.842), label="default (semantic)\n+ DB hints", color="#6d28d9", ly_off=0.030)

    # MemorySaver link
    _arrow(ax, (0.105, 0.753), (0.25, 0.778), color="#a16207", ls=":", label="load/decay", ly_off=-0.017, fs=6.1)

    # Invariant + fast-mode deterministic routes from pre_route
    _arrow(ax, (0.27, 0.778), (0.145, 0.575), label="self_harm / gib /\nshort small_talk", color="#b91c1c", rad=0.05, lx_off=0.030, ly_off=-0.015)
    _arrow(ax, (0.34, 0.778), (0.345, 0.575), label="SPARQL / prefix\n(fast: factual)", color="#0f766e")
    _arrow(ax, (0.41, 0.778), (0.55, 0.575), label="fast mode:\nclear rec", color="#047857", rad=-0.05, ls=":")
    _arrow(ax, (0.47, 0.778), (0.76, 0.69), label="fast mode:\nclear RAG", color="#1d4ed8", rad=-0.08, ls=":", ly_off=0.015)

    # Semantic Router primary routes from unified_gate
    _arrow(ax, (0.66, 0.778), (0.20, 0.575), color="#6d28d9", ls="-", rad=0.14)
    _arrow(ax, (0.71, 0.778), (0.40, 0.575), color="#6d28d9", ls="-", rad=0.06)
    _arrow(ax, (0.76, 0.778), (0.61, 0.575), label="topic_action", color="#6d28d9", ls="-", rad=0.02, lx_off=-0.038, ly_off=-0.032)
    _arrow(ax, (0.835, 0.778), (0.835, 0.69), label="RAG / mixed", color="#6d28d9", ls="-", lx_off=0.048)

    # Inside RAG cascade
    _arrow(ax, (0.837, 0.568), (0.837, 0.524), label="if absent", color="#1d4ed8", lx_off=0.042, fs=6.0)
    _arrow(ax, (0.837, 0.456), (0.837, 0.412), label="if absent", color="#0284c7", lx_off=0.042, fs=6.0)
    _arrow(ax, (0.837, 0.344), (0.837, 0.302), color="#6d28d9")

    # Store links (short direct vertical hops)
    _arrow(ax, (0.125, 0.43), (0.125, 0.363), color="#be123c", ls=":")
    _arrow(ax, (0.345, 0.43), (0.345, 0.363), color="#64748b", ls=":")
    _arrow(ax, (0.57, 0.43), (0.57, 0.363), color="#64748b", ls=":")

    # Clean output arrows to format -> END (routing cleanly from bottom of each stack)
    _arrow(ax, (0.125, 0.275), (0.29, 0.17), color="#b91c1c", rad=0.10)
    _arrow(ax, (0.345, 0.275), (0.40, 0.17), color="#0f766e")
    _arrow(ax, (0.57, 0.275), (0.52, 0.17), color="#047857")
    _arrow(ax, (0.72, 0.245), (0.62, 0.17), color="#1d4ed8", rad=-0.05)
    _arrow(ax, (0.67, 0.122), (0.77, 0.122), color="#334155")

    # Legend
    legend_items = [
        mpatches.Patch(facecolor="#dcfce7", edgecolor="#15803d", label="Deterministic Fast Path (0 LLM calls, <5 ms)"),
        mpatches.Patch(facecolor="#ede9fe", edgecolor="#6d28d9", label="Local oMLX LLM Node (Qwen3.5-9B-4Bit, flat JSON)"),
        mpatches.Patch(facecolor="#dbeafe", edgecolor="#2563eb", label="Hybrid Legal RAG Store (FTS5 BM25 + bge-small-en-v1.5)"),
        mpatches.Patch(facecolor="#fee2e2", edgecolor="#b91c1c", label="Fail-Closed Template-Only Guardrails"),
        mpatches.Patch(facecolor="#f1f5f9", edgecolor="#64748b", linestyle="--", label="Pre-Built Memory-Mapped Local Indexes (<1 GB RSS)"),
    ]
    ax.legend(handles=legend_items, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=3, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_png, dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_visualizations(agent=None) -> tuple[Path, Path]:
    settings = get_settings()
    out_mmd = settings.artifacts_dir / "langgraph_compiled.mmd"
    out_png = settings.artifacts_dir / "langgraph_execution_flow.png"
    out_mmd.parent.mkdir(parents=True, exist_ok=True)

    own_agent = False
    if agent is None:
        from .agent import ConversationalAgent

        agent = ConversationalAgent(enable_llm=False, load_dense_rag=False)
        own_agent = True
    try:
        mermaid = agent.get_mermaid()
        out_mmd.write_text(mermaid, encoding="utf-8")
    finally:
        if own_agent:
            agent.close()

    render_execution_diagram(out_png)
    return out_mmd, out_png


if __name__ == "__main__":
    mmd, png = generate_visualizations()
    print(f"Saved compiled Mermaid: {mmd}")
    print(f"Saved execution PNG   : {png}")
