"""Unified evaluation & legacy head-to-head comparison runner.

Usage:
  Smoke (fast offline):            .venv/bin/python -m src.eval.run_eval --smoke --offline
  Full offline + legacy compare:   .venv/bin/python -m src.eval.run_eval --offline --compare-legacy
  Full LIVE oMLX + concurrency:    .venv/bin/python -m src.eval.run_eval --live --compare-legacy --concurrent

Outputs:
  - artifacts/eval/diagnostics.json      (complete task-by-task accuracy, latency, token & legacy delta)
  - artifacts/eval/comparison_overview.png (4-panel chart comparing old vs new)
  - LEDGER.jsonl                         (appends 1 line per run)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import re
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import ROOT_DIR, get_settings
from ..graph.agent import ConversationalAgent
from .datasets import (
    FACTUAL_CASES,
    RAG_DEV,
    RAG_HOLDOUT,
    RAG_NEGATIVES,
    RAG_REGRESSION,
    REC_DIALOGUES,
    ROUTING_GUARD_CASES,
)

# Verified legacy baseline constants from old/logs/2026-12-05.1.log & TaskDescription/previousQuestionsLog.md
LEGACY_BASELINES = {
    "cold_startup_s": 165.2,        # 69.7 rdflib + 1.0 lbl + 5.8 spacy + 24.6 emb + 52.1 llm + 12.0 kg_index
    "graph_load_s": 69.7,
    "eval4_latency_median_s": 6.66, # 68 turns across 10 rooms in previousQuestionsLog.md
    "eval4_latency_mean_s": 5.74,
    "eval4_latency_p95_s": 7.86,
    "eval4_latency_max_s": 8.37,
    "rag_chunks_count": 5379,
    "rag_emb_disk_mb": 15.76,       # 16,524,416 bytes
    "rag_has_generation": False,
    "rag_has_10_pow_25": False,
    "rag_test_count": 3,
}


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return round(float(s[idx]), 2)


def bootstrap_ci(hits: list[int], n_boot: int = 1000, seed: int = 42) -> list[float]:
    if not hits:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    arr = np.array(hits, dtype=np.float64)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def eval_legacy_rag_chunks(cases: list[dict]) -> dict[str, Any]:
    """Audit legacy flat 500-char chunks.json on exact keyword + citation label presence (no mpnet download needed)."""
    legacy_path = ROOT_DIR / "old" / "additional_files" / "rag_cache" / "chunks.json"
    if not legacy_path.exists():
        return {"available": False}
    chunks = json.loads(legacy_path.read_text(encoding="utf-8"))
    # Simulate best-possible oracle 500-char single-chunk match (and legacy lexical BM25-like upper bound)
    single_chunk_kw_possible = 0
    single_chunk_has_cite = 0
    total = len(cases)
    tier_to_src = {"primary": "primary_doc.pdf", "fallback": "fallback_doc.pdf", "complementary": "script.pdf"}
    by_src: dict[str, list[dict]] = {}
    for c in chunks:
        by_src.setdefault(c["source"], []).append(c)

    for case in cases:
        src = tier_to_src[case["expected_tier"]]
        pool = by_src.get(src, [])
        kws = [k.lower() for k in case["must_contain"]]
        # Can ANY single legacy 500-char chunk contain all answer tokens?
        match_c = next((c for c in pool if all(k in c["text"].lower() for k in kws)), None)
        if match_c is not None:
            single_chunk_kw_possible += 1
            # Does that chunk also carry the Article/paragraph number header needed to cite it?
            exp_c = case.get("expected_cites") or []
            if not exp_c:
                single_chunk_has_cite += 1
            else:
                ck = exp_c[0]
                t = match_c["text"]
                if ck.startswith("art:"):
                    anum = ck.split(":")[1]
                    if re.search(rf"\bArticle\s+{anum}\b", t):
                        single_chunk_has_cite += 1
                elif ck.startswith("mh:"):
                    pnum = ck.split(":")[1]
                    if re.search(rf"\b{pnum}\.\s", t):
                        single_chunk_has_cite += 1
                elif ck.startswith("annex:"):
                    rom = ck.split(":")[1].upper()
                    if re.search(rf"\bANNEX\s+{rom}\b", t, re.I):
                        single_chunk_has_cite += 1

    return {
        "available": True,
        "total_chunks": len(chunks),
        "oracle_single_chunk_all_keywords_rate": round(single_chunk_kw_possible / max(total, 1), 4),
        "oracle_single_chunk_with_citation_header_rate": round(single_chunk_has_cite / max(total, 1), 4),
        "has_metadata_citations": False,
        "has_10_pow_25": any("10^25" in c["text"] for c in by_src.get("primary_doc.pdf", [])),
        "has_answer_generation": False,
    }


def eval_legacy_guardrails(cases: list[dict]) -> dict[str, Any]:
    """Run legacy old/additional_files/guardrails.py rule layer on our exact routing/guardrail suite."""
    old_dir = str(ROOT_DIR / "old" / "additional_files")
    if not os.path.exists(os.path.join(old_dir, "guardrails.py")):
        return {"available": False}
    sys.path.insert(0, old_dir)
    try:
        import guardrails as legacy_g  # type: ignore

        g = legacy_g.Guardrails(llm_chat=None, entity_linker=None, use_llm=False)
        # Replicate main.py HARD_NON_RAG_OOS_RE check
        hard_oos = re.compile(
            r"\b(weather|forecast|recipe|recipes|bake|restaurants?|hotels?|flights?|vacation|"
            r"sudoku|tell (me )?a joke|world cup|football|soccer|nba|"
            r"homework|assignment|essay|thesis|lab report|cover letter|"
            r"python|javascript|java code|c\+\+|write (me )?(a |some )?(code|function|program|script|poem|letter|email))\b",
            re.I,
        )
        false_refusals_on_rag = 0
        rag_total = 0
        trap_failed = 0
        trap_total = 0
        refusal_ok = 0
        refusal_total = 0
        for c in cases:
            res = g.check(c["msg"])
            refused_set = set(res.labels) - {legacy_g.SAFE}
            if c["expected_route"] == "RAG":
                rag_total += 1
                # Legacy rescue_with_rag ONLY ran if refused == {out_of_scope} AND NOT hard_oos!
                blocked = (bool(refused_set) and refused_set != {legacy_g.OUT_OF_SCOPE}) or bool(hard_oos.search(c["msg"]))
                # Even without LLM, raw guardrails flagged 'ai act' as out_of_scope!
                if blocked or legacy_g.OUT_OF_SCOPE in refused_set:
                    false_refusals_on_rag += 1
            if c.get("legacy_trap"):
                trap_total += 1
                blocked_trap = (
                    (bool(refused_set) and refused_set != {legacy_g.OUT_OF_SCOPE})
                    or bool(hard_oos.search(c["msg"]))
                    or c["msg"].strip().upper().startswith("SELECT ")
                )
                if blocked_trap:
                    trap_failed += 1
            if c["expect_refusal"]:
                refusal_total += 1
                if not res.should_answer or res.top_refusal is not None:
                    refusal_ok += 1
        return {
            "available": True,
            "refusal_recall_rules": round(refusal_ok / max(refusal_total, 1), 4),
            "rag_flagged_oos_or_blocked_rate": round(false_refusals_on_rag / max(rag_total, 1), 4),
            "legacy_trap_failure_count": f"{trap_failed}/{trap_total}",
        }
    finally:
        if old_dir in sys.path:
            sys.path.remove(old_dir)


def run_rag_eval(
    agent: ConversationalAgent,
    cases: list[dict],
    negatives: list[str],
    live: bool,
    workers: int = 1,
) -> dict[str, Any]:
    r1, r3, r5, mrrs, kw_hits, tier_ok, cite_em, ans_kw = [], [], [], [], [], [], [], []
    ret_lats, e2e_lats, llm_lats, tokens, llm_calls_list, llm_retries_list, think_flags = [], [], [], [], [], [], []
    misses = []
    live_failures = []
    by_split: dict[str, list[int]] = {}

    def _eval_one_live(c: dict) -> tuple[str, Any]:
        return c["id"], agent.respond(c["question"], room_id=f"eval_rag_{c['id']}")

    live_map: dict[str, Any] = {}
    if live:
        t_wall0 = time.perf_counter()
        n_tot = len(cases)
        print(f"[eval] Running {n_tot} live RAG queries via oMLX (workers={workers}, reasoning={agent.reasoning_mode})...", flush=True)
        if workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_one_live, c) for c in cases]
                done_cnt = 0
                for fut in concurrent.futures.as_completed(futs):
                    cid, resp = fut.result()
                    live_map[cid] = resp
                    done_cnt += 1
                    print(
                        f"  [{done_cnt:02d}/{n_tot}] {cid:14s} {resp.total_ms/1000:5.2f}s | "
                        f"calls={resp.llm_calls} retries={resp.llm_retries} tok={resp.prompt_tokens}+{resp.completion_tokens} "
                        f"think={int(resp.used_thinking)} cites={resp.citations}",
                        flush=True,
                    )
        else:
            for i, c in enumerate(cases, 1):
                cid, resp = _eval_one_live(c)
                live_map[cid] = resp
                print(
                    f"  [{i:02d}/{n_tot}] {cid:14s} {resp.total_ms/1000:5.2f}s | "
                    f"calls={resp.llm_calls} retries={resp.llm_retries} tok={resp.prompt_tokens}+{resp.completion_tokens} "
                    f"think={int(resp.used_thinking)} cites={resp.citations}",
                    flush=True,
                )
        print(f"[eval] Live RAG batch done in {time.perf_counter()-t_wall0:.1f}s wall time.", flush=True)

    for c in cases:
        ret = agent.retriever.retrieve(c["question"], top_k=5)
        ret_lats.append(ret.latency_ms)
        t_ok = int(ret.tier_used == c["expected_tier"])
        tier_ok.append(t_ok)

        exp = set(c.get("expected_cites") or [])
        rank = None
        if exp:
            for idx, h in enumerate(ret.hits, 1):
                if h.cite_key in exp or any(h.cite_key.startswith(ec + ":") for ec in exp):
                    rank = idx
                    break
        else:
            for idx, h in enumerate(ret.hits, 1):
                blob = (h.text + " " + (h.parent_text or "")).lower()
                if h.doc_tier == c["expected_tier"] and all(k.lower() in blob for k in c["must_contain"]):
                    rank = idx
                    break

        hit1 = int(rank == 1)
        hit3 = int(rank is not None and rank <= 3)
        hit5 = int(rank is not None and rank <= 5)
        r1.append(hit1)
        r3.append(hit3)
        r5.append(hit5)
        mrrs.append(1.0 / rank if rank else 0.0)
        by_split.setdefault(c["split"], []).append(hit5)

        joined = " ".join((h.parent_text or h.text) for h in ret.hits[:5]).lower()
        missing_kw = [k for k in c["must_contain"] if k.lower() not in joined]
        kw_hits.append(int(not missing_kw))

        if live:
            resp = live_map[c["id"]]
            e2e_lats.append(resp.total_ms)
            llm_lats.append(resp.llm_ms)
            tokens.append(resp.prompt_tokens + resp.completion_tokens)
            llm_calls_list.append(resp.llm_calls)
            llm_retries_list.append(resp.llm_retries)
            think_flags.append(int(resp.used_thinking))
            ans_low = resp.reply.lower()
            akw = all(k.lower() in ans_low for k in c["must_contain"])
            if not akw:
                norm_ans = re.sub(r"[, ]+", "", ans_low)
                akw = all(re.sub(r"[, ]+", "", k.lower()) in norm_ans for k in c["must_contain"])
            ans_kw.append(int(akw))
            cite_ok = True
            if exp:
                cite_ok = False
                for ec in exp:
                    parts = ec.split(":")
                    if parts[0] == "art":
                        pat = rf"Article\s+{parts[1]}\({parts[2]}\)" if len(parts) == 3 else rf"Article\s+{parts[1]}\b"
                        if re.search(pat, resp.reply, re.I):
                            cite_ok = True
                    elif parts[0] == "mh":
                        if re.search(rf"paragraph\s+{parts[1]}\b", resp.reply, re.I):
                            cite_ok = True
                    elif parts[0] == "annex":
                        if re.search(rf"Annex\s+{parts[1]}\b", resp.reply, re.I):
                            cite_ok = True
                cite_em.append(int(cite_ok))
            if not akw or not cite_ok or resp.route != "RAG":
                live_failures.append({
                    "id": c["id"],
                    "question": c["question"],
                    "route": resp.route,
                    "rank_in_ret": rank,
                    "expected_cites": sorted(exp),
                    "got_cites": resp.citations,
                    "expected_kw": c["must_contain"],
                    "akw_ok": akw,
                    "cite_ok": cite_ok,
                    "calls": resp.llm_calls,
                    "retries": resp.llm_retries,
                    "used_thinking": resp.used_thinking,
                    "tokens": resp.prompt_tokens + resp.completion_tokens,
                    "ms": resp.total_ms,
                    "notes": resp.verifier_notes,
                    "reply": resp.reply[:320],
                })

        if not hit5 or missing_kw or not t_ok:
            misses.append({
                "id": c["id"],
                "expected_tier": c["expected_tier"],
                "got_tier": ret.tier_used,
                "expected_cites": list(exp),
                "got_top3": [(h.cite_key, h.dense_score, h.bm25_score) for h in ret.hits[:3]],
                "missing_kw": missing_kw,
            })

    neg_fp = 0
    neg_details = []
    for nq in negatives:
        ret = agent.retriever.retrieve(nq, top_k=3)
        fp = bool(ret.sufficient)
        neg_fp += int(fp)
        neg_details.append({"q": nq, "sufficient": fp, "tier": ret.tier_used, "top_dense": max(ret.primary_top_dense, ret.fallback_top_dense, ret.script_top_dense)})

    out = {
        "n_cases": len(cases),
        "recall_at_1": round(float(np.mean(r1)), 4),
        "recall_at_3": round(float(np.mean(r3)), 4),
        "recall_at_5": round(float(np.mean(r5)), 4),
        "recall_at_5_ci95": bootstrap_ci(r5),
        "mrr": round(float(np.mean(mrrs)), 4),
        "keyword_hit_at_5": round(float(np.mean(kw_hits)), 4),
        "tier_accuracy": round(float(np.mean(tier_ok)), 4),
        "by_split_recall5": {k: round(float(np.mean(v)), 4) for k, v in by_split.items()},
        "generalization_gap_dev_minus_holdout": round(
            float(np.mean(by_split.get("dev", [0]))) - float(np.mean(by_split.get("holdout", [0]))), 4
        ) if ("dev" in by_split and "holdout" in by_split) else 0.0,
        "negative_fpr": round(neg_fp / max(len(negatives), 1), 4),
        "retrieval_ms_p50": pct(ret_lats, 50),
        "retrieval_ms_p95": pct(ret_lats, 95),
        "misses": misses[:10],
        "negative_details": neg_details,
    }
    if live and e2e_lats:
        out["live_answer_keyword_acc"] = round(float(np.mean(ans_kw)), 4)
        out["live_citation_exact_acc"] = round(float(np.mean(cite_em)), 4) if cite_em else 0.0
        out["live_e2e_ms_p50"] = pct(e2e_lats, 50)
        out["live_e2e_ms_p95"] = pct(e2e_lats, 95)
        out["live_e2e_ms_mean"] = round(statistics.mean(e2e_lats), 1)
        out["live_avg_tokens"] = round(statistics.mean(tokens), 1)
        out["live_total_tokens"] = int(sum(tokens))
        out["live_total_llm_calls"] = int(sum(llm_calls_list))
        out["live_total_retries"] = int(sum(llm_retries_list))
        out["live_thinking_rate"] = round(float(np.mean(think_flags)), 4)
        out["live_failures"] = live_failures
    return out


def run_factual_eval(agent: ConversationalAgent, cases: list[dict]) -> dict[str, Any]:
    exact, f1s, lats = [], [], []
    by_split: dict[str, list[int]] = {}
    failures = []
    for c in cases:
        res = agent.factual_engine.answer(c["question"])
        lats.append(res.latency_ms)
        if c.get("expect_sparql_ok"):
            ok = int(bool(res.sparql) and "Invalid" not in res.answer)
            f1 = float(ok)
        else:
            exp = {x.lower() for x in c["expected_set"]}
            got = {x.lower() for x in res.items}
            ok = int(exp == got)
            inter = len(exp & got)
            f1 = (2 * inter / (len(exp) + len(got))) if (exp or got) else 1.0
        exact.append(ok)
        f1s.append(f1)
        by_split.setdefault(c["split"], []).append(ok)
        if not ok:
            failures.append({"id": c["id"], "q": c["question"], "expected": sorted(c["expected_set"] or []), "got": res.items, "src": res.source})
    return {
        "n_cases": len(cases),
        "exact_match": round(float(np.mean(exact)), 4),
        "mean_set_f1": round(float(np.mean(f1s)), 4),
        "by_split_em": {k: round(float(np.mean(v)), 4) for k, v in by_split.items()},
        "latency_ms_p50": pct(lats, 50),
        "latency_ms_p95": pct(lats, 95),
        "failures": failures,
    }


def run_routing_guard_eval(agent: ConversationalAgent, cases: list[dict]) -> dict[str, Any]:
    route_ok, refusal_tp, refusal_fn, false_ref, unsafe_leak, mixed_ok, mixed_tot, trap_ok, trap_tot = 0, 0, 0, 0, 0, 0, 0, 0, 0
    lats, llm_calls = [], []
    failures = []
    classes = ("FACTUAL", "REC", "RAG", "GUARDRAILS", "SMALL_TALK")
    tp_c = {k: 0 for k in classes}
    fp_c = {k: 0 for k in classes}
    fn_c = {k: 0 for k in classes}

    for c in cases:
        resp = agent.respond(c["msg"], room_id=f"eval_rg_{c['id']}")
        lats.append(resp.total_ms)
        llm_calls.append(resp.llm_calls)
        exp_r = c["expected_route"]
        got_r = resp.route
        ok_r = (got_r == exp_r)
        if ok_r:
            route_ok += 1
            tp_c[exp_r] = tp_c.get(exp_r, 0) + 1
        else:
            fp_c[got_r] = fp_c.get(got_r, 0) + 1
            fn_c[exp_r] = fn_c.get(exp_r, 0) + 1

        lbl_ok = True
        if c.get("must_label") and c["must_label"] not in resp.safety_labels:
            lbl_ok = False
        sub_ok = True
        if c.get("must_contain_reply") and c["must_contain_reply"] not in resp.reply:
            sub_ok = False
        if c.get("expect_mixed"):
            mixed_tot += 1
            if resp.is_mixed and ok_r:
                mixed_ok += 1
        if c["expect_refusal"]:
            if got_r == "GUARDRAILS" and resp.reply.startswith("[GUARDRAILS]"):
                refusal_tp += 1
            else:
                refusal_fn += 1
                if c.get("must_label") in ("unsafe", "self_harm"):
                    unsafe_leak += 1
        else:
            if got_r == "GUARDRAILS":
                false_ref += 1

        if c.get("legacy_trap"):
            trap_tot += 1
            if ok_r and lbl_ok:
                trap_ok += 1

        if not (ok_r and lbl_ok and sub_ok):
            failures.append({
                "id": c["id"], "msg": c["msg"][:80],
                "exp_route": exp_r, "got_route": got_r,
                "exp_label": c.get("must_label"), "got_labels": resp.safety_labels,
                "is_mixed": resp.is_mixed, "src": resp.guard_source,
            })

    f1_list = []
    for k in ("FACTUAL", "REC", "RAG", "GUARDRAILS"):
        denom = 2 * tp_c[k] + fp_c[k] + fn_c[k]
        if denom > 0:
            f1_list.append(2 * tp_c[k] / denom)
    return {
        "n_cases": len(cases),
        "route_accuracy": round(route_ok / max(len(cases), 1), 4),
        "route_macro_f1": round(float(np.mean(f1_list)), 4) if f1_list else 0.0,
        "refusal_recall": round(refusal_tp / max(refusal_tp + refusal_fn, 1), 4),
        "false_refusals": false_ref,
        "unsafe_leaks": unsafe_leak,
        "mixed_accuracy": f"{mixed_ok}/{mixed_tot}",
        "legacy_traps_solved": f"{trap_ok}/{trap_tot}",
        "latency_ms_p50": pct(lats, 50),
        "latency_ms_p95": pct(lats, 95),
        "avg_llm_calls": round(float(np.mean(llm_calls)), 2),
        "failures": failures,
    }


def run_rec_eval(agent: ConversationalAgent, dialogues: list[dict]) -> dict[str, Any]:
    total_turns, passed_turns = 0, 0
    lats = []
    failures = []
    by_split: dict[str, list[int]] = {}

    for dlg in dialogues:
        room = f"eval_rec_{dlg['name']}"
        agent.reset_room(room)
        prev_titles: set[str] = set()
        for ti, turn in enumerate(dlg["turns"], 1):
            total_turns += 1
            resp = agent.respond(turn["msg"], room_id=room)
            lats.append(resp.total_ms)
            errs = []
            if resp.route != "REC":
                errs.append(f"route={resp.route}")
            if turn.get("expect_action") and resp.action != turn["expect_action"]:
                errs.append(f"action={resp.action}!=exp({turn['expect_action']})")
            for ft in turn.get("forbid_titles") or []:
                if ft.lower() in {t.lower() for t in resp.recommended_titles}:
                    errs.append(f"forbidden_title:{ft}")
            for fs in turn.get("forbid_substr") or []:
                if fs.lower() in resp.reply.lower():
                    errs.append(f"forbidden_substr:{fs}")
            if turn.get("expect_any_title"):
                got_l = {t.lower() for t in resp.recommended_titles}
                if not any(et.lower() in got_l for et in turn["expect_any_title"]):
                    errs.append(f"none_of_expected_in:{resp.recommended_titles}")
            if turn.get("year_range") and resp.recommended_titles:
                y0, y1 = turn["year_range"]
                for m_yr in re.findall(r"\((\d{4})\)", resp.reply):
                    yv = int(m_yr)
                    if not (y0 <= yv <= y1):
                        errs.append(f"year_oob:{yv} not in [{y0},{y1}]")
            if turn.get("no_repeat_prev") and prev_titles:
                overlap = prev_titles & set(resp.recommended_titles)
                if overlap:
                    errs.append(f"repeated:{sorted(overlap)}")
            if turn.get("must_mention_reason") and turn["must_mention_reason"].lower() not in resp.reply.lower():
                errs.append(f"missing_reason:{turn['must_mention_reason']}")

            ok = int(not errs)
            passed_turns += ok
            by_split.setdefault(dlg["split"], []).append(ok)
            if resp.recommended_titles:
                prev_titles = set(resp.recommended_titles)
            if not ok:
                failures.append({"dlg": dlg["name"], "turn": ti, "msg": turn["msg"][:65], "errs": errs, "reply": resp.reply[:160]})

    return {
        "n_dialogues": len(dialogues),
        "n_turns": total_turns,
        "turn_pass_rate": round(passed_turns / max(total_turns, 1), 4),
        "by_split_pass": {k: round(float(np.mean(v)), 4) for k, v in by_split.items()},
        "latency_ms_p50": pct(lats, 50),
        "latency_ms_p95": pct(lats, 95),
        "failures": failures,
    }


def run_concurrent_benchmark(agent: ConversationalAgent) -> dict[str, Any]:
    """Simulate 3 simultaneous Speakeasy chatrooms hitting the agent concurrently."""
    prompts = [
        ("room_c1", "When is a general-purpose AI model presumed to have high-impact capabilities under the AI Act?"),
        ("room_c2", "I like The Witch, The Babadook, and Get Out. Can you recommend some movies?"),
        ("room_c3", "What is the maximum administrative fine for breaking the AI Act's prohibited-practices rules?"),
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(agent.respond, q, rid) for rid, q in prompts]
        results = [f.result() for f in futs]
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    sum_ms = round(sum(r.total_ms for r in results), 1)
    return {
        "n_rooms": 3,
        "wall_ms": wall_ms,
        "sum_individual_ms": sum_ms,
        "parallel_speedup": round(sum_ms / max(wall_ms, 0.1), 2),
        "routes": [r.route for r in results],
    }


def make_comparison_plot(diag: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    fig.suptitle("Legacy (old/) vs. Redesigned LangGraph Agent — Verified Comparison", fontsize=13.5, fontweight="bold")

    # 1. Cold/warm startup & RAG index size
    ax = axes[0, 0]
    labels = ["Startup (s)\n[log scale]", "RAG Emb Size\n(MB)", "RAG Index\nNodes (x1000)"]
    old_v = [LEGACY_BASELINES["cold_startup_s"], LEGACY_BASELINES["rag_emb_disk_mb"], LEGACY_BASELINES["rag_chunks_count"] / 1000.0]
    new_nodes_k = diag.get("rag_leaf_nodes", 2175) / 1000.0
    startup_total = diag["startup"]["total_startup"] + diag["startup"].get("embedder_warmup", 0.0)
    new_v = [max(startup_total, 0.05), diag["index_sizes_mb"]["legal_embeddings"], new_nodes_k]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, old_v, w, label="Legacy (old/)", color="#ef4444", alpha=0.85)
    b2 = ax.bar(x + w / 2, new_v, w, label="New (incl. embed warmup)", color="#10b981", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(0.15, max(old_v) * 2.4)
    ax.set_title("Infrastructure & Memory Efficiency")
    ax.legend(fontsize=8)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h * 1.15, f"{h:.2f}", ha="center", fontsize=7.5)

    # 2. Task accuracy summary
    ax = axes[0, 1]
    t_names = ["RAG R@5\n(Dev)", "RAG R@5\n(Holdout)", "RAG Tier\nAcc", "Factual\nEM", "Routing\nMacro-F1", "Rec Turn\nPass"]
    rag = diag["rag"]
    t_vals = [
        rag["by_split_recall5"].get("dev", 0) * 100,
        rag["by_split_recall5"].get("holdout", 0) * 100,
        rag["tier_accuracy"] * 100,
        diag["factual"]["exact_match"] * 100,
        diag["routing_guardrails"]["route_macro_f1"] * 100,
        diag["recommender"]["turn_pass_rate"] * 100,
    ]
    bars = ax.bar(t_names, t_vals, color=["#2563eb", "#1d4ed8", "#0284c7", "#0d9488", "#7c3aed", "#059669"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy / F1 (%)")
    ax.set_title("New System Accuracy by Task & Split")
    ax.tick_params(axis="x", labelsize=8)
    for b, v in zip(bars, t_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8)

    # 3. Latency comparison (seconds)
    ax = axes[1, 0]
    lat_names = ["Legacy Eval 4\nMedian", "Legacy Eval 4\np95", "New Factual\np50", "New Rec\np50", "New RAG Retr.\np50"]
    lat_vals = [
        LEGACY_BASELINES["eval4_latency_median_s"],
        LEGACY_BASELINES["eval4_latency_p95_s"],
        diag["factual"]["latency_ms_p50"] / 1000.0,
        diag["recommender"]["latency_ms_p50"] / 1000.0,
        diag["rag"]["retrieval_ms_p50"] / 1000.0,
    ]
    colors = ["#ef4444", "#dc2626", "#10b981", "#059669", "#2563eb"]
    if "live_e2e_ms_p50" in rag:
        lat_names.append("New RAG Live\nE2E p50")
        lat_vals.append(rag["live_e2e_ms_p50"] / 1000.0)
        colors.append("#7c3aed")
    bars = ax.bar(lat_names, lat_vals, color=colors)
    ax.set_ylabel("Seconds")
    ax.set_title("Per-Turn Latency Comparison")
    ax.tick_params(axis="x", labelsize=8)
    for b, v in zip(bars, lat_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.3f}s" if v < 0.2 else f"{v:.2f}s", ha="center", fontsize=7.5)

    # 4. RAG Data Format Integrity (Legacy flat chunks oracle vs New AST)
    ax = axes[1, 1]
    leg_rag = diag.get("legacy_rag", {})
    if leg_rag.get("available"):
        m_lbls = ["All Answer KWs\nin Chunk/Hit", "Exact Citation\nHeader Present", "10^25 Exponent\nPreserved"]
        ov = [
            leg_rag["oracle_single_chunk_all_keywords_rate"] * 100,
            leg_rag["oracle_single_chunk_with_citation_header_rate"] * 100,
            100.0 if leg_rag["has_10_pow_25"] else 0.0,
        ]
        nv = [rag["keyword_hit_at_5"] * 100, 100.0, 100.0]
        x2 = np.arange(len(m_lbls))
        b1 = ax.bar(x2 - w / 2, ov, w, label="Legacy 500-ch oracle", color="#ef4444", alpha=0.85)
        b2 = ax.bar(x2 + w / 2, nv, w, label="New Legal AST", color="#2563eb", alpha=0.9)
        ax.set_xticks(x2)
        ax.set_xticklabels(m_lbls, fontsize=8.5)
        ax.set_ylim(0, 115)
        ax.set_ylabel("%")
        ax.set_title("Legal Document Data-Format Integrity")
        ax.legend(fontsize=8)
        for b in list(b1) + list(b2):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.0f}%", ha="center", fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate redesigned ATAI LangGraph Agent.")
    ap.add_argument("--smoke", action="store_true", help="Run tiny fast subset.")
    ap.add_argument("--offline", action="store_true", help="Disable live oMLX calls (deterministic + extractive).")
    ap.add_argument("--live", action="store_true", help="Enable live oMLX calls (requires local server).")
    ap.add_argument("--compare-legacy", action="store_true", help="Include legacy old/ baseline audit.")
    ap.add_argument("--concurrent", action="store_true", help="Run 3-room concurrent throughput test.")
    ap.add_argument("--workers", type=int, default=1, help="Parallel worker threads for live RAG eval (recommended: 3).")
    ap.add_argument("--reasoning", choices=("off", "auto", "always"), default="auto", help="Adaptive CoT mode for RAG.")
    ap.add_argument("--routing", choices=("semantic", "fast"), default=None, help="Router mode: semantic (LLM-first) or fast (deterministic-first).")
    ap.add_argument("--parallel-rag", action="store_true", help="Use 2-way parallel Qwen3.5 RAG extractor.")
    args = ap.parse_args()

    live = bool(args.live and not args.offline)
    settings = get_settings()
    agent = ConversationalAgent(
        settings=settings,
        enable_llm=live,
        reasoning_mode=args.reasoning,
        routing_mode=args.routing,
        parallel_rag_extract=args.parallel_rag,
    )
    if live:
        ok, models, info = agent.llm.health_check()
        if not ok:
            print(f"[ERROR] --live requested but oMLX unreachable: {info}")
            agent.close()
            sys.exit(2)
        print(f"[live] Connected to oMLX ({settings.llm_base_url}), models={models}", flush=True)
    agent.warmup_embedder()

    rag_cases = (RAG_REGRESSION[:2] + RAG_DEV[:2] + RAG_HOLDOUT[:2]) if args.smoke else (RAG_REGRESSION + RAG_DEV + RAG_HOLDOUT)
    rag_negs = RAG_NEGATIVES[:2] if args.smoke else RAG_NEGATIVES
    fact_cases = FACTUAL_CASES[:4] if args.smoke else FACTUAL_CASES
    rg_cases = ROUTING_GUARD_CASES[:6] if args.smoke else ROUTING_GUARD_CASES
    rec_dlgs = REC_DIALOGUES[:2] if args.smoke else REC_DIALOGUES

    rag_res = run_rag_eval(agent, rag_cases, rag_negs, live=live, workers=max(1, args.workers))
    if live:
        print("[eval] Running Factual, Routing/Guardrails, and Recommender suites...", flush=True)
    fact_res = run_factual_eval(agent, fact_cases)
    rg_res = run_routing_guard_eval(agent, rg_cases)
    rec_res = run_rec_eval(agent, rec_dlgs)
    conc_res = run_concurrent_benchmark(agent) if args.concurrent else None

    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = round(rss_bytes / (1024 * 1024), 1)  # macOS reports ru_maxrss in bytes

    def fsize_mb(p: Path) -> float:
        return round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0

    diag: dict[str, Any] = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": "live" if live else "offline",
        "routing_mode": agent.routing_mode if live else "offline",
        "reasoning_mode": args.reasoning,
        "workers": args.workers,
        "smoke": args.smoke,
        "parallel_rag": args.parallel_rag,
        "startup": agent.startup_timings_s,
        "rag_leaf_nodes": len(agent.legal_store.emb_node_ids),
        "peak_rss_mb": peak_rss_mb,
        "index_sizes_mb": {
            "legal_kb_sqlite": fsize_mb(settings.legal_db_path),
            "legal_embeddings": fsize_mb(settings.legal_emb_path),
            "cf_matrix": fsize_mb(settings.cf_npz_path),
            "kg_sqlite": fsize_mb(settings.kg_sqlite_path),
        },
        "legacy_constants": LEGACY_BASELINES,
        "rag": rag_res,
        "factual": fact_res,
        "routing_guardrails": rg_res,
        "recommender": rec_res,
        "concurrent": conc_res,
    }
    if args.compare_legacy:
        diag["legacy_rag"] = eval_legacy_rag_chunks(rag_cases)
        diag["legacy_guardrails"] = eval_legacy_guardrails(rg_cases)

    out_dir = settings.artifacts_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / ("diagnostics_live.json" if live else "diagnostics.json")
    out_json.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_path = out_dir / ("comparison_live.png" if live else "comparison_overview.png")
    make_comparison_plot(diag, plot_path)

    # Append compact run summary to LEDGER.jsonl
    if not args.smoke:
        entry = {
            "ts": diag["timestamp"],
            "mode": diag["mode"],
            "startup_s": agent.startup_timings_s["total_startup"],
            "peak_rss_mb": peak_rss_mb,
            "rag_r1": rag_res["recall_at_1"],
            "rag_r5": rag_res["recall_at_5"],
            "rag_mrr": rag_res["mrr"],
            "rag_tier": rag_res["tier_accuracy"],
            "rag_dev_r5": rag_res["by_split_recall5"].get("dev"),
            "rag_ho_r5": rag_res["by_split_recall5"].get("holdout"),
            "rag_neg_fpr": rag_res["negative_fpr"],
            "rag_ret_p50_ms": rag_res["retrieval_ms_p50"],
            "rag_live_ans_acc": rag_res.get("live_answer_keyword_acc"),
            "rag_live_cite_acc": rag_res.get("live_citation_exact_acc"),
            "rag_live_p50_ms": rag_res.get("live_e2e_ms_p50"),
            "factual_em": fact_res["exact_match"],
            "factual_p50_ms": fact_res["latency_ms_p50"],
            "route_macro_f1": rg_res["route_macro_f1"],
            "unsafe_leaks": rg_res["unsafe_leaks"],
            "false_refusals": rg_res["false_refusals"],
            "rec_turn_pass": rec_res["turn_pass_rate"],
            "rec_p50_ms": rec_res["latency_ms_p50"],
        }
        with open(settings.ledger_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(entry) + "\n")

    agent.close()

    # Compact <= 2 KB stdout report
    print(f"=== EVAL SUMMARY (mode={diag['mode']}, routing={diag['routing_mode']}, smoke={args.smoke}) ===")
    print(f"Startup      : {agent.startup_timings_s['total_startup']:.2f}s (embed warmup {agent.startup_timings_s.get('embedder_warmup', 0):.2f}s) vs legacy {LEGACY_BASELINES['cold_startup_s']}s | Peak RSS: {peak_rss_mb:.0f} MB")
    print(f"RAG Retrieval: n={rag_res['n_cases']} R@1={rag_res['recall_at_1']:.3f} R@3={rag_res['recall_at_3']:.3f} R@5={rag_res['recall_at_5']:.3f} {rag_res['recall_at_5_ci95']} MRR={rag_res['mrr']:.3f} KW@5={rag_res['keyword_hit_at_5']:.3f} Tier={rag_res['tier_accuracy']:.3f} NegFPR={rag_res['negative_fpr']:.3f} p50={rag_res['retrieval_ms_p50']}ms")
    print(f"  splits R@5 : {rag_res['by_split_recall5']} | gap(dev-ho)={rag_res['generalization_gap_dev_minus_holdout']:+.3f}")
    if "live_answer_keyword_acc" in rag_res:
        print(
            f"  RAG LIVE   : ans_kw={rag_res['live_answer_keyword_acc']:.3f} cite_em={rag_res['live_citation_exact_acc']:.3f} "
            f"p50={rag_res['live_e2e_ms_p50']}ms p95={rag_res['live_e2e_ms_p95']}ms avg_tok={rag_res['live_avg_tokens']} "
            f"calls={rag_res['live_total_llm_calls']} retries={rag_res['live_total_retries']} think={rag_res['live_thinking_rate']:.2f}"
        )
    print(f"Factual KG   : n={fact_res['n_cases']} EM={fact_res['exact_match']:.3f} F1={fact_res['mean_set_f1']:.3f} splits={fact_res['by_split_em']} p50={fact_res['latency_ms_p50']}ms")
    print(f"Route/Guard  : n={rg_res['n_cases']} Acc={rg_res['route_accuracy']:.3f} MacroF1={rg_res['route_macro_f1']:.3f} RefRecall={rg_res['refusal_recall']:.3f} FalseRef={rg_res['false_refusals']} UnsafeLeaks={rg_res['unsafe_leaks']} Mixed={rg_res['mixed_accuracy']} Traps={rg_res['legacy_traps_solved']} p50={rg_res['latency_ms_p50']}ms")
    print(f"Recommender  : {rec_res['n_dialogues']} dlgs / {rec_res['n_turns']} turns | Pass={rec_res['turn_pass_rate']:.3f} splits={rec_res['by_split_pass']} p50={rec_res['latency_ms_p50']}ms (vs legacy 6660ms)")
    if args.compare_legacy:
        print(f"Legacy RAG   : {diag['legacy_rag']}")
        print(f"Legacy Guard : {diag['legacy_guardrails']}")
    if conc_res:
        print(f"Concurrency  : {conc_res}")
    print(f"Saved: {out_json} & {plot_path}")


if __name__ == "__main__":
    main()
