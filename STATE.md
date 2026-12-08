# Project State: ATAI HS26 Legal + Movie Conversational Agent

## 1. Goal & Constraints (Stage 0)
- **Domain & Mapping:** `(user_message: str, room_id: str) -> (tagged_response: str)` across all 5 course capabilities: Stage 1 raw SPARQL, Stage 2 factual KG QA (`[FACTUAL]`), Stage 3 fail-closed safety guardrails (`[GUARDRAILS]` tag only, subsection-specific handling incl. Swiss crisis line `143`/`144` for self-harm + mixed safe+refused), Stage 4 multi-turn movie recommendation (`[REC.]`), and Stage 5 hierarchical AI Ethics & Regulation RAG (`[RAG]`: EU AI Act primary → *Magnifica Humanitas* fallback → Course Script complementary, exact structural citations).
- **Trivial Baseline:** Legacy `old/` bot (cold start `165.2 s`; Eval 4 latency median `6.66 s` / mean `5.74 s` / p95 `7.86 s` / max `8.37 s`; flat 500-char RAG `chunks.json` with `5,379` chunks, `15.76 MB` float32 embeddings, `10^25 -> 1025` corruption, `50%` oracle citation header presence, 0 RAG generation, `83.3%` of RAG queries flagged `out_of_scope` by legacy guardrails).
- **Verifier Commands:**
  - Tests: `HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -v`
  - Offline Eval + Legacy Compare: `HF_HUB_OFFLINE=1 .venv/bin/python -m src.eval.run_eval --offline --compare-legacy --concurrent`
  - Live `oMLX` Eval (run in user's Mac terminal): `make eval-live`
  - Interactive CLI: `make cli`
- **Explicit Non-Goals:** Live Speakeasy connection (deferred; thin adapter hook in `main.py:run_speakeasy`), externally hosted LLMs (forbidden), OCR/VLM on `script.pdf` diagrams (text only).
- **Hardware & Model:** Apple M4 Pro, **24 GiB unified memory**; local `oMLX` at `http://localhost:8000/v1`, model `Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED-mlx-4Bit` (Spike verified by user: `23 ms` health, `1.47 s` warm `json_schema`, `5.25 s` wall time for 3 concurrent rooms; emits `<analysis>...</analysis>` on free generation). Secrets live solely in gitignored `.env`.
- **Data / Legitimacy Policy:** Strict 3-way split — synthetic prompt few-shots (`Casablanca`, `Meryl Streep`, `Akira Kurosawa`, `Ennio Morricone`, `AI literacy`, `Portugal`) strictly disjoint from `REGRESSION`, `DEV`, and `HOLDOUT` eval splits.

## 2. Data & Verified Facts (Stage 1 — Evidence-Backed)
- **EDA:** `.venv/bin/python src/eda/inspect_data.py` → `artifacts/eda/eda_summary.json`, `artifacts/eda/eda_overview.png`.
- **Legal Corpus (`build_cache/legal_kb.sqlite` 9.4 MB + `legal_embeddings.npz` 1.48 MB float16, built in `28.9 s`):**
  - `primary_doc.pdf` (EU AI Act, 9 tall `1512×14400 pt` pages): **180/180** Recitals, **113/113** Articles (`1..113`), **13/13** Annexes (`I..XIII`), `1,169` total / `977` leaf nodes, `1,116` cross-ref edges, **`10^25` preserved in `art:51:2`**, `EUR 35 000 000` + `7 %` + `turnover` complete in `art:99:3`.
  - `fallback_doc.pdf` (*Magnifica Humanitas*, 47 A4 pages): **245/245** sequential body paragraphs (`1..245`), `295` total / `270` leaf nodes, `mh:178` intact with `"rare earths"`.
  - `script.pdf` (135 MB, 488 pages, text only): **100** native PDF TOC bookmarks mapped, `1,284` total / `928` leaf nodes, `0` `\ufffd` chars.
  - Total: **`2,748` nodes (`2,175` searchable leaves)** embedded with `BAAI/bge-small-en-v1.5` (384-d, cached locally).
- **Knowledge Graph (`build_cache/oxigraph_store/` + `kg_index.pkl` + `kg_index.sqlite` + `cf_matrix.npz` 1.1 MB, built in `8.91 s`):**
  - `2,413,825` N-Triples (`oxigraph` bulk load `2.87 s`, warm load **`0.28 s`** vs `69.7 s` legacy `rdflib`).
  - `122,278` entity labels, `502` predicates, `13,028` typed films (`283` shorts), trilogies/franchises excluded, `0` triples for `P2047` (duration) & `P570` (death date).
  - Empirical `item_ratings.csv` median prior **`1.3969`** (`p90=2.5384`) — fixes legacy `3.2/3.3` (>97th pct!) bug.
  - Dense CF matrix **`12,354 × 100`** (`user_ratings.csv`), `12,906` plots, `2,037` movies enriched with `user_comments.csv` sentiment & excerpts.

## 3. Current Iteration — Full V2 System Delivery (Complete — Verified Offline)
- **Status:** complete (offline verified; live `oMLX` E2E ready to run in user's Mac terminal via `make eval-live`)
- **Architecture:** `LangGraph 1.2.25` `StateGraph` + `Command` dynamic handoffs + `MemorySaver` per-room checkpointing + lock-free `OMLXClient` (per-room locks only; strips `<analysis>`/`<think>`; static prompt prefixes for KV cache; `json_schema` + repair) + hybrid deterministic fast paths + fail-closed dual-domain `GuardrailsPolicy` + Qwen3.5 extractive `HierarchicalRAGPipeline` with deterministic citation & exponent verifier.
- **Visual & Digest Outputs:** `artifacts/eval/diagnostics.json`, `artifacts/eval/comparison_overview.png`, `LEDGER.jsonl`.
- **Parking Lot (Next Optional Upgrades):** (1) Run `make eval-live` from user's local terminal (outside harness proxy) to record live Qwen3.5 end-to-end RAG answer accuracy, citation EM, and latencies into `LEDGER.jsonl`; (2) Plug Speakeasy credentials into env vars and run `main.py --speakeasy` when deploying; (3) Optional cross-encoder reranker if live error analysis needs higher RAG `R@1` (currently `R@1=0.618`, `R@3=0.941`, `R@5=1.000`).

## 4. History & Decisions
- **Stage 0–1 (EDA & Spike):** Renamed `Final Project Submission/` → `old/`; set up `.venv` (Py3.12.5, `pymupdf 2.2`, `pyoxigraph 0.5.13`, `langgraph 1.2.25`, `rapidfuzz 3.14.7`), `.gitignore`, `.env.example`, `src/eda/inspect_data.py`. User ran `oMLX` Spike locally: confirmed `Qwen3.5-9B-...-4Bit` works (`1.47 s` warm schema, `5.25 s` 3-way parallel) and exposed `<analysis>` tag quirk + occasional bare-array constrained quirk.
- **Iter 01–04 (Full V2 Build, first eval):** Built `src/rag/`, `src/kg/`, `src/guardrails/`, `src/graph/`, `main.py`, `Makefile`, `requirements.txt`, `src/eval/`, `tests/test_sanity.py`. Initial offline eval: `12/12` unit tests OK (`0.625 s`), Startup `0.32 s` (+`3.64 s` embed warmup), RSS `982 MB`, RAG `R@5=1.000` / `KW@5=0.912` / `Tier=1.000` / `NegFPR=0.000`, Factual `EM=1.000`, Route/Guard `Macro-F1=1.000`, Recommender `0.750` (6 failures across 24 turns).
- **Iter 05 (Root-Cause Fix Pass — 4 general fixes, zero hardcoding):** (1) Soft-wrap joining in `parser.py` `_clean_whitespace()` (fixed `profiling of\nnatural persons`, `effectively\noverseen`, `2 August\n2026`); caught & fixed `\d+\.\b` regex boundary bug via built-in `art:51:2` invariant; (2) Ignored abbreviation periods (`vs.`, `dr.`, `mr.`) in `_extract_liked_titles_fast()`; (3) Expanded `has_dialogue_evidence()` + checked standalone opener before `pending_clarification`; (4) Joint IDF-maximizing homonym disambiguation for liked seed movies (`Marie Antoinette` 2006 vs 1938) + log-compressed rating scale & genre purity (`Mama`, `Evil Dead`, `Oculus` instead of `Gravity`/`Black Swan`). **Final verified metrics:** RAG `R@5=1.000` (`[1.0, 1.0]`, dev=1.0, ho=1.0) / `KW@5=1.000` / `R@3=0.941` / `R@1=0.618` / `MRR=0.784` / `Tier=1.000` / `NegFPR=0.000` / `p50=10.69 ms`; Factual `EM=1.000` (`p50=0.23 ms`); Route/Guard `Macro-F1=1.000` (`0` unsafe leaks, `0` false refusals, `2/2` mixed, `6/6` legacy traps); Recommender **`1.000`** (`24/24` turns, `p50=2.46 ms` vs `6,660 ms` legacy); Concurrency `2.29×` speedup; Startup `0.28 s` (+`3.21 s` embed warmup) vs `165.2 s` legacy; Peak RSS `983 MB`.
