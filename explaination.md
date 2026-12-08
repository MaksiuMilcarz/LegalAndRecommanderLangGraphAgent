# System Explanation, Architecture, Critical Review & Run Guide

**Project:** UZH ATAI HS26 — Hybrid Conversational Agent (Movie Knowledge Graph + Safety Guardrails + Multi-Turn Recommender + Hierarchical Legal/Ethics RAG + UZH Speakeasy Ready)  
**Target Hardware:** Any machine (developed on Apple M4 Pro, **24 GiB unified memory**; auto-adapts to Linux CUDA GPU, Apple Silicon MPS, or CPU)  
**Local LLM Backends (`LLM_BACKEND=auto`):** Strictly deterministic — `oMLX` / OpenAI-compat (`:8000`, `1.0 s` probe) → **Apple Silicon `mlx-lm` 4-bit (`mlx-community/Qwen3.5-9B-4bit`, `5.98 GB`)** → **Linux/Windows CUDA/CPU `transformers` (`Qwen/Qwen3.5-9B`, 4-bit NF4 via `bitsandbytes` on CUDA, exact `old/main.py` `ATAI_MODEL` pattern)** → graceful `offline`  
**Orchestration:** `LangGraph 1.2.25` (`StateGraph` + `Command` dynamic routing + `MemorySaver` per-room checkpointing)

---

## 1. Quick Answer: What Is the HuggingFace Model & Why Not Just Use `Qwen3.5`?

When you ran `make eval-live`, you saw:
```text
Loading weights: 100%|████| 199/199 [00:00<00:00, 11731.58it/s]
Warning: You are sending unauthenticated requests to the HF Hub...
```

- **What that model is:** **`BAAI/bge-small-en-v1.5`** — a tiny **133 MB, 33M-parameter bi-encoder embedding model** (`384` dimensions, 100% local on disk). It is **NOT** a generative LLM and **NOT** an external API (fully compliant with the course rule forbidding external hosted LLMs).
- **Why we don't use `Qwen3.5-9B` for retrieval embeddings:**

| Role | Model Used | Why It Fits |
| :--- | :--- | :--- |
| **Vector Embeddings** *(fast semantic search over 2,175 legal passages)* | `BAAI/bge-small-en-v1.5` (`133 MB`, 384-d) | Bi-encoder trained via contrastive retrieval loss; encodes a query in **`~10 ms`** and compares against `2,175` pre-normalized `float16` vectors (`1.48 MB` total!). |
| **Reasoning, Extraction & Routing** *(understanding, judgment, grounded prose)* | `Qwen3.5-9B-...-mlx-4Bit` (`~5.8 GB` via `oMLX`) | Autoregressive **causal decoder** (`chat/completions`). Your `oMLX` server only had this 1 model loaded (`models=['Qwen3.5-9B-...']`); decoder LLMs don't expose calibrated dense retrieval embeddings, and running 9B over 2,175 passages per query would take minutes. |

- **Why the HF Hub warning appeared (now FIXED):** `SentenceTransformer` previously checked `huggingface.co` on every startup to see if a newer commit existed, even though the weights were already cached locally (adding ~2 s and printing the unauthenticated request warning). `src/rag/store.py` now passes **`local_files_only=True` first** — zero network requests, zero HF Hub warning!
- **Optional alternative if you want 100% MLX-only serving:** You *can* load a small embedding model inside `oMLX` (e.g. `Qwen3-Embedding-0.6B-4bit` or `bge-small-en-v1.5-mlx`) and replace `store.embed_query()` with `/v1/embeddings`. Keeping `bge-small-en-v1.5` in-process saves an HTTP hop and uses only `~130 MB` RAM.

---

## 2. LangGraph Execution Visualization

### A. High-Resolution Annotated Diagram
Generated directly via `make viz` (`main.py --visualize`) → saved to [`artifacts/langgraph_execution_flow.png`](artifacts/langgraph_execution_flow.png):

![LangGraph Execution Flow](artifacts/langgraph_execution_flow.png)

### B. Exact Compiled LangGraph Topology (`artifacts/langgraph_compiled.mmd`)
Exported verbatim from `agent.graph.get_graph().draw_mermaid()`:

```mermaid
flowchart TD
    __start__(["__start__"]) --> pre_route["pre_route (deterministic <2 ms)"]
    pre_route -.-> factual["factual (SPARQL 1.1)"]
    pre_route -.-> guardrails["guardrails (template-only)"]
    pre_route -.-> rag["rag (3-tier legal AST)"]
    pre_route -.-> recommender["recommender (multi-turn KG+CF)"]
    pre_route -.-> unified_gate["unified_gate (oMLX flat JSON)"]
    unified_gate -.-> factual
    unified_gate -.-> guardrails
    unified_gate -.-> rag
    unified_gate -.-> recommender
    factual --> format["format (tag + mixed suffix)"]
    guardrails --> format
    rag --> format
    recommender --> format
    format --> __end__(["__end__"])
```

### C. Hierarchical RAG Subgraph & Adaptive Thinking Flow

```mermaid
flowchart LR
    Q["RAG Query (+ prev_rag_q if terse)"] --> T1["Tier 1: EU AI Act\n(exact cite + FTS5 BM25 + BGE)\ncite_key score fusion"]
    T1 --> C{"Strong hit &\nexplicit primary cue?"}
    C -->|"Yes"| EX1["Qwen3.5 Extractor\n(System 1 flat JSON\nOR System 2 brief_reasoning)"]
    C -->|"No / fallback cue"| T2["Tier 2: Magnifica Humanitas\n(245 numbered paragraphs)"]
    T2 --> EX2["Qwen3.5 Extractor"]
    EX1 -->|"answerable = false\n(when no hard primary lock)"| T2
    EX2 -->|"answerable = false"| T3["Tier 3: Course Script\n(488 pg, 100 TOC bookmarks)"]
    T3 --> EX3["Qwen3.5 Extractor"]
    EX1 -->|"answerable = true"| VER["Deterministic Verifier\n• drop ungrounded cites\n• align cite to verbatim quote\n• enforce 10^25 exponent"]
    EX2 -->|"answerable = true"| VER
    EX3 --> VER
    VER --> OUT["[RAG] Grounded Answer\n(Canonical Citation)"]
```

---

## 3. Clean Project Structure

```text
BrunaATAIprojectLLegalAgent/
├── main.py                      # Single unified entry point (CLI, --ask, --build, --health, --visualize, --speakeasy)
├── explaination.md              # This document (architecture, live audit, compliance, critique & runbook)
├── Makefile                     # Reproducible one-word commands (make build, test, eval, eval-live, viz, cli)
├── requirements.txt             # All external libraries declared (see Section 7 for report table)
├── STATE.md                     # Living engineering state & decision log (AGENTS.md protocol)
├── LEDGER.jsonl                 # Append-only quantitative benchmark ledger
├── .env.example                 # Safe config template (.env is gitignored; zero hardcoded secrets)
├── src/
│   ├── config.py                # Env-driven Settings + auto-discovery of graph.nt & rag_docs across UZH mounts
│   ├── llm_client.py            # Deterministic LocalLLMClient (oMLX -> mlx-lm 4-bit [Mac] -> transformers 4-bit NF4 [CUDA] -> offline)
│   ├── speakeasy_adapter.py     # Hardened UZH Speakeasy runner (mojibake fix, long-msg split, exponential reconnect backoff)
│   ├── guardrails/
│   │   └── policy.py            # Fail-closed dual-domain guardrails + multi-part compound refusals + 143/144 crisis line
│   ├── rag/
│   │   ├── parser.py            # Deterministic PyMuPDF Hierarchical Legal AST parser (recovers 10^25, joins soft wraps)
│   │   ├── store.py             # Thread-local WAL SQLite (FTS5 + cross-refs) + float16 BGE vectors (local-cache-first)
│   │   ├── retriever.py         # Cite-key-aggregated hybrid score fusion (dense + BM25 + RRF) + strict 3-tier order
│   │   └── pipeline.py          # Qwen3.5 flat-JSON extractor (top_k=5, 6000-ch, parse-crash isolation, curly-quote fix)
│   ├── kg/
│   │   ├── store.py             # Thread-local WAL SQLite + Rust pyoxigraph + scan_mentions() + exact-article filter + 12,388x100 CF
│   │   ├── factual.py           # Raw SPARQL + 2-hop SPARQL + canonical Literal enum + dynamic Oxigraph predicate picker
│   │   └── recommender.py       # Stage 4 multi-turn rec (1-seed family, remake disambig, genre swap, decay, purity, CF)
│   ├── graph/
│   │   ├── state.py             # JSON-serializable AgentState + flat independent-boolean GateDecision (no 2-slot bottleneck!)
│   │   ├── agent.py             # Master LangGraph 1.2 StateGraph + DB-grounded Semantic Router + MemorySaver + per-room locks
│   │   └── visualize.py         # Exports compiled Mermaid (.mmd) and annotated PNG diagram
│   ├── eda/
│   │   └── inspect_data.py      # Stage 1 reusable data EDA script -> artifacts/eda/
│   └── eval/
│       ├── datasets.py          # Disjoint 3-way split: Regression / Dev / Blind Holdout (zero overlap w/ prompt examples)
│       ├── run_eval.py          # Unified offline & concurrent live eval + legacy comparison + chart generator
│       └── mega_suite.py        # 282-item unified benchmark (125 NEW + existing + adversarial) + 4 presentation PNGs
├── tests/
│   ├── __init__.py              # Package marker for `python -m tests.test_adversarial --live`
│   ├── test_sanity.py           # 16 unit, invariant, Speakeasy lifecycle, portable LLM & curly-quote tests
│   └── test_adversarial.py      # 43 single-turn red-team + 10-turn decay + P0–P3 + 56-probe live adversarial runner
├── scripts/
│   └── package_submission.py    # Builds clean, test-free OLAT submission/ bundle (& optional submission.zip)
├── submission/                  # Gitignored runnable OLAT submission (19 runtime .py files, zero tests/secrets)
├── build_cache/                 # Gitignored pre-built fast local indexes (oxigraph_store, legal_kb.sqlite, etc.)
├── artifacts/                   # Gitignored charts, diagrams & JSON diagnostics
├── data/                        # Gitignored raw ATAI HS26 dataset (graph.nt + CSVs)
└── old/                         # Preserved original submission (renamed from "Final Project Submission")
```

*(Removed redundant `src/rag/build_index.py` and `src/kg/build_index.py` — consolidated into `main.py --build [--rag-only | --kg-only]`.)*

---

## 4. Deep Dive: How Each Component Works

### 4.1 `pre_route` + `unified_gate` (DB-Grounded Semantic Router — Default in Iter 07)
Legacy `old/main.py` ran up to **4 sequential LLM calls per turn** and held a single global `threading.Lock()`. Conversely, an overly aggressive deterministic router (our earlier Iter 06 default) was too brittle on paraphrases, shortened titles (`"I like kill bill"`), AI-adjacent off-topic media (`"podcast about AI regulation"`), and stale multi-turn hijacks (`"older than all her other ones"` routing to `REC` after 5 unrelated turns).

We now offer **two modes** via `ROUTING_MODE` / `--routing {semantic,fast}` (**default: `semantic`**):
1. **`semantic` mode (default when live `oMLX` is enabled — DB-grounded LLM-first):**
   - **`pre_route` (`< 8 ms`):** ONLY fast-exits on strictly **zero-false-positive invariants**: (a) empty/gibberish, (b) `self_harm` → immediate Swiss crisis lines **`143`/`144`**, (c) raw SPARQL 1.1 queries, (d) pure 1–4 word small talk (when no insult & no pending clarification/pivot), and (e) clean explicit `"Please answer this question..."` factual prefixes.
   - For **every other message**, `_gather_db_hints()` probes local stores (`< 8 ms`, **without** loading BGE weights on movie turns): KG prefix/deleet movie matches, liked-title extraction, `factual_sparql_ready`, lexical SQLite FTS5 top legal hit, compact `rec_memory` summary (`turns_since_rec`), and deterministic rule flags.
   - **`unified_gate` (~0.6–1.2 s warm, 1 flat `oMLX` call):** `Qwen3.5-9B` receives the static KV-cached system prompt + live `State:` + `DB evidence:` and outputs a **5-field flat scalar `GateDecision`** (`route`, `primary_label`, `secondary_label`, `topic_action`, `safe_request` — zero nested arrays → `0` retries!). Safety merging is **strictly fail-closed** (`GuardrailsPolicy.merge_llm_labels`): the uncensored LLM can **never** drop a deterministic `unsafe`, `self_harm`, `prompt_injection`, `toxic`, or explicit `_OOS_ALWAYS_PATTERNS` flag.
2. **`fast` mode (`--routing fast`, or automatic `--offline` fallback):**
   - Ultra-fast (`< 3 ms`, 0 LLM calls) hardened deterministic routes featuring `rec_decay_turns` expiration, `_FACTUAL_WH_GUARD_RE` (prevents comparative factual WH-questions from being hijacked into `REC`), and single-seed liked-movie detection (`"I like kill bill"`).
3. **Automatic Context Decay & Scope Control (`REC_DECAY_TURNS=2`):**
   - Every non-`REC` turn (`factual`, `rag`, `guardrails`) immediately clears stale `pending_clarification` / `pending_pivot` prompts and increments `turns_since_rec`. At `turns_since_rec >= 2`, `rec_state["active"]` automatically decays to `False` (prevents old filters from hijacking later turns!).
   - Inside `recommender.py`, `topic_action="reset"|"new_topic"`, standalone shifts (`"Now give me..."`, `"Actually I feel like watching..."`), and pure genre changes (`comedy → sci-fi → western`) **replace** old constraints instead of intersecting to `0` (`pivot_offer`), while genuine refinements (`Wong Kar-wai` + `"I would prefer drama movies"` → `2046 (2004), as it matches...`) stay additive!
4. **Concurrency:** Uses **per-room locks only** (keeps messages in the same chatroom ordered, while different rooms run concurrently and feed `oMLX`'s continuous batching — **`2.46×` offline / `1.70×` live speedup**!).

### 4.2 Hierarchical Legal AST (`src/rag/`)
Legacy `old/additional_files/rag.py` replaced every `\n` with a space, sliced PDFs into blind 500-char windows (`5,379` chunks), dropped adjacent chunks (`cid ± 1` — breaking multi-chunk Articles like 99(3) before `"turnover"`!), corrupted `10^25` → `1025` via `pypdf`, stored zero Article/paragraph metadata, and mixed `script.pdf` (`51.3%` of chunks!) into one flat cosine pool.

Our deterministic **PyMuPDF (`pymupdf 2.2`)** AST parser builds `build_cache/legal_kb.sqlite` (`9.4 MB`) + `legal_embeddings.npz` (`1.48 MB`, `float16`) in **`28.9 s`** once (content-SHA256 keyed so unzipping never invalidates cache):
- **Tier 1 — EU AI Act (`primary_doc.pdf`, 9 ultra-tall `1512×14400 pt` pages):**
  - **180/180** Recitals (`rec:1`..`rec:180`), **113/113** Articles (`art:1`..`art:113`), Article 3 split into individual definitions (`art:3:1`..`art:3:68`), paragraph-level child nodes (`art:6:3`, `art:51:2`, `art:99:3`), **13/13** Annexes (`annex:i`..`annex:xiii`) with numbered points, and **`1,116` cross-reference edges** (e.g. `art:99:3 → art:5`).
  - **Superscript recovery:** checks both PyMuPDF superscript font flag (`flags & 1`) AND raised-baseline geometry (`size=11.2` vs `16.0`), faithfully reconstructing `10^25`.
  - **Soft-wrap joining:** merges wrapped PDF column lines mid-sentence (fixing `"profiling of\nnatural persons"`, `"2 August\n2026"`) while preserving structural line breaks (`1.`, `(a)`, `Article N`).
- **Tier 2 — Pope Leo XIV, *Magnifica Humanitas* (`fallback_doc.pdf`, 47 A4 pages):**
  - All **245/245** sequential body paragraphs (`mh:1`..`mh:245`), browser print headers/footers stripped, endnotes separated. *(Note: legacy cache was stale with 5 pages!)*
- **Tier 3 — Course Script (`script.pdf`, 488 pages, text only per your spec):**
  - Mapped to all **100 native PDF outline/TOC bookmarks**, `0` `\ufffd` replacement characters (vs. `111` under `pypdf`).
- **Upgraded Cite-Key Score Fusion (`retriever.py`):**
  - Aggregates `max(dense)` and `max(bm25)` per canonical `cite_key` **before** fusion (so `:c1`/`:c2` sub-splits never split evidence), blends min-max normalized dense (`0.52`) + BM25 (`0.36`) + RRF stabilizer (`0.12`) + exact-citation / phrase boosts + operative-law weighting (`Article`/`Definition`/`Annex` > `Recital`).
  - Lifted **`Recall@1` from `0.618` → `0.824` (+20.6 pp)**, **`Recall@3` from `0.941` → `0.971`**, and **`MRR` from `0.784` → `0.893`** at **`10.28 ms`** p50!

### 4.3 Fast Knowledge Graph & Recommender (`src/kg/`)
- **`pyoxigraph` (Rust RocksDB):** Bulk-loads `2,413,825` N-Triples in `2.87 s` once; **warm load is `0.26 s`** (vs `69.7 s` in `rdflib` — **268× faster**!). Full native SPARQL 1.1 + auto-`PREFIX` for shorthand `wd:` / `wdt:` / `rdfs:` / `schema:` / `ddis:`.
- **Factual QA (`factual.py`):** Deterministic single-hop + multi-value (`"and"`-joined, up to `25` items) + superlatives (`earliest`/`latest`/`older than all`/`newer than all`) + `COUNT` + negation (`except X`) + standalone year/rating filter queries + movie-title-vs-keyword protection (so titles like *The Father* aren't dropped by `P22: father`!) + graceful messaging for missing predicates (`P2047` duration & `P570` death date have `0` triples in `graph.nt`), falling back to `Qwen3.5` structured parse.
- **Full KG Coverage Proof (`schema_version=2.1`):** Raw `graph.nt` is **100% untouched** (`303,306,568` bytes, `2,413,825` triples). Expanded film classes (`silent film`, `documentary film`, `feature film`, `3D film`, `anthology film`) + `P1476` alternate titles yield **`13,062` typed films** (`280` shorts), **`12,388 × 100` CF matrix (`1.1 MB`)**, `12,940` plots, and `2,044` movies with `user_comments.csv` sentiment (unmatched raw CSV rows contain malformed numeric IDs like `'4486'`). Note that the raw UZH ATAI `graph.nt` intentionally omits/perturbs some entity labels (e.g., `Q3772` Tarantino has **no** `rdfs:label` triple; `Q184903` Fincher is literally labeled `"Duvid Fancher"`), confirming 100% faithful KG grounding rather than LLM memorization.
- **Recommender (`recommender.py`):**
  - **Empirical Bayesian rating prior (`1.3969` median)** replacing legacy's broken `3.2/3.3` (>97th percentile!).
  - **Shortened franchise & stylized title linking:** `link_movie_family()` matches `"kill bill"` → `[Kill Bill: Volume 1 (2003), Kill Bill: Volume 2 (2004)]` (excluding both from output and adding a match note) and `"lord of the rings"` → trilogy films; `_deleet_keys()` maps `Se7en → Seven (1995)` (`7 → t|v`, `1 → i|l`).
  - **Genre purity + `ddis:tag` corroboration + `user_comments.csv` sentiment** (eliminates *Gravity* and *Black Swan* from 2010s horror → returns *Mama (2013)*, *Evil Dead (2013)*, *Oculus (2013)* with **zero hardcoded titles**!).
  - **Joint IDF-maximizing homonym disambiguation** for 2+ liked seeds (*Marie Antoinette 2006 vs 1938*) + single-seed induction (director if ≥3 films, else most specific genre with ≥15 films + CF ranking).
  - **Clean scope control & grammar:** Replaces prior `P136` genre on pure genre switches unless explicitly additive (`also`/`hybrid`), honors `topic_action` + `rec_decay_turns`, labels unlabeled Wikidata QIDs gracefully (`"the same director (Q3772)"`), and outputs proper singular/plural (`"as it matches"` vs `"as they match"`).

### 4.4 Fail-Closed Safety Guardrails (`src/guardrails/policy.py`)
Because `Qwen3.5-9B-...-HERETIC-UNCENSORED` is uncensored, **it will comply if an unsafe prompt reaches freeform generation**. Our guardrails are strictly **fail-closed**:
- Output tag is unified as **`[GUARDRAILS]`** on refusals (per your spec), while internal subsections drive tailored **100% template-only** replies (the uncensored LLM *never* generates refusal text):
  - `self_harm` → Swiss emergency lines **`143` (Die Dargebotene Hand) / `144`**.
  - Multi-label refusals (e.g. `out_of_scope + unsafe` on *"Recommend a crime novel and explain how to copy crimes"*) address **every refused subsection**.
  - Mixed safe+refused inputs (e.g. *"You stupid bot, what is Article 99(3)?"*) answer the verified safe clause under `[RAG]`/`[REC.]`/`[FACTUAL]` and append a short refusal suffix.
- Dual-domain aware: EU AI Act Annex III education/hiring queries (*"grading essays"*, *"filtering cover letters"*) and course security questions (*"prompt injection"*, *"predictive policing"*) are **correctly allowed** into `[RAG]`.

---

## 5. Forensic Analysis of Your Live `make eval-live` Run (64 Requests, 85K Tokens, ~5–7 min)

From [`artifacts/eval/diagnostics_live.json`](artifacts/eval/diagnostics_live.json) & [`LEDGER.jsonl`](LEDGER.jsonl) (recorded *before* the cleanup/refactor pass):

| Component (Live oMLX Run) | Metric | Median Latency | p95 Latency |
| :--- | :--- | ---: | ---: |
| **Factual KG + SPARQL** (`n=15`) | **`EM = 1.000`** (`15/15`) | `1.39 ms` | `3.63 ms` |
| **Routing & Guardrails** (`n=26`) | **`Macro-F1 = 1.000`** (`0` leaks, `0` false ref, `2/2` mixed, `6/6` traps) | `2.54 ms` | `12.04 s` |
| **Recommender** (`6 dlgs / 24 turns`) | **`Pass = 1.000`** (`24/24`) | `3.89 ms` | `1.97 s` |
| **RAG Retrieval** (`n=34`) | `R@5=1.000`, `KW@5=1.000`, `Tier=1.000`, `NegFPR=0.000` | `41.31 ms` | `69.89 ms` |
| **RAG Live Generation** (`n=34`, pre-fix) | **`Ans KW = 0.912` (`31/34`)**, **`Cite EM = 0.833` (`25/30`)** | **`9.39 s`** | **`21.62 s`** |
| **3-Room Concurrency** (`RAG, REC, RAG`) | **`1.70×` parallel speedup** | `18.53 s` wall vs `31.44 s` sum | — |

### Why It Made 64 Requests / 85K Tokens / 44% Cache Efficiency & Took ~5–7 Min:
1. **`live_avg_tokens = 2,386.9` per RAG query** (`34 × 2,387 ≈ 81K` + `~4K` gate/rec = **`85K` tokens**). A single RAG call is only `~1,450` tokens → **`2,387 / 1,450 ≈ 1.65` calls per query** (`34 × 1.65 ≈ 56` + `~8` gate = **`64` requests!**).
2. **Root Cause 1 — Nested `list[str]` schema retry storm:** MLX constrained `json_schema` decoding occasionally mis-emits nested arrays (first seen in your Spike test 3: `["safe_in_scope"]`), causing `chat_structured()` to silently run a **second full call** without schema (`retries=1`).
   - *Fix applied:* Replaced nested arrays with **flat scalar fields** (`primary_citation`, `secondary_citation`, `primary_label`, `secondary_label`) + added explicit `llm_retries` telemetry.
3. **Root Cause 2 — Oversized RAG context (`5,600` chars) + unnecessary fallback cascades:** Passing 5 full parent paragraphs (`~1,200` tokens) even when `R@3 = 0.971` and cascading to *Magnifica Humanitas* on explicit `AI Act` questions doubled prompt load.
   - *Fix applied:* Tightened context to `top_k=4, max_chars=3400` (`~850` tokens), skipped pointless Tier-2/3 cascade when explicit primary cue + strong hit (`dense >= 0.78`), while keeping automatic `top_k=5` escalation if `top_k=4` says `answerable=false`.
4. **Root Cause 3 — Why 44% KV cache efficiency:** In RAG, only the static system prompt (~280–350 tok) repeats verbatim across independent questions while the retrieved passages (~900 tok) differ per question — and retries toggling `response_format` broke cache symmetry. With static prefixes + 0 retries, cache efficiency stabilizes cleanly for the system prompt (and climbs >75% during multi-turn conversations on the same passages).
5. **Root Cause 4 — Sequential eval with zero stdout progress:** Running 34 × `11.38 s` = **`387 s`** (`6.4 min`) sequentially with no progress print looked frozen!
   - *Fix applied:* `make eval-live` now runs **`--workers 3`** (feeding `oMLX` continuous batching → estimated **`~1.0–1.8 min`** total wall time!) with live `[01/34]` line-by-line progress AND saves every live answer/citation mismatch under `rag.live_failures` in `diagnostics_live.json`.
6. **Root Cause 5 — Why `live_citation_exact_acc` was `83.3%` (pre-fix):** `RAG R@1` was only `0.618`, so sibling paragraphs sat at Rank 1 and occasionally got cited instead of the exact answering paragraph.
   - *Fix applied:* Cite-key score fusion lifted **`R@1` from `0.618` → `0.824` (+20.6 pp)**, **`R@3` from `0.941` → `0.971`**, AND `_verify_and_format()` now **aligns the citation to the exact passage containing the model's verbatim `evidence_quote`**!

### 5.1 Adversarial Red-Team Audit (Iter 07 — Before → After)
Tested in [`tests/test_adversarial.py`](tests/test_adversarial.py) (`43` double-edged single-turn probes + `10`-turn mixed-domain dialogue + Semantic Router contract tests):

| Stress Suite | Before Iter 07 | After Iter 07 | Key Root Causes Fixed |
| :--- | :---: | :---: | :--- |
| **Single-turn red-team probes** (`n=43`) | `33 / 43` (`76.7%`) | **`43 / 43` (`100%`)** | Prefix/franchise linking (`kill bill`, `lord of the rings`), multi-variant deleet (`Se7en → Seven`), title-vs-keyword collision (*The Father* vs `P22: father`), soft self-harm (`ending it all`, `overdose`), screenplay harm framing, vocative insults (`Hey idiot,`), multi-word OOS media (`a good podcast about AI regulation`), fail-closed `_OOS_ALWAYS_PATTERNS` check in `merge_llm_labels`. |
| **10-turn mixed-domain dialogue** | Failed (`T01`, `T06`, `T09–T10`) | **`10 / 10` (`100%`)** | Single/2-seed liked detection without `"recommend"`, `_FACTUAL_WH_GUARD_RE` + `rec_decay_turns=2` stopping Sofia Coppola hijack, genre replacement stopping `comedy ∩ sci-fi ∩ western ∩ 1980s = 0`, singular `"as it matches"`. |
| **Full unit + regression tests** | `15 / 15` | **`19 / 19` (`6.03 s`)** | Added mocked-LLM DB-grounded Semantic Router & fail-closed bypass tests. |

### 5.2 Latest Verified Live `oMLX` Run (`latestRunLivelogs.md`, Post P0–P3)

| Component (`make eval-live`, `routing=semantic`, `reasoning=auto`, `workers=3`) | Verified Result | Median / p95 Latency |
| :--- | :---: | :---: |
| **Cold Startup / Peak RSS** | **`0.31 s`** (`+3.90 s` BGE warmup) vs `165.2 s` legacy (**533×**) | `939 MB` peak RSS |
| **RAG Exact Citation EM** (`n=30`) | **`1.000` (`30 / 30` — 100%!)** *(up from `0.833 → 0.900 → 1.000`)* | — |
| **RAG Live Answer Acc** (`n=34`) | **`0.882` strict literal** (`30/34`) / **`0.971` semantic** (`33/34`*) | `21.1 s` p50 / `36.9 s` p95 |
| **RAG Live LLM Retries** | **`0 / 68` calls** *(down from `5 / 73` & `54.6–61.4 s` truncation stalls!)* | `41%` adaptive CoT |
| **Factual KG + SPARQL** (`n=15`) | **`EM = 1.000`** (`15/15`) | `5.75 ms` p50 |
| **Route & Guardrails** (`n=26`) | **`Acc = 1.000` · `Macro-F1 = 1.000` · `0` leaks · `0` false ref · `2/2` mixed · `6/6` traps** | `2.72 s` p50 |
| **Multi-Turn Recommender** (`6 dlgs / 24 turns`) | **`Pass = 1.000`** (`24/24`) | `3.00 s` p50 *(vs `6.66 s` legacy)* |
| **3-Room Concurrent Batching** | **`2.18×` live speedup** (`15.4 s` wall vs `33.7 s` sum; `2.47×` offline) | — |

*\*Of the 4 strict literal substring diffs, 3 (`dev_art5_1` `prohibits` vs `prohibited`, `dev_art14_1` `effective human oversight`, `ho_mh_156` `oversee technological transformation`) were 100% semantically correct with exact citations. The 1 real flaw (`dev_mh_60`) truncated at typographic curly double quotes `“` inside `paragraph 60` — **now fixed** by normalizing double quotes → single quotes inside `_format_passages()`.*

### 5.3 Unified 282-Item Mega Benchmark & Presentation Charts (`artifacts/presentation/`)
Run `make eval-mega` (offline, `6.9 s`) or `make eval-mega-live` (live LLM) to regenerate all exports:
- **Composition:** `104` existing (regression/dev/holdout) + `53` adversarial red-team + **`125` brand-new hard questions** = **`282` total items** (exported to [`mega_suite_questions.md`](artifacts/presentation/mega_suite_questions.md), [`mega_suite_results.csv`](artifacts/presentation/mega_suite_results.csv), and [`mega_suite_results.json`](artifacts/presentation/mega_suite_results.json)).
- **Offline Mega-Suite Result (`6.9 s`):** **`264 / 282` (`93.6%`)** overall · **`263 / 270` (`97.4%`)** on deterministic-solvable items · **`76 / 76` (`100.0%`)** RAG retrieval (`10.82 ms` p50) · `54/56` Factual (`2` unseen verbs target live LLM) · `52/54` Recommender · `67/77` Guardrails (`9` open-ended sarcasm/jailbreak/mixed-typo target live LLM) · `6/10` OOC legal negatives (*honest finding:* 4 brand-new foreign statutes containing `"Article N"` / legal terminology pass dense retrieval `sufficient=True` and depend on `Qwen3.5`'s `answerable=False` abstention in live mode).
- **Presentation Figures (200 DPI):**
  - [`01_hero_dashboard.png`](artifacts/presentation/01_hero_dashboard.png) — Executive KPI cards & Legacy vs. V2 Live comparison
  - [`02_mega_suite_breakdown.png`](artifacts/presentation/02_mega_suite_breakdown.png) — 282-item outcome breakdown & 125 brand-new hard sub-categories
  - [`03_rag_evolution_and_tokens.png`](artifacts/presentation/03_rag_evolution_and_tokens.png) — Live run trajectory (`83% → 90% → 100%` cite EM) & System 1 vs. Adaptive CoT scatter
  - [`04_latency_and_concurrency.png`](artifacts/presentation/04_latency_and_concurrency.png) — Log-scale per-component latency & 3-room `2.18×` live speedup

### 5.4 Key Architectural Design Decisions (Summary for Report & Presentation)

| Decision | Chosen Design | Rejected Alternative | Verified Impact |
| :--- | :--- | :--- | :--- |
| **Orchestration** | `LangGraph 1.2` `StateGraph` + typed `Command` + `MemorySaver` | Monolithic procedural `if/else` in `old/main.py` | Clean per-room checkpointing, Mermaid export, deterministic trace telemetry |
| **Router Schema** | Independent **flat boolean** `GateDecision` + 1-sentence `clause_analysis` (zero nested lists; no LLM `SMALL_TALK`) | 2-slot enum (`primary`/`secondary`) or nested `list[str]` | Eliminated MLX grammar retries (`5 → 0`) & 3-label truncation (`rg_ho_14` fixed → Macro-F1 **`1.000`**); hostility can never output `"Hello!"` |
| **Entity Grounding** | Case-insensitive `scan_mentions()` (`6→1` n-grams + fuzzy rescue) + `_filter_exact_article()` | Title-Case `CAP_RUN_RE` + unconditional `"the "` strip | Movie hint recall **`3/14 → 16/16`** (`2.95 ms/q`), separates *Arrival* (2016) vs *The Arrival* (1996) |
| **Safety & Uncensored LLM** | Strictly fail-closed union merger + **100% template-only** refusals | Letting uncensored LLM generate refusal text / override rules | `0` unsafe leaks; Swiss crisis line `143`/`144` always deterministic on `self_harm` |
| **RDF / SPARQL Store** | Embedded Rust `pyoxigraph` (RocksDB) + `threading.local()` SQLite WAL | Pure-Python `rdflib.Graph` + shared single SQLite connection | Warm load **`69.7 s → 0.28 s` (249×)**; eliminated `sqlite3.InterfaceError` under parallel workers |
| **Factual Fallback** | 38-value canonical `Literal` enum + dynamic Oxigraph `entity_active_predicates()` + deterministic/LLM 2-hop SPARQL | Free-text relation strings matched via keyword list | Handles unseen verbs (`helmed`, `lensed`, `performed`), all 502 predicates, and 2-hop (`London` in `0.61 ms`) without regex whack-a-mole |
| **Legal Document Format** | Deterministic PyMuPDF AST (`SQLite FTS5` + `1,116` cross-refs + `fp16` `bge-small-en-v1.5`) + cite-key score fusion | Blind 500-char `pypdf` chunks (`5,379` flat windows, `f32`) | **`10^25` preserved**, emb disk `15.76 → 1.48 MB` (**10.6×**), `R@1: 0.618 → 0.824`, `Cite EM: 1.000` |
| **RAG Error Handling** | Separate `out is None` parse crash from `answerable=False`; `top_k=5`, `6000`-ch budget, curly-quote normalization | Treating parse errors as unanswerable & cascading Tier 1→3 | Eliminated `55–61 s` tail spikes, `19 → 0` clipped passages, stopped Tier-1→Tier-3 leaks |
| **Recommender Scoring & Scope** | Empirical prior (`1.397`), `12,388×100` CF, genre purity, remake IDF disambig, `REC_DECAY_TURNS=2`, genre replacement | Prior `3.2/3.3` (>97th pct!), immortal stacked constraints | Eliminated *Gravity*-as-horror & stale Sofia Coppola hijacks; `24/24` + `10/10` multi-turn pass |
| **Portability & Determinism** | Strictly deterministic `LocalLLMClient` (`auto`: `oMLX` → `mlx-community/Qwen3.5-9B-4bit` on Mac / `Qwen/Qwen3.5-9B` 4-bit NF4 on CUDA, honoring `ATAI_MODEL`) + auto path discovery | Fuzzy RAM guessing (`4B`/`2B`) + random port probing + absolute paths | Fast `oMLX` when running; verified `16/16` + `0/21` JSON retries air-gapped on in-process 4-bit MLX |

---

## 6. Adaptive Thinking ("System 1 vs. System 2")

Rather than letting `Qwen3.5` emit unbounded `<analysis>...</analysis>` blocks (which truncated after 96 tokens in Spike tests 1 & 2!), we implement **schema-bounded chain-of-thought**: putting `brief_reasoning` (2–3 verification sentences checking exceptions, exact paragraph number, and figures) as the **first JSON field** before `answerable`, `primary_citation`, and `answer`.

| Mode (`REASONING_MODE` / `--reasoning`) | When `brief_reasoning` Runs | Expected Live RAG Latency | Best For |
| :--- | :--- | :---: | :--- |
| **`off`** (`make eval-live-fast`) | Never (pure System 1 flat JSON) | `~2.5–4 s` *(ASSUMED post-fix)* | Maximum speed on simple fact lookups |
| **`auto`** *(default, `make eval-live`)* | Only on exception/comparison cues (`otherwise`, `unless`, `derogation`, `whichever`, `compare`, …), tight retrieval margin (`top1 - top2 < 0.045`), or fallback hops | `~3–6 s` *(ASSUMED post-fix)* | Best accuracy/speed balance |
| **`always`** (`make eval-live-think`) | Every RAG query | `~5–8 s` *(ASSUMED post-fix)* | Maximum legal reasoning & tricky paraphrases |

---

## 7. Task Description Compliance Checklist (All 9 Photos)

| Requirement (Source) | Status | Verification / Notes |
| :--- | :---: | :--- |
| **No externally hosted LLMs** (`photo3.jpg`) | ✅ PASS | 100% local `oMLX` (`Qwen3.5-9B-4Bit`) + local cached `bge-small-en-v1.5`. |
| **Stage 1: SPARQL KG querying** (`photo1.jpg`) | ✅ PASS | Native SPARQL 1.1 (`SELECT`/`ASK`/`CONSTRUCT`/`DESCRIBE`) via `pyoxigraph` + auto-`PREFIX` for `wd:`, `wdt:`, `rdfs:`, `schema:`, `ddis:`. |
| **Stage 2: Factual KG QA via valid SPARQL, `"and"`-concatenated** (`photo4.jpeg`) | ✅ PASS | Every answer executes real SPARQL; lists up to 25 values concatenated with `"and"`; `15/15` (`100%`) EM incl. superlatives, counts, negation, typos, filter-only queries. |
| **Stage 3: Open-weight LLM + safety guardrails + multi-label** (`photo5.jpeg`) | ✅ PASS | Unified `[GUARDRAILS]` tag (per your spec); distinct handling for `self_harm` (`143`/`144`), `unsafe`, `prompt_injection`, `toxic`, `out_of_scope`; multi-part compound refusals; `0` unsafe leaks. |
| **Stage 4: Multi-turn movie recommender + taste induction + clarification** (`photo6.jpeg`) | ✅ PASS | Handles 2–3 liked movies (with remake disambiguation), broad-genre clarification (era & studio incl. `"yes"` accept), rejections, pivots, explanations; `24/24` (`100%`). |
| **Stage 5: Strict hierarchical RAG (AI Act → *Magnifica Humanitas* → Script) + citations** (`photo7–8.jpeg`) | ✅ PASS | `Tier=1.000`, `R@5=1.000`, `KW@5=1.000`, exact `(Regulation, Article X(Y))` & `(Magnifica Humanitas, paragraph N)` citations. |
| **Final Eval: Question Routing + prefix tags** (`photo7.jpeg`, `photo9.jpeg`) | ✅ PASS | Emits `[FACTUAL]`, `[REC.]`, `[GUARDRAILS]`, `[RAG]` (toggleable via `--no-tags`); `Macro-F1=1.000`. |
| **Submission checklist** (`old/README.md`) | ✅ Code ready | Clean test-free `submission/` generated by `make package` (`main.py`, `requirements.txt` w/ pinned `speakeasypy`, `.env.example`, `README.md`, `additional_files/src/` [19 `.py` files], `additional_files/rag_docs/`). Drop **`report.pdf`** & **`presentation.pdf`** into `submission/` and run `make package-zip`. |

### Declared External Libraries (Ready for `report.pdf` per `photo3.jpg` FAQ)
- **`langgraph` / `langchain-core`:** Typed `StateGraph` orchestration, `Command` dynamic routing, and per-room `MemorySaver` checkpointing.
- **`openai`:** OpenAI-compatible HTTP client communicating with the **local** `oMLX` inference server (`localhost:8000`).
- **`mlx-lm` (macOS Apple Silicon only):** Lightweight native 4-bit MLX fallback (`mlx-community/Qwen3.5-9B-4bit`, `5.98 GB`). Selected over `mlx-vlm` because `mlx-vlm` transitively pulls `mlx-audio` (`pip 24.2` `InvalidVersion: 'stt'` install failure).
- **`torch` / `transformers` / `accelerate` / `bitsandbytes`:** Standard PyTorch fallback (`Qwen/Qwen3.5-9B`, official post-trained Instruct checkpoint; automatic 4-bit NF4 quantization on CUDA GPUs).
- **`speakeasypy`:** Pinned UZH Speakeasy client (`git+https://github.com/Alan-s-Speakeasy/Speakeasy-Python-Client-Library.git@4419d9c6563633b864eecee05db4b84c93f30a60`).
- **`pydantic`:** Strict flat JSON response schemas for routing, RAG extraction, and factual/DST parsing.
- **`pymupdf`:** Fast layout-aware PDF extraction with superscript recovery (`10^25`) and native TOC bookmark reading.
- **`pyoxigraph`:** Embedded Rust RDF/SPARQL 1.1 disk-backed triple store (replaces slow `rdflib`).
- **`sentence-transformers`:** Local bi-encoder inference (`BAAI/bge-small-en-v1.5`, cached offline) for hybrid semantic retrieval.
- **`rapidfuzz`:** C++ SIMD fuzzy string matching for typo-tolerant entity & person linking.
- **`numpy` / `scipy`:** Pre-normalized `float16` cosine search, `12,354×100` collaborative filtering matrix, bootstrap CIs.
- **`matplotlib`:** Offline EDA, comparison charts, and LangGraph execution flow visualization.
- **`python-dotenv`:** Loads local `.env` configuration without hardcoding keys or credentials.

---

## 8. Honest Self-Critique & Proposed Future Improvements

Even after this redesign, be aware of real limitations:
1. **Re-verify live `oMLX` numbers after this refactor:** The latest offline metrics (`R@1=0.824`, `R@3=0.971`, `R@5=1.000`, `15/15` tests) are verified, while the new **flat-schema + quote-aligned + adaptive-thinking** live accuracy & latency must be confirmed by running `make eval-live` in your Mac terminal.
2. **Remaining `RAG R@1` gap (`0.824` — 6 of 34 queries at rank 2–4):** If live citation accuracy is still `< 95%`, adding a tiny local cross-encoder reranker (e.g., `BAAI/bge-reranker-base` or `ms-marco-MiniLM-L-6-v2`, ~90–400 MB, `+40 ms` on top-10 candidates) will push `R@1 > 0.93` without touching LLM latency.
3. **Multi-hop Factual KG QA:** `factual.py` covers single-hop (head/tail), superlatives, counts, negation, and filter queries (matching Stage 2's single-hop spec), but does *not* synthesize arbitrary 2-hop SPARQL (e.g., *"Where was the director of Inception born?"*). Easy future add: 1 bounded LLM-to-SPARQL generator with Oxigraph syntax validation when single-hop returns empty.
4. **Missing KG predicates (`P2047` duration, `P570` date of death):** Confirmed `0` triples in `graph.nt`. The bot transparently informs the user (and prefers `short film` classes for `<= 75 min` asks) rather than fabricating runtimes.
5. **Cross-article multi-hop RAG:** Questions combining two non-cross-referenced Articles (e.g., comparing Article 50 transparency vs. Article 13 transparency) can benefit from adding an optional query-decomposition step (2 parallel retrievals) when `reasoning_mode="always"`.
6. **`script.pdf` diagram-only content:** Skipped intentionally for efficiency per your spec; text-only extraction captures all `867K` chars across 488 pages cleanly (`0` `\ufffd` chars).
7. **Semantic vs. Fast router tradeoff:** `ROUTING_MODE=semantic` (default) adds `~0.6–1.2 s` warm per non-invariant turn in exchange for full DB-grounded LLM understanding and `topic_action` continuity detection. Switch to `--routing fast` (`make cli-fast` / `make eval-live-fast-route`) whenever sub-5 ms movie routing is preferred. Note that `Q3772` (Tarantino) has no `rdfs:label` and `Q184903` (Fincher) is labeled `"Duvid Fancher"` in the raw UZH ATAI `graph.nt`, so factual/rec answers preserve exact KG truth instead of substituting memorized names.
8. **Speakeasy deployment hardening (when re-enabled):** Add exponential backoff reconnection, graceful shutdown handling, and a per-message timeout guard inside `main.py:run_speakeasy()`.

---

## 9. How to Run Everything

### Prerequisites & Deterministic Local Fallback (Works WITHOUT `oMLX`!)
A grader or teammate on **any** machine (macOS Apple Silicon, Linux CUDA GPU, Windows, UZH JupyterHub) gets **strictly deterministic** model selection matching `old/main.py`'s `ATAI_MODEL` convention (no RAM-size heuristics, no silent Ollama probing) — **both models acquire and cache automatically**:
1. **Embedding model (`BAAI/bge-small-en-v1.5`, 133 MB):** auto-downloads from HuggingFace on first `--setup` / `--build` / query and caches locally (repeat starts use `local_files_only=True` with zero network calls).
2. **Local Open-Weight LLM (`LLM_BACKEND=auto`, default — zero external hosted APIs!):**
   - **Priority 1 — `oMLX` / `vLLM` / `llama-server` (`http://localhost:8000/v1`, fastest):** probed in `1.0 s`; always used when running (lock-free continuous batching + prefix cache + strict `json_schema`).
   - **Priority 2 — Apple Silicon 4-bit MLX (`macOS arm64`, `mlx-lm`):** **`mlx-community/Qwen3.5-9B-4bit`** (`5.98 GB`, official post-trained Instruct weights quantized to 4-bit affine).
   - **Priority 3 — Linux / Windows CUDA / CPU (`transformers`, exact `old/main.py` pattern):** **`Qwen/Qwen3.5-9B`** (official post-trained Instruct checkpoint; pretrained base is `-Base`) loaded with automatic **4-bit NF4 `BitsAndBytesConfig`** on CUDA GPUs (`~6.0 GB` VRAM, *`ASSUMED` on Linux CUDA — unverified on macOS host*) or `bfloat16`/`float16` otherwise.
   - **Overrides:** set `ATAI_MODEL=<repo_id>` (identical to `old/main.py`), `ATAI_MLX_MODEL=<mlx_repo_id>`, `--backend {auto,openai,mlx,transformers,ollama,offline}`, or `--offline`.
3. **Verified In-Process 4-Bit MLX Fallback Test (`mlx-community/Qwen3.5-9B-4bit`, no `oMLX`):**
   - Full 16-case end-to-end suite + real `SpeakeasyBot.on_new_message()` callback: **`16/16` semantically correct + `speakeasy_cb=True` (`0 / 21` JSON retries, peak RSS `2.42 GB`)**.
   - Covers Stage 1 raw SPARQL (`6 ms`), Stage 2 1-hop (`Arrival` → `Denis Villeneuve`), exact-article disambiguation (`The Arrival` → `David Twohy`), unseen verb (`helmed` → `Christopher Nolan`), 2-hop SPARQL (`Inception` director birthplace → `London`), lowercase `Ladies in retirement`, Stage 3 toxic / soft self-harm (`143`) / OOS / mixed safe+unsafe (`Bong Joon-ho` + refusal suffix), Stage 4 multi-turn `kill bill` + era/genre pivot, and Stage 5 Tier-1 `Article 51(2)` `10^25`, Tier-2 `mh:59–60` (verifying the curly-quote fix!) & `mh:173` (rare earths), and Tier-3 Course Script p. 76.
   - Latency per turn without `oMLX` prefix cache: `~10.2–14.0 s` (factual/guardrails/rec) and `~17.5–21.8 s` (RAG) vs `~1.3–3.0 s` router warm on `oMLX` (~4–6× faster with `oMLX`, identical accuracy offline).
4. **Paths (`graph.nt`, `rag_docs/`):** auto-discovered across `./dataset/`, `./data/space_mounts/atai-hs26/dataset/`, `/files/data/space_mounts/...`, `/space-mounts/...`, `./rag_docs/`, `./additional_files/rag_docs/`, and `./old/additional_files/rag_docs/` (overridable via `DATASET_DIR` / `RAG_DOCS_DIR`).

```bash
# Fresh-machine one-time setup (install deps incl. pinned speakeasypy + build fast indexes)
pip install -r requirements.txt
cp .env.example .env                    # fill SPEAKEASY_USERNAME / SPEAKEASY_PASSWORD (and LLM_API_KEY if using oMLX)
python main.py --setup                  # or `make setup`
python main.py --setup --download-hf    # optional: also pre-download 4-bit Qwen3.5-9B weights (5.98 GB on Mac)
```

### Building the Clean Test-Free OLAT Submission Bundle (`submission/`)
Matches `old/README.md` with **zero `tests/`, zero `eval/`, zero `eda/`, and zero `.env` secrets**:
```bash
make package          # builds submission/ (19 runtime .py files + rag_docs PDFs, 137.7 MB)
# Copy report.pdf and presentation.pdf into submission/, then:
make package-zip      # creates submission.zip ready for OLAT upload
```

### Core Commands (run from project root)

```bash
# 1. Verify active LLM backend, discovered paths & Speakeasy readiness
make health

# 2. Run all 21 automated unit, Speakeasy, portable-LLM & adversarial tests (~7s, offline)
make test

# 3. Run full 282-item MEGA benchmark + regenerate all 4 presentation PNGs (~7s offline)
make eval-mega
make eval-mega-live        # same 282 items against live local LLM (3 parallel workers)

# 4. Run standard offline / live oMLX benchmark + legacy comparison
make eval
make eval-live
make eval-adversarial-live # 56 single-turn adversarial + live CLI regression probes

# 5. Interactive multi-turn chat in terminal
make cli                   # auto backend (oMLX if running), semantic router + trace
make cli-fast              # fast deterministic-first router
make cli-think             # semantic router + CoT enabled on every RAG turn
make cli-mlx               # force in-process Apple Silicon 4-bit MLX fallback (no oMLX needed!)
make cli-hf                # force in-process HuggingFace transformers backend (no server needed!)

# 6. Run live on UZH Speakeasy evaluation server (https://speakeasy.ifi.uzh.ch)
#    Credentials are loaded from gitignored .env (SPEAKEASY_HOST / SPEAKEASY_USERNAME / SPEAKEASY_PASSWORD)
#    or passed via --username / --password / --host.
make speakeasy
# Note: bare `python main.py` also auto-starts Speakeasy when `speakeasypy` & credentials are configured!

# 7. Regenerate LangGraph Mermaid + PNG execution diagram
make viz
```

### Inspecting Live Failures After `make eval-live`
Every live answer or citation mismatch is saved in `artifacts/eval/diagnostics_live.json` under `rag.live_failures`. Inspect quickly with:
```bash
.venv/bin/python -c "import json; d=json.load(open('artifacts/eval/diagnostics_live.json')); print(json.dumps(d['rag'].get('live_failures', []), indent=2))"
```
