# System Explanation, Architecture, Critical Review & Run Guide

**Project:** UZH ATAI HS26 — Hybrid Conversational Agent (Movie Knowledge Graph + Safety Guardrails + Multi-Turn Recommender + Hierarchical Legal/Ethics RAG)  
**Target Hardware:** Apple M4 Pro, **24 GiB unified memory**  
**Local LLM Backend:** `oMLX` (`http://localhost:8000/v1`) serving `Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED-mlx-4Bit`  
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
│   ├── config.py                # Env-driven Settings (LLM URL/model, reasoning_mode, context budget, paths)
│   ├── llm_client.py            # Lock-free OpenAI-compat oMLX client (strips <analysis>/<think>, retries tracked)
│   ├── guardrails/
│   │   └── policy.py            # Fail-closed dual-domain guardrails + multi-part compound refusals + 143/144 crisis line
│   ├── rag/
│   │   ├── parser.py            # Deterministic PyMuPDF Hierarchical Legal AST parser (recovers 10^25, joins soft wraps)
│   │   ├── store.py             # Content-SHA256 SQLite (FTS5 + cross-refs) + float16 BGE vectors (local-cache-first)
│   │   ├── retriever.py         # Cite-key-aggregated hybrid score fusion (dense + BM25 + RRF) + strict 3-tier order
│   │   └── pipeline.py          # Qwen3.5 flat-JSON extractor + adaptive CoT + quote-aligned citation/exponent verifier
│   ├── kg/
│   │   ├── store.py             # Rust pyoxigraph RocksDB store + SQLite FTS5 + dense 12,354x100 CF matrix
│   │   ├── factual.py           # Stage 1 raw SPARQL (auto-PREFIX) + Stage 2 NL-to-SPARQL + filter queries + LLM fallback
│   │   └── recommender.py       # Stage 4 multi-turn recommender (remake disambig, cross-role link, genre purity, CF)
│   ├── graph/
│   │   ├── state.py             # JSON-serializable AgentState TypedDict + flat GateDecision Pydantic schema
│   │   ├── agent.py             # Master LangGraph 1.2 StateGraph + Command routing + MemorySaver + per-room locks
│   │   └── visualize.py         # Exports compiled Mermaid (.mmd) and annotated PNG diagram
│   ├── eda/
│   │   └── inspect_data.py      # Stage 1 reusable data EDA script -> artifacts/eda/
│   └── eval/
│       ├── datasets.py          # Disjoint 3-way split: Regression / Dev / Blind Holdout (zero overlap w/ prompt examples)
│       └── run_eval.py          # Unified offline & concurrent live eval + legacy comparison + chart generator
├── tests/
│   └── test_sanity.py           # 15 automated unit, invariant, adversarial & mocked-LLM LangGraph tests
├── build_cache/                 # Gitignored pre-built fast local indexes (oxigraph_store, legal_kb.sqlite, etc.)
├── artifacts/                   # Gitignored charts, diagrams & JSON diagnostics
├── data/                        # Gitignored raw ATAI HS26 dataset (graph.nt + CSVs)
└── old/                         # Preserved original submission (renamed from "Final Project Submission")
```

*(Removed redundant `src/rag/build_index.py` and `src/kg/build_index.py` — consolidated into `main.py --build [--rag-only | --kg-only]`.)*

---

## 4. Deep Dive: How Each Component Works

### 4.1 `pre_route` + `unified_gate` (Hybrid Routing)
Legacy `old/main.py` ran up to **4 sequential LLM calls per turn** (movie-only guardrails → RAG rescue router → DST → NLG) and held a single global `threading.Lock()` across all chatrooms.

Our LangGraph design routes dynamically via typed `Command(update=..., goto=...)`:
1. **`pre_route` (`< 2 ms`, 0 LLM calls):**
   - Raw SPARQL queries (`SELECT`/`ASK`/`CONSTRUCT`/`DESCRIBE`) → immediately to `factual`.
   - Known movie titles (`Kill Bill`, `No Country for Old Men`, `Scream`) are masked before safety regexes run.
   - **Self-harm** immediately routes to `guardrails` → Swiss crisis lines **143 / 144** (overrides everything).
   - Pure off-topic / unsafe / injection / toxic without any domain signal → blocked immediately (`< 1 ms`).
   - Clear unambiguous RAG, factual movie, or recommendation turns (including active dialogue follow-ups like `"90s"`, `"after 2000"`, `"I already watched all of them"`, `"Actually, I'd prefer something starring Clint Eastwood"`) skip the LLM gate completely.
2. **`unified_gate` (~1.5 s warm, 1 LLM call):**
   - Invoked **only** on ambiguous, overlapping (`"AI-generated actors"` vs `"Ex Machina"`), suspicious, or compound/mixed inputs (`"You stupid bot, what is Article 99(3)?"`).
   - Combines safety classification + route selection + safe clause extraction into **one flat Pydantic JSON call** (`GateDecision`), then merges labels **fail-closed** (`refusals = rule_labels ∪ llm_labels`).
3. **Concurrency:** Uses **per-room locks only** (keeps messages in the same chatroom ordered, while different rooms run concurrently and feed `oMLX`'s continuous batching!).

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
- **Factual QA (`factual.py`):** Deterministic single-hop + multi-value (`"and"`-joined, up to `25` items) + superlatives (`earliest`/`latest`) + `COUNT` + negation (`except X`) + standalone year/rating filter queries + graceful messaging for missing predicates (`P2047` duration & `P570` death date both have `0` triples in `graph.nt`), falling back to `Qwen3.5` structured parse on unusual phrasings.
- **Recommender (`recommender.py`):**
  - **Empirical Bayesian rating prior (`1.3969` median)** replacing legacy's broken `3.2/3.3` (>97th percentile!).
  - **Dense `12,354 × 100` cosine CF matrix (`1.1 MB`)** computed in `< 0.2 ms` (using all 100 synthetic users in `user_ratings.csv`).
  - **Genre purity + `ddis:tag` corroboration + `user_comments.csv` sentiment** (eliminates *Gravity* and *Black Swan* from 2010s horror → returns *Mama (2013)*, *Evil Dead (2013)*, *Oculus (2013)* with **zero hardcoded titles**!).
  - **Joint IDF-maximizing homonym disambiguation** across liked seed movies (automatically picks *Marie Antoinette (2006)* over *1938* when paired with *Grand Budapest Hotel* & *Barry Lyndon*!).
  - **Cross-role person rescue** across all 9 `PERSON_PREDS` (even `"actor": "Gustavo Santaolalla"` resolves to `composer P86`).
  - **State-machine bug immunity:** guards against phantom `accept_pivot` echoing, empty-reject generic dumps, stale constraint bleed, clarification resets, `vs.` title truncation, and accepts `"yes"` on studio clarifications.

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
| **Submission checklist** (`old/README.md`) | ⚠️ Partial | `main.py` ✅, `requirements.txt` ✅, `src/` ✅. Still pending for OLAT `.zip`: **`report.pdf`**, **`presentation.pdf`**, and enabling **`--speakeasy`** with env credentials. |

### Declared External Libraries (Ready for `report.pdf` per `photo3.jpg` FAQ)
- **`langgraph` / `langchain-core`:** Typed `StateGraph` orchestration, `Command` dynamic routing, and per-room `MemorySaver` checkpointing.
- **`openai`:** OpenAI-compatible HTTP client communicating with the **local** `oMLX` inference server (`localhost:8000`).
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
7. **Deterministic `pre_route` edge cases:** Because `pre_route` fast-paths obvious patterns to avoid LLM latency, adversarial *benign-looking* paraphrases that mix unusual wording should be tested in your real class/peer interactions. Setting a wider trigger to `unified_gate` trades ~1.5 s latency for extra semantic flexibility.
8. **Speakeasy deployment hardening (when re-enabled):** Add exponential backoff reconnection, graceful shutdown handling, and a per-message timeout guard inside `main.py:run_speakeasy()`.

---

## 9. How to Run Everything

### Prerequisites
1. Make sure **`oMLX`** is running on `http://localhost:8000/v1` with `Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED-mlx-4Bit` loaded.
2. `.env` already exists (gitignored). See [`.env.example`](.env.example) for tunable keys (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `REASONING_MODE`, `RAG_TOP_K`, `RAG_MAX_CONTEXT_CHARS`).
3. Indexes in `build_cache/` are **already pre-built**. Only run `make build` if you swap PDFs or `graph.nt`.

### Core Commands (run from project root)

```bash
# 1. Verify oMLX connection & loaded model
make health

# 2. Run all 15 automated unit, invariant & adversarial tests (~0.8s, offline)
make test

# 3. Run full offline benchmark + legacy comparison (~4s)
make eval

# 4. Run FULL LIVE oMLX benchmark (3 parallel workers, adaptive CoT, live progress, ~1-2 min!)
make eval-live

# 5. Compare thinking modes head-to-head on live oMLX (results logged to LEDGER.jsonl!)
make eval-live-fast    # REASONING_MODE=off    (fastest)
make eval-live-think   # REASONING_MODE=always (deepest reasoning)

# 6. Interactive multi-turn chat in terminal (with latency/token/thinking trace)
make cli
make cli-think         # same, with CoT enabled on every RAG turn

# 7. Ask a single question with full JSON trace
.venv/bin/python main.py --ask "If an Annex III AI system would otherwise not be high-risk, when must it still be treated as high-risk?" --trace

# 8. Ask with explicit reasoning mode or offline mode
.venv/bin/python main.py --ask "What kinds of population data are compared to rare earths?" --reasoning always --trace
.venv/bin/python main.py --offline --ask "Who directed 'Inceptoin'?" --trace

# 9. Regenerate LangGraph Mermaid + PNG visualization
make viz

# 10. Rebuild offline indexes from scratch (only if documents/KG change)
make build             # rebuild both Legal KB + Oxigraph KG
make build-rag         # rebuild Legal KB only
make build-kg          # rebuild Oxigraph KG only

# 11. Re-run Stage 1 dataset EDA
make eda

# 12. (Later) Connect to Speakeasy evaluation server
export SPEAKEASY_USERNAME="your_bot_user"
export SPEAKEASY_PASSWORD="your_bot_password"
.venv/bin/python main.py --speakeasy
```

### Inspecting Live Failures After `make eval-live`
Every live answer or citation mismatch is saved in `artifacts/eval/diagnostics_live.json` under `rag.live_failures`. Inspect quickly with:
```bash
.venv/bin/python -c "import json; d=json.load(open('artifacts/eval/diagnostics_live.json')); print(json.dumps(d['rag'].get('live_failures', []), indent=2))"
```
