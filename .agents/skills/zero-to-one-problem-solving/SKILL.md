---
name: zero-to-one-problem-solving
description: Use ONLY when starting a complex, unfamiliar, or open-ended scientific, ML, MRI, neuroscience, RF/signal, VLM, vision, or robotics project from scratch that requires alignment, data/EDA understanding, a minimal vertical slice, and visual error analysis. Do NOT use for small fixes, existing-repo features (use spec-and-plan), or metric-pushing on an already-working pipeline (use ml-optimization).
---

# Zero-to-One Complex Problem Solving

A domain-agnostic scientific engineering loop for hard from-scratch problems that keeps **understanding high**, **complexity minimal**, and **state consolidated in ONE living file (`STATE.md`)**.

> **IRON RULE — ALIGN BEFORE CODE:** Never start by writing solution code or scaffolding a large architecture. Begin with conversation, data/domain understanding, and explicit alignment on Iteration 1.
> **SPIKE ESCAPE HATCH:** If one binary technical unknown could kill the project before you even begin (e.g., *"Can this VLM parse MRI orientation?"* or *"Does this driver run here?"*), run a **15-minute disposable Spike** in `/tmp`, answer yes/no, delete the spike, then enter Stage 0.

---

## The 7-Stage Loop (With Intentional Context Resets)

```text
SESSION A (Align & Explore):  [0. Charter] ─(GATE)─► [1. Data & EDA] ─► [2. Grill-Me Spec] ─(GATE)─► write STATE.md
                                                                                                            │
                                                                         ──► RECOMMEND /clear (fresh chat) ─┘
SESSION B (Build & Verify):   [3. Vertical Slice Plan] ─► [4. Build + Sanity Proofs] ─► [5. Eval + Visual/JSON Error Analysis]
                                                                                                            │
SESSION C (Reflect & Pivot):  [6. Review with Human -> Prune Dead Code -> Next Iter / Data Pivot / Hand off to ml-optimization]
```

### Stage 0 — Conversation & Charter (NO CODE YET)
Have a short, sharp dialogue before writing any code:
1. Clarify the **core question / mapping** (`input -> output`, units, physical/math invariants).
2. Name the **trivial baseline**, Iteration 1 success signal, and **explicit non-goals**.
3. Surface the **top 2–3 riskiest unknowns** that could invalidate the idea early.
4. Capture this in `## Goal & Constraints` of `STATE.md` (≤15 lines) and confirm with the user.

### Stage 1 — Data / Environment Discovery & Reusable EDA Module (`src/eda/`)
*"Become one with the data"* before designing any model or solver:
1. **Select or construct data:** Real dataset, sensor stream, simulator, or **synthetic known-truth proxy** if real data is scarce.
2. **Define what it IS and IS NOT:** Modality, units, sampling rate/spacing, coordinate frames, noise floor, confounders, **leakage axis** (subject/session/time/scene), and hard limitations.
3. **Build a lightweight EDA module** (`src/eda/inspect_data.py` — the *only* code written in discovery):
   - Print a **≤2 KB machine-readable summary** (shapes, dtypes, ranges, NaN/Inf/constant checks, split/leakage audit) so text-only models (e.g., DeepSeek in DSH) have exact numbers.
   - Save **native-modality visual montages** to `artifacts/eda/` (MRI slices + k-space, RF/EEG spectrograms, VLM grids, robot trajectories) and ask the human (or multimodal agent) to inspect them.
4. Record verified findings in `## Data & Verified Facts` of `STATE.md`.
   - Domain EDA & silent-failure traps: [references/domain-playbooks.md](references/domain-playbooks.md)

### Stage 2 — Interactive Spec Alignment ("Grill-Me" Gate)
Now that both human and agent have seen the actual data and its flaws, align on **only the current iteration**:
- Ask **one crisp decision at a time**, leading with a recommended option + tradeoff.
- Put enticing "Iteration 2+" ideas into the **Parking Lot** inside `STATE.md`.
- Lock: single new ingredient, exact I/O contract, trivial baseline, primary metric + native visual diagnostics, `make smoke` / `make eval` command, and **kill criterion**.
- **HARD ALIGNMENT GATE:** Present a ≤12-line summary of `## Current Iteration` in `STATE.md` and get explicit approval.
- **Context Reset:** Once approved, tell the user: *"Spec is locked in `STATE.md`. Start a fresh chat (`/clear`) if you want a clean context window for building Iteration N."*

### Stage 3 — Minimal Vertical Slice Plan (Tracer Bullet)
Design the **simplest end-to-end path** connecting raw data → representation → solver/model → eval → visual + text digest:
- Narrow seams: `data -> repr -> solver -> eval -> viz`.
- **Anti-complexity rules:** No premature frameworks, distributed infra, or custom losses yet. Introduce **one new ingredient per iteration**.
- Expose tiny reproducible entry points (`Makefile` or CLI flags: `smoke` on 1–5% data, `eval` on full dev split).

### Stage 4 — Clean Implementation & Mandatory Sanity Proofs
Implement cleanly (fixed seeds, config-driven) and pass **all 4 sanity checks** before trusting any metric:
1. **Input-at-boundary check:** Save/print stats + visual of the exact array/signal right before it enters the solver (catches silent normalization, transpose, or unit bugs).
2. **Domain / physics invariants:** Bounds, conservation laws, coordinate conventions, zero NaN/Inf.
3. **Zero-complexity / memorization proof:**
   - *ML / DL:* Overfit 1 small batch to ~0 loss.
   - *Scientific / Signal / Robotics:* Recover a known analytical or synthetic ground truth cleanly.
4. **Trivial baseline:** Score a dead-simple baseline (constant, linear, classical heuristic) on the exact same split.

### Stage 5 — Evaluate, Visualize & Native Error Analysis
Aggregate metrics hide silent failures:
1. Slice metrics across key regimes (subject/scanner, SNR, class, terrain/speed, length).
2. Generate **both**:
   - **Native failure visuals** of the **worst-K examples** saved to `artifacts/iter_NN/` (residual maps, spectrograms, image-text grids, rollout plots), **AND**
   - **Compact JSON/text diagnostic digest** (worst-K table, percentile breakdown, slice deltas) printed cleanly so text-only models (DeepSeek/DSH) never hallucinate visual contents—and explicitly ask the human to inspect the rendered PNGs.
3. Build a ranked **Error Taxonomy** (% of gap from data/artifacts vs. representation vs. physics/model bias vs. optimization vs. irreducible noise).

### Stage 6 — Reflect, Prune Complexity & Iterate
Append a concise 5–8 line summary to `## History & Decisions` in `STATE.md` (metric vs. baseline, #1 failure bucket, what was confirmed/falsified, commit SHA), **delete dead code/flags**, and decide with the user:
- **Rethink data / representation:** Return to **Stage 1/2**.
- **Next thin iteration:** Run `project_init.py next-iter` to snapshot `STATE.md`, pick the *single* highest-leverage fix for the #1 failure bucket, and re-align at **Stage 2**.
- **Metric optimization:** Core representation is solid → hand off to `.agents/skills/ml-optimization/SKILL.md`.
- **Ship:** Finalize via `.agents/skills/verify-and-ship/SKILL.md`.

---

## Tooling & References (Load On Demand)
- Single-file `STATE.md` template: [references/templates.md](references/templates.md)
- Domain playbooks (Neuro, MRI, RF, VLM, Robotics): [references/domain-playbooks.md](references/domain-playbooks.md)
- Iteration helper CLI: `python3 .agents/skills/zero-to-one-problem-solving/scripts/project_init.py --help`
