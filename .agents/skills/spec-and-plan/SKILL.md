---
name: spec-and-plan
description: Use when requirements in an EXISTING codebase are vague, multi-file, or high-risk and need executable acceptance tests, write scopes, and kill criteria before editing. Do NOT use for small single-file fixes or for complex from-scratch scientific/ML/data projects (use zero-to-one-problem-solving instead).
---

# Spec and Plan (Existing Repositories)

Turn ambiguous intent in an existing codebase into executable acceptance tests and a tight execution plan inside `STATE.md` before writing production code.

---

## Phase 1: Codebase Recon (5-Minute Cap, Read-Only)
1. Inspect existing entry points, tests, build/lint commands, and recent git commits.
2. Name the **2–3 decisive unknowns** whose answers would change the design.
3. Run the cheapest read-only probes and record verified paths/facts in `STATE.md`.

---

## Phase 2: Requirements Grilling (Only When Ambiguous)
1. **One decision at a time** — never dump a multi-question form.
2. **Lead with a recommendation** — Option A (recommended) + rationale vs. Option B + tradeoff.
3. **Convert answers into executable acceptance tests (`AT1..ATn`).** Untestable wishes are preferences, not requirements.
4. **Do not block on minor unknowns** — pick a sensible default, tag `ASSUMED`, and move on.
5. **Alignment Gate:** Summarize the agreed spec & non-goals in ≤10 lines inside `STATE.md` and get approval before editing.

---

## Phase 3: Tight Execution Plan & Context Reset
Record a compact task list in `STATE.md` with:
- **First decisive check:** Cheapest failing test or probe that validates/falsifies the design early.
- **Small incremental tasks (`T1..Tn`):** Disjoint file write scope + exact verification command + kill criterion.
- **Context Reset:** For large features, once `STATE.md` is approved, prompt the user to start a fresh chat (`/clear`) so implementation starts with a clean context window.

Load [references/templates.md](references/templates.md) only if you need the compact `STATE.md` spec/plan layout.
