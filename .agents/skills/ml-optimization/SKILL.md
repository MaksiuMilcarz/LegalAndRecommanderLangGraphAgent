---
name: ml-optimization
description: Use when optimizing a quantitative metric on an ALREADY WORKING ML, prompt, RL, or algorithmic pipeline via fast deterministic replay oracles, metric archaeology, paired bootstrap statistics, and dual structure/parameter search loops. Do NOT use for from-scratch problem/data discovery (start with zero-to-one-problem-solving) or ordinary software engineering tasks.
---

# ML & Hyperparameter Optimization (`ml-optimization`)

A closed-loop scientific optimizer for pushing metrics under compute/time constraints. **Not a grid-search wrapper**: parameter sweeps are the *bottom* lever of a higher-ROI structural search stack.

Uses unified `STATE.md` (for metric decomposition, data policy, and top structural ideas) plus `LEDGER.jsonl` / auto-generated `RUNS.md` via `scripts/ledger.py`.

---

## Dual Nested Loop

```text
OUTER LOOP (Structure / Ideas) — high leverage (reserve 20–40% budget)
  metric archaeology -> replay oracle -> baseline -> loss/oracle-gap diagnosis
        -> mechanism hypothesis -> cheapest probe -> re-architect
                                       │
INNER LOOP (Parameters / Schedules) — cheap, saturating
  paired batch sweep -> paired CI vs MDE (scripts/ledger.py) -> keep winner -> freeze
                                       │
VERIFICATION LOOP (Load verify-and-ship)
  rebuild canonical artifact -> exact grader on fresh holdout -> residual risk -> ship
```

**Economic rule:** Choose the next experiment maximizing `(expected_gain × confidence) / cost`.

---

## Workspace Layout (Minimal — Zero File Sprawl)

Run `python3 .agents/skills/ml-optimization/scripts/ledger.py init <dir>` to scaffold:
- `STATE.md` — holds objective, data/legitimacy policy, metric ceiling/floor breakdown, and prioritized structural idea shortlist.
- `LEDGER.jsonl` — append-only, hashed experiment log (write via `scripts/ledger.py log`).
- `RUNS.md` — auto-generated leaderboard table (`scripts/ledger.py summary`; never hand-edit).
- `work/{harness,variants,logs,artifacts}` — frozen replay oracle, programmatic variants, raw logs on disk.

---

## Six-Phase Flow

### Phase 0 — Frame & Metric Archaeology
1. Record the **data & legitimacy policy** (dev vs. holdout; allowed vs. forbidden) in `STATE.md` *before* touching data.
2. Read or probe the exact scoring function. Decompose into additive terms (rewards, penalties, indicators) and record theoretical ceiling, irreducible floors, and **which term has headroom** in `STATE.md`.
   - Deep guide: [references/metric-and-oracle.md](references/metric-and-oracle.md)

### Phase 1 — Build & Freeze the Replay Oracle
1. Build a fast, deterministic local replay harness matching the real grader (protocol, RNG seeds, preprocessing, metric formula) that outputs **per-example scores + failure terms** as JSON.
2. Differential-test against the real grader (`max |Δ| ≤ 1e-6` or documented tolerance) and freeze its hash. **Never weaken or modify the frozen harness to inflate scores.**
3. Set up a **multi-fidelity ladder** (`smoke` → `pilot` → `dev` → `holdout` → `final`). Validate proxy rank correlation once; ban unvalidated proxies.

### Phase 2 — Baseline, Noise Floor & Diagnosis (Before Tuning)
1. Run an end-to-end baseline first and log it with `scripts/ledger.py log`.
2. Measure the **noise floor / MDE** using `scripts/ledger.py compare --noise-floor` (handles both stochastic multi-run variance AND deterministic finite-sample SE!).
3. Decompose loss by **metric contribution** (crashes → hard constraints → oracle-gap/reachability → decision rule → estimation error → irreducible floor) and route to **Structure Loop** vs. **Parameter Loop** vs. **Stop**.

### Phase 3 — Structural Search Loop (Protect 20–40% Budget)
Attack the **Leverage Ladder** top-down before grinding knobs:
1. Metric archaeology & objective reformulation
2. Generative-process invariants & cross-signal denoising
3. Oracle-gap & worst-K tail analysis (pair visuals with JSON digests)
4. Problem decomposition / feature or target transform
5. Model class / inductive bias
6. Metric-aware decision rule / calibration / post-processing
7. Algorithm / schedule / curriculum
8. Parameters (inner loop)

Test each structural idea with the **cheapest single-variable probe**, pre-registering expected effect. Re-express any diagnostic insight using *only* permitted inference inputs.
- Deep guide: [references/structural-search.md](references/structural-search.md)

### Phase 4 — Batched Parameter Search & Paired Statistics
1. Generate variants **programmatically** from one canonical base + override dict (never manual deliverable forks).
2. Run **paired batches** (identical tasks, splits, seeds) in one parallel program; write raw logs to `work/logs/<id>.txt`, ingest via `scripts/ledger.py`.
3. Decide statistically via `scripts/ledger.py compare`:
   - **KEEP** iff `paired_gain_mean > max(MDE, min_effect)` AND `ci95_low > 0` AND zero hard-constraint regressions AND acceptable tail behavior.
   - Confirm finalists on untouched holdout / ≥2 independent draws before freezing.
   - Recommend a **fresh chat (`/clear`)** between major structural rounds so context stays crisp.
- Deep guide: [references/experimental-stats.md](references/experimental-stats.md)

### Phase 5 — Stopping Rule & Final Ship
- **Stop** when `expected_gain < max(MDE, round_cost)` or remaining gap equals irreducible floors (`practical_optimum = ceiling − irreducible_floors`).
- Rebuild cleanly from canonical base + winning config, then load `.agents/skills/verify-and-ship/SKILL.md` for final grading verification and residual-risk reporting.

---

## References & Tooling (Load On Demand)
- Metric archaeology, oracle harness & multi-fidelity: [references/metric-and-oracle.md](references/metric-and-oracle.md)
- Structural search playbook & legitimacy filter: [references/structural-search.md](references/structural-search.md)
- Paired stats, MDE, search strategies & stopping: [references/experimental-stats.md](references/experimental-stats.md)
- Domain transfer matrix: [references/domain-matrix.md](references/domain-matrix.md)
- Deterministic ledger & paired bootstrap CLI: `python3 .agents/skills/ml-optimization/scripts/ledger.py --help`
