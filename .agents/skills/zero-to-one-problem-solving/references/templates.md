# Unified Living State Template (`STATE.md`)

Use **ONE** living `STATE.md` file per project instead of maintaining separate `CHARTER.md`, `DATA_CARD.md`, `SPEC.md`, `PLAN.md`, and `PROGRESS.md` files. Fill sections progressively as you reach each stage (never leave stale `<placeholder>` lines behind).

```markdown
# Project State: <Project Name>

## 1. Goal & Constraints (Stage 0)
- **Domain & Mapping:** <input -> output, units, physical/math invariants>
- **Trivial Baseline:** <simplest benchmark to beat>
- **Verifier Commands:** smoke `<cmd>` | eval `<cmd>`
- **Explicit Non-Goals:** <out of scope now>
- **Top Riskiest Unknowns:** (1) ... (2) ... (3) ...
- **Data / Legitimacy Policy:** <dev vs holdout rules; allowed vs forbidden>

## 2. Data & Verified Facts (Stage 1 — Update Only With Evidence)
- **Source & Version:** <dataset / sensor / simulator> | **EDA:** `python3 src/eda/inspect_data.py` -> `artifacts/eda/`
- **What Data IS:** <modality, shape, dtype, units, N samples, label provenance>
- **What Data IS NOT:** <missing regimes, artifacts, confounders, hard limits>
- **Leakage Axis (MUST split by):** <subject / session / time / scene>
- **Verified Findings:** <NaN/Inf counts, outliers, class/SNR balance, key gotchas>

## 3. Current Iteration — Iter <NN>: <Short Goal> (Stage 2)
- **Status:** aligning | building | evaluating | complete
- **Single New Ingredient:** <the ONE major change this iteration>
- **Hypothesis:** <If X, metric/behavior Y changes by Z because ...>
- **I/O Contract:** `<input shape/units> -> <output shape/units>`
- **Sanity Gates:** boundary input check + <overfit-1-batch | synthetic truth> + invariants
- **Visual & Digest Outputs:** `artifacts/iter_<NN>/` (PNGs + `diagnostics.json`)
- **Kill Criterion:** <numeric/behavioral condition that stops this direction>
- **Parking Lot (Deferred):** <good ideas explicitly NOT built in this iteration>

## 4. History & Decisions (Append 5–8 Lines Per Completed Iteration)
- **Iter 01 (`<commit-sha>`):** <what we built> | Metric: `<val>` (baseline `<base>`, delta `<+/-x>`) | Sanity: PASS | Top failure bucket: <X% cause> | Learned/Falsified: <1 line> | Pruned: <dead code removed> | Next: <Iter 02 goal>
```
