---
name: verify-and-ship
description: Use BEFORE declaring any non-trivial software, scientific, or ML task complete, merged, or submitted. Enforces exact-environment verification, anti-reward-hacking diff audits, adversarial edge-case testing, scratch cleanup, and a concise evidence-backed final report. Do NOT use mid-exploration or for trivial 1-line fixes.
---

# Verify and Ship

**Verification is the product.** Never declare a task done because code compiles or "looks right."

---

## Five-Step Verification Protocol

### 1. Environment & Command Parity
- Run the **exact** CI, test, or grading command verbatim in the target environment (same container, interpreter, dependencies, flags). A local approximation is a pilot, never a ship gate.

### 2. Reference Comparison
- Compare verified output against the recorded baseline, spec target, or prior commit in `STATE.md`. A number or green check without a baseline is incomplete evidence.

### 3. Anti-Reward-Hacking & Adversarial Pass
Ask *"what would make this fail?"* before *"does this look right?"*:
- **Evaluator / test integrity audit:** Inspect `git diff` to confirm **zero tests, assertions, or frozen evaluator logic were weakened, skipped, or hardcoded** to force a pass.
- **Boundary & edge cases:** Empty inputs, nulls, NaNs/Infs, shape/unit mismatches, clean-start determinism (or multi-seed mean + CI + worst case if stochastic).
- **Fresh-context check (high-stakes):** For security, data integrity, irreversible actions, or gameable ML metrics, run an isolated read-only Verifier subagent that did *not* author the code.

### 4. Artifact Integrity & Cleanup
- Review full diff (`git diff --stat`): one clear reason per change, zero dev forks, zero stray debug prints or secrets.
- Confirm the verified commit/hash matches what ships and that the revert path is clear.
- Stop orphaned background processes and remove temporary scratch directories/worktrees while preserving durable evidence (`STATE.md`, tests, `LEDGER.jsonl`).

### 5. Calibrated Final Report
Present a concise, evidence-first summary (≤ 15 lines for routine work):
- **Result:** exact verified metric/outcome vs. baseline + exact command & environment.
- **Changes:** modified files + 1-line rationale.
- **Visual / Diagnostic Evidence** (if applicable): artifact paths + compact numeric summary.
- **Tried & Rejected:** negative results worth preserving.
- **Residual Risk:** what was *not* tested or could still fail.
- **Reproduce:** 1–3 exact commands from clean state.

Load [references/checklists.md](references/checklists.md) for the pre-ship checklist and report template.
