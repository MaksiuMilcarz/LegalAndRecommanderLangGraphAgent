---
name: long-running-harness
description: Use ONLY when a project spans multiple sessions or context windows and requires durable handoff state (`STATE.md` + optional `features.json`) and clean git checkpoints to prevent context rot or premature victory. Do NOT use for single-session tasks.
---

# Long-Running Harness (Multi-Session Continuity)

Solves the **shift-work problem** across fresh chats (`/clear`) in Gemini or DeepSeek (DSH): every new session recovers full context from **one `STATE.md` file** + `git log` + optional `features.json` in <60 seconds.

---

## Session 0 — Initialize Once
1. Confirm git is clean with a working fast smoke command (`make smoke` or exact CLI).
2. Create `STATE.md` (goal, smoke/test commands, known gotchas, backlog).
3. If building many discrete features (>5), add `features.json` where every item starts `"passes": false` (default-fail contract). Never flip `"passes": true` without executing its verification command.
4. Commit the clean baseline.

---

## Sessions 1..N — Fresh-Context Worker Loop

### 1. Cold-Start Re-Orientation (First Turn Only)
In **one** batched step:
- Read `STATE.md` (and incomplete items in `features.json`, if present).
- Run `git status --short && git log --oneline -n 5`.
- Run the fast smoke test. **If broken, fix the regression first** before starting new work.

### 2. Pick Exactly ONE Verified Increment
- Pick the highest-priority incomplete task/feature whose dependencies pass.
- Do not try to finish the entire backlog in one context window.

### 3. Build & Verify (No Reward Hacking)
- Write or run the failing test / sanity check first.
- Implement the minimal change to pass. **Never weaken or delete existing tests to make them pass.**
- Run both the feature check and regression suite.

### 4. Clean Checkpoint & Handoff
- Update `STATE.md` (`## History & Decisions`, ≤8 lines): what shipped, exact command + result, commit SHA, gotchas not to re-derive, and exact next task.
- Update `features.json` (if used) with `"passes": true` + commit SHA.
- Leave a **clean git commit** (`feat(F03): ...`). Prompt the user to start a **fresh chat (`/clear`)** for the next increment.

Load [references/handoff-templates.md](references/handoff-templates.md) only when creating `features.json`.
