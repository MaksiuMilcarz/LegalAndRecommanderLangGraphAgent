---
name: multi-agent-orchestration
description: Use ONLY when a task genuinely parallelizes across >=2 independent disjoint scopes (such as rival approaches in separate git worktrees) or requires a fresh-context independent verifier/red-team. Do NOT use for sequential or small tasks—default is a single agent.
---

# Multi-Agent Orchestration

**Default staff is ONE agent (Lead).** Every spawned worker adds coordination overhead. Spawn another agent only when it buys real parallelism, noise isolation, or fresh-context independence.

---

## Pre-Spawn Gate (All 3 Must Be Crisp)
1. **Unique value:** Why can't the Lead do this cleanly in 1–2 turns directly?
2. **Disjoint write scope:** Exact exclusive file paths, read-only access, **or an isolated `git worktree`** (`git worktree add ../wt-<name> -b exp/<name>`). Overlapping write scopes are a planning bug.
3. **Contracted deliverable:** Exact output path/format and a **≤15-line report**.

If any answer is vague, **do not spawn**.

---

## High-ROI Patterns (Gemini & DeepSeek / DSH)

Cap active concurrency at **≤ 4** workers (unless running pure parallel eval harnesses).

| Pattern / Role | When to Use | Access | Deliverable |
|---|---|---|---|
| **Recon Scout** | Broad search that would pollute main context | Read-only | ≤15-line digest with exact paths/counts |
| **Parallel Worktree Explorers** | Testing 2–3 rival approaches (e.g., classical vs. learned baseline) simultaneously | Isolated `git worktree` per worker | Working branch + exact eval number + diff summary |
| **Harness / Test Builder** | Building an independent verifier or replay oracle | Scoped write (`tests/`, `work/harness/`) | Runnable verifier + baseline reference check |
| **Independent Verifier / Red-Team** | High-stakes ship, gameable metric, or "too good to be true" result | Read-only + command execution (**fresh context!**) | `PASS/FAIL` verdict + anti-reward-hacking check + residual risks |

---

## Operating Rules
1. **Pass the shared brief verbatim:** Include a 10–15 line excerpt from `STATE.md` plus a **"Facts already established — DO NOT re-derive"** list.
2. **Fresh context by default:** Spawn fresh-context subagents to absorb noise and prevent confirmation bias. Fork conversation history only when deep prior dialogue is essential.
3. **One writer per scope; Lead owns integration:** Workers never edit the final deliverable unless exclusively assigned. Clean up temporary worktrees (`git worktree remove`) after merging or rejecting winners.
4. **No duplicate heavy compute & no polling:** One worker produces shared heavy artifacts; wait at phase gates and cancel obsolete workers immediately.
5. **Verify worker claims:** Treat subagent summaries as untrusted until verified against command outputs or diffs.

Load [references/spawn-contract.md](references/spawn-contract.md) for the copy-paste spawn prompt template.
