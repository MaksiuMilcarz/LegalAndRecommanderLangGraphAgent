# Spec & Plan Section Layout (Inside `STATE.md`)

Append or update these compact sections inside `STATE.md` rather than creating separate `BRIEF.md`, `SPEC.md`, `PLAN.md`, and `FACTS.md` files.

```markdown
# Project State: <Feature / Refactor>

## 1. Goal & Acceptance Tests
- **Outcome (1–2 lines):** <what changes and why>
- **Verifier Command:** `<exact test/lint/build command>`
- **Non-Goals:** <explicitly out of scope>
- **Acceptance Tests:**
  - **AT1:** <exact input/action -> exact verifiable output>
  - **AT2:** ...
- **Decisions / Assumptions:** D1 (<choice + why>); A1 (`ASSUMED`: <default, revisit if ...>)

## 2. Execution Plan
- **First decisive check:** <cheapest failing test>
- **Kill criterion:** <condition to stop & re-plan>

| ID | Task | Write Scope | Depends On | Verify Command |
|---|---|---|---|---|
| T1 | <verb phrase> | `path/a` | — | `<cmd>` |
| T2 | <verb phrase> | `path/b` | T1 | `<cmd>` |
```
