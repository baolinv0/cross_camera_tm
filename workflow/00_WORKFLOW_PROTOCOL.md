# Auto Freeze v3.0 Workflow Protocol

Status: `ACTIVE`  
Version: `3.0.0`

## State machine

```text
Work discussion
→ READY_FOR_APPROVAL proposal
→ exact Human SHA-256 approval
→ frozen specification commit
→ Builder
→ executable verification
→ evaluation target
→ independent Critic
→ remediation
→ fresh Critic
→ Technical Evaluator
→ Work Objective Evaluator
→ completion gate
→ Human merge
```

## Phase 0 — Specification

Work produces `workflow/draft/SPEC_PROPOSAL.json`. The proposal must contain no material unresolved question or placeholder. Human approval must exactly bind proposal ID, spec version, and the full SHA-256 of proposal bytes.

## Phase 1 — Freeze

Codex validates the proposal and approval, archives prior formal sources, renders Requirements/Acceptance/Verification files, writes source hashes, and writes the Baseline last. Any validation failure restores previous files. Builder is prohibited before preflight passes.

## Phase 2 — Builder

Builder first reports Current State, Gap Analysis, bounded scope, requirement mapping, and test plan. It implements the smallest complete solution and executes every required frozen verification.

## Phase 3 — Evaluation target

After product code and required tests are final, run `scripts/set_evaluation_target.py`. Evidence-only commits may follow. Product code, tests, agent rules, or frozen specification changes invalidate downstream verdicts.

## Phase 4 — Critic and remediation

Critic is fresh and readonly. Findings persist across rounds and cannot silently disappear. Builder responds to every finding. Fresh Critic must independently close them.

## Phase 5 — Dual evaluation

Technical Evaluator verifies engineering correctness. Work Objective Evaluator verifies the original objective and claim boundary. Both bind to the same evaluation target.

## Phase 6 — Completion

Only `scripts/validate_completion.py` may mechanically declare completion. Human retains merge authority.

## Change control

A frozen goal, requirement, non-goal, invariant, threshold, verification method, or scope boundary may change only through a new proposal, new human hash approval, and new spec version.
