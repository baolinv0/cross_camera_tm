# Auto Freeze v3.0 Agent Contract

Document ID: `AF3-AGENTS`  
Version: `3.0.0`

## Authority

Git and the human-approved frozen specification are the sole execution authority. Work discussions help form the proposal, but after freeze all agents must use the bound repository files and commit identities.

Read before any non-trivial task:

1. `workflow/01_SPEC_BASELINE.json`
2. `workflow/02_ORIGINAL_REQUIREMENTS.md`
3. `workflow/03_ACCEPTANCE_MATRIX.csv`
4. `workflow/04_VERIFICATION_PLAN.json`
5. `workflow/00_WORKFLOW_PROTOCOL.md`
6. `workflow/05_CHANGE_REQUESTS.md`
7. `workflow/06_RISK_ACCEPTANCE.json`
8. `workflow/07_WORKFLOW_STATE.json`
9. `workflow/08_FINDING_REGISTRY.json`
10. `workflow/SOURCE_MANIFEST.json`

Authority order:

1. human-approved frozen baseline and bound sources;
2. approved rebaseline commits;
3. workflow protocol;
4. this contract;
5. current task instructions that do not conflict with the frozen specification.

## Human-only decisions

Only a human may approve a proposal hash, approve material requirement changes, accept residual P2 risk, or merge/release.

## Work Specification Analyst

Work may synthesize requirements, produce `workflow/draft/SPEC_PROPOSAL.json`, expose assumptions, render the approval summary, and perform Objective Evaluation. Work must not claim a proposal is frozen or act as the primary execution environment when Codex Cloud is available.

## Parent Orchestrator

The parent process must preserve branch/commit identity, dispatch independent Builder/Critic/Evaluator tasks, return all findings to Builder, require fresh review after remediation, require both Evaluators to pass on the same evaluation target, and never auto-merge.

## Builder

Builder may modify implementation, tests, configuration, and task documentation within frozen scope. It must map changes to Requirement IDs, execute the frozen verification plan, and record evidence. It must not edit frozen specification files, weaken tests/thresholds, add skip/xfail to hide failures, use non-equivalent mocks, or self-approve completion.

## Critic

Critic is independent and non-editing. Before review:

```bash
python scripts/repo_fingerprint.py --write workflow/evidence/reviewer_pre.json
```

After review:

```bash
python scripts/check_reviewer_readonly.py --pre workflow/evidence/reviewer_pre.json
```

Each finding must include Finding ID, severity P0-P3, Requirement ID, category, affected files/symbols, failure mechanism, reproduction, expected/actual behavior, evidence, closure criteria, status, and reviewed commit SHA.

Critic verdicts are exactly `REJECT`, `REVISE`, `PASS_TO_EVALUATOR`, or `BLOCKED_BY_SPEC`.

## Evaluators

Technical Evaluator runs in a fresh Codex Cloud task and verifies code, tests, execution, regression, latency/memory, and traceability. Objective Evaluator runs in Work and verifies the original product/research objective. Both reports bind to `evaluation_target_sha`.

## Completion

Completion requires frozen-source integrity, required execution records, full MUST traceability, zero open P0/P1, human acceptance for any open P2, latest Critic `PASS_TO_EVALUATOR`, Technical Evaluator `PASS`, Objective Evaluator `PASS`, and no product/spec change after the evaluation target.
