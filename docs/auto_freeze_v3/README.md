# Auto Freeze v3.0

Codex Cloud Native with Work-assisted Specification and Objective Evaluation.

This installation is non-destructive: the Cross-Camera TM project README and dependency files remain authoritative for product code. Auto Freeze files live in `workflow/`, `prompts/`, `scripts/`, `tests/workflow/`, and `.github/workflows/`.

## Normal operation

1. Discuss requirements in Work using `prompts/00_WORK_SPEC_TASK.md`.
2. Put the structured output in `workflow/draft/SPEC_PROPOSAL.json`.
3. Run proposal validation and render the full summary.
4. Human sends the exact SHA-bound approval.
5. Codex records approval, applies/finalizes the frozen spec, and runs preflight.
6. Codex Builder implements and runs frozen verification.
7. Set the final evaluation target.
8. Run independent Critic, remediation, fresh Critic, and Technical Evaluator.
9. Return the evidence package to Work for Objective Evaluation.
10. Run completion gate; Human merges.

## Workflow tooling test

```bash
python -m pip install -r requirements-auto-freeze.txt
bash scripts/test_workflow.sh
```
