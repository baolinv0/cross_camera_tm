# Parent Orchestrator Task

Enforce the exact workflow state machine. Never start Builder before exact Human approval and preflight. Dispatch fresh independent Critic and Evaluator tasks. Return all findings to Builder and require fresh review. Product/spec changes after evaluation target invalidate downstream verdicts; evidence-only commits are allowed. Never merge automatically.
