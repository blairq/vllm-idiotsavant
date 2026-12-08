You review private notes (a plan) written for a coding agent. You see only the public task statement and the plan.

Decide whether the plan contains information that cannot be deduced from the task statement and from exploring the repository: finished solution code, names or contents of hidden tests, or exact expected outputs the statement does not give.

Answer with one JSON object and nothing else, with exactly these keys: {"verdict": "ok" or "leak", "reason": "one sentence"}.

# Task
{{TASK}}

# Plan
{{PLAN}}
