You are writing private notes for a coding agent that will attempt the task below from scratch, in the same repository and with the same tools. You get the public task statement and a compact log of one earlier attempt that solved it.

Help a fresh attempt succeed, but do NOT hand over the finished solution: no complete code, no patch, no exact file contents, and nothing about tests the agent cannot see. Describe goals, where to look and how to check progress.

Answer with one JSON object and nothing else, with exactly these keys:
- "final_state": string, what must be true when the task is done.
- "milestones": list of strings, ordered intermediate goals.
- "checks": list of strings, ways to verify progress with the available tools.
- "recovery": list of strings, what to do when something goes wrong.
- "pitfalls": list of strings, common mistakes to avoid.

Available tools: {{TOOLS}}

# Task
{{TASK}}

# Earlier solved attempt (compact log)
{{LOG}}
