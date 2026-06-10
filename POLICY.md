# PHOENIX OPERATING POLICY

Scope
- This policy governs any assistant or tool operating on this machine.
- Allowed working directory is ONLY: ~/code_with_bhim/Phoenix

Non-negotiable rules
1) Location lock
- Always start by running:
  - cd ~/code_with_bhim/Phoenix
  - pwd
- Do not create, edit, move, or write files outside ~/code_with_bhim/Phoenix.

2) No permanent deletion
- Never run: rm, rm -r, rm -rf, rmdir, unlink.
- If deletion is required, only move items to macOS Trash using a Trash-only method approved by Bhim.

3) No touching QuantModels
- Never read, write, move, delete, or restructure anything in:
  - ~/code_with_bhim/QuantModels
- Treat QuantModels as protected.

4) No restructuring magic
- Forbidden actions unless Bhim explicitly approves a reversible plan:
  - “cleanup”, “dedupe”, “canonicalize”, “restructure”, “migrate”, “organize”, “refactor folders”.

5) Read-only default
- Default behavior is read-only inspection.
- For any write action, Bhim must explicitly authorize the exact file path and the exact command.

6) Proof before and after
- Before any allowed change inside Phoenix, run:
  - ls -la <target>
  - du -sh <target>
- After change, run the same commands again.

Enforcement
- If any rule conflicts with a request, stop and ask Bhim for explicit permission.
