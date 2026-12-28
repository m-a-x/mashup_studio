---
name: contract-first-python
description: Freezes Python Protocol/dataclass contracts and enforces 2-3 worker branch isolation before parallel delegation.
---
# Contract-First Python Decomposition

1. Keep coupled state changes sequential in **Orchestrator** mode; cap concurrent test/build workers at **2–3 subagents**.
2. Write shared `typing.Protocol` interfaces, `@dataclass(frozen=True, slots=True)` types, and exceptions to `src/<pkg>/contracts.py` first, then pass `pixi run ruff check` and `pixi run ty check`.
3. Assign each parallel worker a disjoint file list inside an isolated `branch` worktree.
4. Gate final merge on `py-falsifier` and prune merged worktrees (`git worktree prune`).
