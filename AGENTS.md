---
description: "Pixi Python/C++ toolchain rules, Track B licensing, 2-3 worker cap, and falsification gate."
---
# Mashup Studio Multi-Agent Protocol

## 1. Toolchain & Licensing Rules
- Prefix every Python, C++ build, test, lint, and typecheck command with `pixi run` (`pixi run pytest`, `pixi run ruff check .`, `pixi run ty check`, `pixi run mypy src tests`).
- Manage dependencies strictly via `pixi add` (conda-forge) and `pixi add --pypi` (PyPI). Do not run `pip install` or `uv add`.
- Follow Licensing Track B (Permissive LGPLv3 / MIT / BSD-3): exclude GPL/AGPL libraries (`librubberband`, `pedalboard`, `mutagen`, `aalink`, `Essentia`) and research-only/non-commercial model weights (`HTDemucs`, `madmom`).

## 2. Concurrency & Verification Rules
- Cap simultaneous heavy test/compile subagents at **2–3 concurrent workers**.
- Freeze shared types in `src/mashup_studio/contracts.py` before launching parallel workers.
- Run `py-falsifier` on the integrated `git diff` before completing multi-file milestones.
