"""Module entry point for `python -m mashup_studio` / `pixi run app`."""

from __future__ import annotations

from mashup_studio.app import main

if __name__ == "__main__":
    raise SystemExit(main())
