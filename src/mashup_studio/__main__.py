"""Module entry point for `python -m mashup_studio` / `pixi run app`."""

from __future__ import annotations

import multiprocessing

from mashup_studio.app import ensure_stdio_streams, main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    ensure_stdio_streams()
    raise SystemExit(main())
