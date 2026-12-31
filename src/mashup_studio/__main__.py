"""Module entry point for `python -m mashup_studio` / `pixi run app`."""

from __future__ import annotations

import multiprocessing

from mashup_studio.app import configure_frozen_dll_search_paths, ensure_stdio_streams, main

if __name__ == "__main__":
    ensure_stdio_streams()
    configure_frozen_dll_search_paths()
    multiprocessing.freeze_support()
    raise SystemExit(main())
