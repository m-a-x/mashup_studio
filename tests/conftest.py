"""Pytest session bootstrap ensuring headless-safe, popup-free PySide6 execution.

Sets ``QT_QPA_PLATFORM=offscreen`` via ``os.environ.setdefault`` before any test module
imports ``PySide6`` so both single-file runs (e.g. ``pixi run pytest tests/test_gui_timeline.py``)
and full-suite runs execute identically without desktop popups or manual env exports,
while still honoring explicit caller overrides (e.g. ``QT_QPA_PLATFORM=wayland``).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest


def _ensure_offscreen_qt_default() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


_ensure_offscreen_qt_default()


def pytest_configure(config: pytest.Config) -> None:
    """Guarantee ``QT_QPA_PLATFORM`` defaults to ``offscreen`` at pytest startup."""
    del config
    _ensure_offscreen_qt_default()
