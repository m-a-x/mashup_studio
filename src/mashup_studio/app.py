"""Application entry-point stub for `pixi run app`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from platformdirs import PlatformDirs

from mashup_studio import __version__
from mashup_studio.contracts import AppDirectoryLayout, LicenseTrack

if TYPE_CHECKING:
    from collections.abc import Sequence

APP_NAME = "mashup-studio"


class PlatformDirectoryProvider:
    """Portable OS directory provider backed by platformdirs."""

    def __init__(
        self,
        app_name: str = APP_NAME,
        *,
        cache_quota_bytes: int | None = None,
    ) -> None:
        self._dirs = PlatformDirs(appname=app_name, appauthor=False)
        self._cache_quota_bytes = cache_quota_bytes

    def resolve(self) -> AppDirectoryLayout:
        """Resolve OS-native data, cache, and config directories."""
        return AppDirectoryLayout(
            data_dir=Path(self._dirs.user_data_dir),
            cache_dir=Path(self._dirs.user_cache_dir),
            config_dir=Path(self._dirs.user_config_dir),
            cache_quota_bytes=self._cache_quota_bytes,
        )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the Mashup Studio stub."""
    parser = argparse.ArgumentParser(
        prog="mashup-studio",
        description="Mashup Studio application entry point (Phase 0 contract stub).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"mashup-studio {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Mashup Studio application stub and report portable paths."""
    parser = build_parser()
    parser.parse_args(list(argv) if argv is not None else None)
    layout = PlatformDirectoryProvider().resolve()
    sys.stdout.write(
        f"Mashup Studio v{__version__} ({LicenseTrack.TRACK_B_PERMISSIVE.value})\n"
        f"  data_dir:   {layout.data_dir}\n"
        f"  cache_dir:  {layout.cache_dir}\n"
        f"  config_dir: {layout.config_dir}\n"
        "Status: Phase 0 contract stub ready (GUI shell scheduled for Phase 5).\n"
    )
    return 0


__all__ = ["APP_NAME", "PlatformDirectoryProvider", "build_parser", "main"]
