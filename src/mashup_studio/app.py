"""Application entry point for `pixi run app` (`python -m mashup_studio`).

Keeps top-level imports strictly pure-Python (stdlib + ``platformdirs`` + ``contracts``)
so modules importing :class:`PlatformDirectoryProvider` (including ``storage.py``,
``model_manager.py``, and ``mipmap.py`` ``spawn`` worker subprocesses) never load
``PySide6`` or ``wgpu`` until a GUI or headless-check session is explicitly launched.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import multiprocessing
import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from platformdirs import PlatformDirs

from mashup_studio import __version__
from mashup_studio.contracts import (
    AppDirectoryLayout,
    ContractValidationError,
    LicenseTrack,
    ManifestSerializationError,
    MashupStudioError,
)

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


class _NullTextStream(io.StringIO):
    """In-memory sink installed when Windows GUI-subsystem builds start with None stdio."""

    def write(self, s: str) -> int:
        return len(s)

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


_REGISTERED_DLL_DIRECTORY_HANDLES: list[object] = []
_REGISTERED_DLL_DIRECTORIES: set[str] = set()


def _is_frozen_runtime() -> bool:
    return bool(
        getattr(sys, "frozen", False)
        or getattr(sys, "_MEIPASS", None)
        or "__compiled__" in globals()
    )


def ensure_stdio_streams() -> None:
    """Guarantee sys.stdout and sys.stderr are writable (safe for Windows --windowed builds)."""
    if sys.stdout is None:
        sys.stdout = _NullTextStream()
    if sys.stderr is None:
        sys.stderr = _NullTextStream()


def configure_frozen_dll_search_paths() -> tuple[Path, ...]:
    """Configure Windows DLL search paths on frozen builds before loading native libraries.

    Prepends existing ``sys._MEIPASS``, ``Path(sys.executable).parent``, and their ``bin``
    subdirectories to ``os.environ["PATH"]`` and registers them via ``os.add_dll_directory()``
    (retaining the returned directory handles so Windows keeps them active for the process
    lifetime). No-op on non-Windows or non-frozen runtimes.
    """
    platform_name: str = sys.platform
    if platform_name != "win32" or not _is_frozen_runtime():
        return ()

    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, (str, Path)) and str(meipass).strip():
        mp = Path(meipass)
        candidates.extend((mp, mp / "bin"))

    if sys.executable:
        exe_dirs: list[Path] = [Path(sys.executable).parent]
        with contextlib.suppress(OSError):
            resolved_dir = Path(sys.executable).resolve().parent
            if resolved_dir not in exe_dirs:
                exe_dirs.append(resolved_dir)
        for exe_dir in exe_dirs:
            candidates.extend((exe_dir, exe_dir / "bin"))

    existing_dirs: list[Path] = []
    seen_keys: set[str] = set()
    for cand in candidates:
        key = os.path.normcase(str(cand))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        if cand.is_dir():
            existing_dirs.append(cand)

    if not existing_dirs:
        return ()

    prepend_strs = [str(d) for d in existing_dirs]
    prepend_norm = {os.path.normcase(p) for p in prepend_strs}
    current_path = os.environ.get("PATH", "")
    tail_entries = [
        entry
        for entry in current_path.split(os.pathsep)
        if entry and os.path.normcase(entry) not in prepend_norm
    ]
    os.environ["PATH"] = os.pathsep.join([*prepend_strs, *tail_entries])

    add_dll_dir = getattr(os, "add_dll_directory", None)
    if callable(add_dll_dir):
        for d in existing_dirs:
            key = os.path.normcase(str(d))
            if key in _REGISTERED_DLL_DIRECTORIES:
                continue
            with contextlib.suppress(OSError):
                handle = add_dll_dir(str(d))
                _REGISTERED_DLL_DIRECTORY_HANDLES.append(handle)
                _REGISTERED_DLL_DIRECTORIES.add(key)

    return tuple(existing_dirs)


def _safe_write_stdout(text: str) -> None:
    stream = sys.stdout
    if stream is not None:
        with contextlib.suppress(OSError, ValueError):
            stream.write(text)


def _safe_write_stderr(text: str) -> None:
    stream = sys.stderr
    if stream is not None:
        with contextlib.suppress(OSError, ValueError):
            stream.write(text)


def find_bundled_executable(name: str) -> str | None:
    """Locate an executable bundled with a frozen/local app before falling back to PATH.

    Searches PyInstaller's ``sys._MEIPASS``, the active Python/app executable directory
    (and ``bin/`` / Windows ``Library/bin`` / ``Scripts/`` / ``ffmpeg/`` / macOS
    ``Resources/`` subdirectories), and the package-local ``bin/`` directory.
    """
    raw_name: object = name
    if not isinstance(raw_name, str):
        return None
    raw = raw_name.strip()
    if (
        not raw
        or raw in {".", ".."}
        or "/" in raw
        or "\\" in raw
        or ":" in raw
        or "\x00" in raw
        or Path(raw).name != raw
    ):
        return None
    bin_names = (f"{raw}.exe", raw) if sys.platform == "win32" else (raw,)

    search_roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, (str, Path)) and str(meipass).strip():
        mp = Path(meipass)
        search_roots.extend((mp, mp / "bin", mp / raw))

    if sys.executable:
        exe_dirs: list[Path] = [Path(sys.executable).parent]
        with contextlib.suppress(OSError):
            resolved_dir = Path(sys.executable).resolve().parent
            if resolved_dir not in exe_dirs:
                exe_dirs.append(resolved_dir)
        for exe_dir in exe_dirs:
            search_roots.extend(
                (
                    exe_dir,
                    exe_dir / "bin",
                    exe_dir / raw,
                    exe_dir.parent / "Resources",
                    exe_dir.parent / "Resources" / "bin",
                )
            )
            if sys.platform == "win32":
                search_roots.extend(
                    (
                        exe_dir / "Library" / "bin",
                        exe_dir / "Scripts",
                        exe_dir.parent / "Library" / "bin",
                    )
                )

    pkg_dir = Path(__file__).resolve().parent
    search_roots.extend((pkg_dir / "bin", pkg_dir.parent / "bin"))

    seen: set[Path] = set()
    for root in search_roots:
        if root in seen:
            continue
        seen.add(root)
        for bname in bin_names:
            candidate = root / bname
            if not candidate.is_file():
                continue
            if sys.platform != "win32" and not os.access(candidate, os.X_OK):
                continue
            return str(candidate)
    return None


def has_interactive_display() -> bool:
    """Return True if an interactive desktop display server is available for Qt GUI."""
    qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if qpa in {"offscreen", "minimal"}:
        return False
    if sys.platform in {"win32", "darwin"}:
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Mashup Studio."""
    parser = argparse.ArgumentParser(
        prog="mashup-studio",
        description=(
            "Mashup Studio: non-destructive, phrase-aligned Python DJ mashup studio "
            "(Licensing Track B)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"mashup-studio {__version__}",
    )
    parser.add_argument(
        "--paths",
        action="store_true",
        help="Print resolved portable data/cache/config directories and exit.",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to a non-destructive .mashup project manifest to open on launch.",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable PortAudio device probing and hardware output (safe for headless CI).",
    )
    parser.add_argument(
        "--headless-check",
        action="store_true",
        help="Launch the PySide6 + WebGPU main window headlessly, verify a rendered frame, "
        "dispose cleanly, and exit 0.",
    )
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        metavar="PNG_PATH",
        help="Render the assembled Mashup Studio window (compositing live WebGPU waveforms) "
        "to a PNG image and exit 0.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Populate the workspace with a Track-B multi-stem DJ mashup demo showcase.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1440,
        help="Initial window width in logical pixels (default: 1440).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=900,
        help="Initial window height in logical pixels (default: 900).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Force launching the interactive PySide6 desktop event loop.",
    )
    return parser


def _write_paths_banner(layout: AppDirectoryLayout, *, status_line: str) -> None:
    _safe_write_stdout(
        f"Mashup Studio v{__version__} ({LicenseTrack.TRACK_B_PERMISSIVE.value})\n"
        f"  data_dir:   {layout.data_dir}\n"
        f"  cache_dir:  {layout.cache_dir}\n"
        f"  config_dir: {layout.config_dir}\n"
        f"Status: {status_line}\n"
    )


def launch_gui(
    *,
    project_path: Path | None = None,
    no_audio: bool = False,
    headless_check: bool = False,
    screenshot_path: Path | None = None,
    demo: bool = False,
    width: int = 1440,
    height: int = 900,
    directory_provider: PlatformDirectoryProvider | None = None,
    exec_loop: bool = True,
) -> int:
    """Launch the PySide6 + WebGPU :class:`MashupMainWindow` cleanly (lazy Qt import)."""
    ensure_stdio_streams()
    configure_frozen_dll_search_paths()
    if (
        headless_check or (screenshot_path is not None and not has_interactive_display())
    ) and not os.environ.get("QT_QPA_PLATFORM", "").strip():
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from PySide6 import QtWidgets

    from mashup_studio.gui_main import (
        AtomicProjectManifestStore,
        MashupMainWindow,
        build_demo_showcase_workspace,
        capture_window_screenshot,
    )
    from mashup_studio.timeline_state import LaneDisplayMode

    loaded_manifest = None
    if project_path is not None:
        if not project_path.is_file():
            _safe_write_stderr(f"Error: Project manifest not found: {project_path}\n")
            return 2
        try:
            loaded_manifest = AtomicProjectManifestStore().load(project_path)
        except (ManifestSerializationError, ContractValidationError, OSError) as err:
            _safe_write_stderr(f"Error: Invalid .mashup project manifest: {err}\n")
            return 2

    existing_app = QtWidgets.QApplication.instance()
    app = (
        existing_app
        if isinstance(existing_app, QtWidgets.QApplication)
        else QtWidgets.QApplication([APP_NAME])
    )
    app.setApplicationName("Mashup Studio")
    app.setApplicationVersion(__version__)

    provider = PlatformDirectoryProvider() if directory_provider is None else directory_provider
    # Explicit --project always takes precedence over --demo / --screenshot default demo
    use_demo = (project_path is None) and (demo or screenshot_path is not None)

    window: MashupMainWindow | None = None
    with contextlib.ExitStack() as stack:
        demo_ws = None
        if use_demo:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="mashup_demo_")))
            demo_ws = build_demo_showcase_workspace(tmp_dir / "mipmaps")

        try:
            initial_manifest = (
                loaded_manifest
                if loaded_manifest is not None
                else (demo_ws.manifest if demo_ws is not None else None)
            )
            window = MashupMainWindow(
                manifest=initial_manifest,
                directory_provider=provider,
                project_path=project_path,
                no_audio=no_audio or headless_check or (screenshot_path is not None),
            )
            window.resize(max(800, int(width)), max(560, int(height)))

            if demo_ws is not None:
                window.library_dock.set_records(demo_ws.records)
                for (tid, stem_kind), mm in demo_ws.mipmaps.items():
                    window.register_owned_mipmap(mm)
                    window.timeline_widget.bind_track_stem_mipmap(tid, stem_kind, mm)
                for (tid, stem_kind), audio in demo_ws.audio_buffers.items():
                    window.register_track_stem_audio(tid, stem_kind, audio)
                window.timeline_widget.set_track_lane_mode(
                    "track-inst", LaneDisplayMode.EXPANDED_STACKED, record_undo=False
                )
                window.timeline_widget.controller.set_selected_clip("clip-vox-lead")
                window.timeline_widget.clip_selected.emit("clip-vox-lead")
                window.set_playhead_frame(48_000 * 10)
                window.timeline_widget.zoom_to_fit()

            window.show()
            app.processEvents()
            app.processEvents()

            if headless_check:
                rgba = window.timeline_widget.render_offscreen_rgba(width=640, height=320)
                if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.size == 0:
                    _safe_write_stderr("Error: Offscreen timeline render produced invalid frame.\n")
                    return 1
                _safe_write_stdout(
                    f"Headless check passed: window={window.width()}x{window.height()}, "
                    f"timeline_rgba={rgba.shape[1]}x{rgba.shape[0]}\n"
                )

            if screenshot_path is not None:
                capture_window_screenshot(window, screenshot_path)
                _safe_write_stdout(f"Screenshot captured: {screenshot_path}\n")
                return 0

            if headless_check:
                return 0

            if not exec_loop:
                return 0

            return int(app.exec())
        except MashupStudioError as err:
            _safe_write_stderr(f"Mashup Studio error: {err}\n")
            return 1
        finally:
            if window is not None:
                window.dispose()
                window.close()
                app.processEvents()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Mashup Studio CLI / PySide6 desktop entry point."""
    ensure_stdio_streams()
    configure_frozen_dll_search_paths()
    multiprocessing.freeze_support()
    parser = build_parser()
    raw_args = list(argv) if argv is not None else None
    args = parser.parse_args(raw_args)

    provider = PlatformDirectoryProvider()
    layout = provider.resolve()

    if args.paths:
        _write_paths_banner(layout, status_line="Portable paths resolved (Track B).")
        return 0

    if args.headless_check or args.screenshot is not None:
        _write_paths_banner(layout, status_line="Running headless PySide6 + WebGPU check.")
        return launch_gui(
            project_path=args.project,
            no_audio=True,
            headless_check=bool(args.headless_check),
            screenshot_path=args.screenshot,
            demo=bool(args.demo),
            width=args.width,
            height=args.height,
            directory_provider=provider,
            exec_loop=False,
        )

    # Preserve Phase 0 non-blocking programmatic contract (`app_main([])`) deterministically
    # on both headless CI and developer desktops unless explicit GUI flags were supplied.
    explicit_gui_intent = bool(args.gui or args.project is not None or args.demo or args.no_audio)
    if argv is not None and len(argv) == 0 and not explicit_gui_intent:
        _write_paths_banner(layout, status_line="Mashup Studio ready (Phase 5 GUI shell).")
        return 0

    if not args.gui and not has_interactive_display():
        _write_paths_banner(
            layout,
            status_line=(
                "Headless environment detected (no desktop display). "
                "Pass --headless-check or --screenshot <path.png> to verify offscreen."
            ),
        )
        return 0

    _write_paths_banner(layout, status_line="Launching PySide6 + WebGPU Mashup Studio shell.")
    return launch_gui(
        project_path=args.project,
        no_audio=bool(args.no_audio),
        headless_check=False,
        screenshot_path=None,
        demo=bool(args.demo),
        width=args.width,
        height=args.height,
        directory_provider=provider,
        exec_loop=True,
    )


__all__ = [
    "APP_NAME",
    "PlatformDirectoryProvider",
    "build_parser",
    "configure_frozen_dll_search_paths",
    "ensure_stdio_streams",
    "find_bundled_executable",
    "has_interactive_display",
    "launch_gui",
    "main",
]
