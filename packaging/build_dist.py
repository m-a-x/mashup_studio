"""Cross-platform multi-file desktop packaging driver for Mashup Studio (Track B).

Builds multi-file directory distributions via Nuitka (``--standalone``) or
PyInstaller (``--onedir``) while strictly enforcing Licensing Track B and
forbidding ``--onefile`` bundles.

Usage:
    pixi run python packaging/build_dist.py \\
        --backend nuitka --dry-run --platform linux --output-dir dist
    pixi run python packaging/build_dist.py \\
        --backend pyinstaller-onedir --dry-run --platform windows --output-dir dist
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

# ---------------------------------------------------------------------------
# Constants & Track-B Compliance Policy
# ---------------------------------------------------------------------------

APP_NAME: Final[str] = "mashup-studio"
DISPLAY_NAME: Final[str] = "Mashup Studio"
BUNDLE_IDENTIFIER: Final[str] = "com.mashupstudio.app"
APP_VERSION: Final[str] = "0.1.0"
REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
ENTRY_POINT_RELATIVE: Final[Path] = Path("src/mashup_studio/__main__.py")

# Licensing Track B excluded copyleft & non-commercial packages.
# Mirrors mashup_studio.contracts.EXCLUDED_COPYLEFT_PACKAGES and
# EXCLUDED_NONCOMMERCIAL_MODELS while keeping this build script standalone-runnable.
BANNED_TRACK_B_PACKAGES: Final[frozenset[str]] = frozenset(
    {
        "aalink",
        "demucs",
        "essentia",
        "htdemucs",
        "htdemucs_6s",
        "htdemucs_ft",
        "librubberband",
        "libx264",
        "libx265",
        "madmom",
        "mutagen",
        "pedalboard",
        "pyqt",
        "pyqt5",
        "pyqt6",
        "pyrubberband",
        "rubberband",
        "x264",
        "x265",
    }
)

# Model weights are NEVER bundled into desktop installers; users fetch them on
# first launch via the SHA-256 verified Track-B Model Manager.
EXCLUDED_MODEL_WEIGHT_GLOBS: Final[tuple[str, ...]] = (
    "*.onnx",
    "*.ckpt",
    "*.pth",
    "*.pt",
    "*.safetensors",
)

# Native shared libraries excluded from standalone bundles under Track B.
# On Linux, conda-forge Python depends on GPL-3 libreadline for interactive REPL
# use, which must never be shipped inside the Mashup Studio desktop bundle.
EXCLUDED_LINUX_NATIVE_LIBS: Final[tuple[str, ...]] = ("libreadline.so*",)

BANNED_NATIVE_LIB_PREFIXES: Final[tuple[str, ...]] = (
    "librubberband",
    "libx264",
    "libx265",
    "libessentia",
    "libreadline",
)

BUNDLED_AUDIO_CODEC_LIB_PREFIXES: Final[tuple[str, ...]] = (
    "libsndfile",
    "sndfile",
    "libFLAC",
    "FLAC",
    "libogg",
    "ogg",
    "libvorbis",
    "vorbis",
    "libopus",
    "opus",
    "libmp3lame",
    "mp3lame",
    "libmpg123",
    "mpg123",
    "libportaudio",
    "portaudio",
)

CORE_INCLUDED_PACKAGES: Final[tuple[str, ...]] = (
    "mashup_studio",
    "wgpu",
    "rendercanvas",
    "pyloudnorm",
    "pyrekordbox",
    "soundfile",
    "onnxruntime",
    "PySide6",
    "platformdirs",
    "numpy",
    "scipy",
)

NATIVE_EXTENSION_MODULES: Final[tuple[str, ...]] = (
    "mashup_studio._dsp_stretch",
    "mashup_studio._rt_audio",
)

PACKAGE_DATA_MODULES: Final[tuple[str, ...]] = (
    "wgpu",
    "rendercanvas",
    "pyrekordbox",
    "soundfile",
)

ONEFILE_REJECTION_REASON: Final[str] = (
    "--onefile packaging is strictly forbidden for Mashup Studio: unpacking PySide6, "
    "ONNX Runtime, and wgpu-native binaries on every launch degrades startup speed and "
    "triggers Microsoft Defender false positives on stock PyInstaller bootloaders. "
    "Use --backend nuitka (--standalone) or --backend pyinstaller-onedir (--onedir)."
)


class PackagingError(RuntimeError):
    """Base error for desktop packaging configuration or execution failures."""


class OnefileForbiddenError(PackagingError):
    """Raised whenever --onefile or -F packaging is requested."""


class TrackBComplianceError(PackagingError):
    """Raised when banned copyleft packages or bundled model weights are detected."""


class PackagingBackend(StrEnum):
    """Supported multi-file directory packaging backends (no --onefile)."""

    NUITKA = "nuitka"
    PYINSTALLER_ONEDIR = "pyinstaller-onedir"


class TargetPlatform(StrEnum):
    """Target desktop operating system for packaging plans."""

    LINUX = "linux"
    WINDOWS = "windows"
    MACOS = "macos"


@dataclass(frozen=True, slots=True)
class BuildPlan:
    """Deterministic multi-file desktop packaging plan produced by build_dist."""

    app_name: str
    display_name: str
    version: str
    backend: PackagingBackend
    target_platform: TargetPlatform
    output_dir: str
    entry_point: str
    command: tuple[str, ...]
    included_packages: tuple[str, ...]
    native_extensions: tuple[str, ...]
    excluded_packages: tuple[str, ...]
    excluded_weight_globs: tuple[str, ...]
    packaging_artifacts: tuple[str, ...]
    bundled_binaries: tuple[str, ...] = ()
    excluded_native_libs: tuple[str, ...] = ()
    onefile_forbidden: bool = True
    track_b_verified: bool = True

    def to_dict(self) -> dict[str, object]:
        raw = asdict(self)
        raw["backend"] = self.backend.value
        raw["target_platform"] = self.target_platform.value
        return raw


# ---------------------------------------------------------------------------
# Validation & Track-B Compliance Audits
# ---------------------------------------------------------------------------


def detect_host_platform() -> TargetPlatform:
    """Detect the current host OS as a TargetPlatform."""
    system = platform.system().lower()
    if system.startswith("win"):
        return TargetPlatform.WINDOWS
    if system == "darwin":
        return TargetPlatform.MACOS
    return TargetPlatform.LINUX


def _normalize_pkg_name(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _iter_conda_meta_records(conda_meta_dir: Path) -> list[tuple[str, str, str]]:
    """Return ``(name, build, license)`` records parsed from ``conda-meta/*.json``."""
    if not conda_meta_dir.is_dir():
        return []
    records: list[tuple[str, str, str]] = []
    for meta_file in sorted(conda_meta_dir.glob("*.json")):
        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name", "")).strip()
        build = str(raw.get("build", "")).strip()
        lic = str(raw.get("license", "")).strip()
        if name:
            records.append((name, build, lic))
    return records


def _audit_dist_native_libs(dist_dir: Path) -> list[str]:
    """Return offending native library filenames found in a built distribution directory."""
    if not dist_dir.is_dir():
        return []
    violations: list[str] = []
    for path in sorted(dist_dir.rglob("*")):
        if not path.is_file():
            continue
        lname = path.name.lower()
        is_native_lib = ".so" in lname or lname.endswith(".dylib") or lname.endswith(".dll")
        if not is_native_lib:
            continue
        for prefix in BANNED_NATIVE_LIB_PREFIXES:
            if lname.startswith(prefix):
                violations.append(str(path))
                break
    return violations


def audit_track_b_packages(
    installed_packages: Iterable[str] | None = None,
    *,
    conda_meta_dir: Path | None = None,
    dist_dir: Path | None = None,
) -> tuple[str, ...]:
    """Verify no banned GPL/AGPL or research-only packages or native libs are present.

    Inspects Python package metadata, conda-forge ``conda-meta/*.json`` metadata
    (including enforcing LGPL ``ffmpeg`` builds), and optional built ``dist_dir``
    native shared libraries. Returns the sorted tuple of normalized package names
    inspected, or raises :class:`TrackBComplianceError` on any violation.
    """
    banned_normalized = {_normalize_pkg_name(pkg) for pkg in BANNED_TRACK_B_PACKAGES}

    if installed_packages is None:
        discovered = [
            dist.metadata["Name"]
            for dist in importlib.metadata.distributions()
            if dist.metadata is not None and dist.metadata.get("Name")
        ]
        resolved_conda_meta = (
            conda_meta_dir if conda_meta_dir is not None else (Path(sys.prefix) / "conda-meta")
        )
    else:
        discovered = list(installed_packages)
        resolved_conda_meta = conda_meta_dir

    gpl_ffmpeg_violations: list[str] = []
    if resolved_conda_meta is not None and resolved_conda_meta.is_dir():
        for name, build, _lic in _iter_conda_meta_records(resolved_conda_meta):
            discovered.append(name)
            norm_name = _normalize_pkg_name(name)
            build_lower = build.lower()
            if norm_name == "ffmpeg" and "gpl" in build_lower and "lgpl" not in build_lower:
                gpl_ffmpeg_violations.append(f"ffmpeg (build={build})")

    normalized = sorted({_normalize_pkg_name(pkg) for pkg in discovered if pkg.strip()})
    violations = [pkg for pkg in normalized if pkg in banned_normalized]
    violations.extend(gpl_ffmpeg_violations)

    if dist_dir is not None:
        violations.extend(_audit_dist_native_libs(dist_dir))

    if violations:
        raise TrackBComplianceError(
            "Licensing Track B violation: prohibited copyleft/non-commercial package(s) "
            f"or native libraries detected: {', '.join(violations)}."
        )
    return tuple(normalized)


def _discover_bundled_binaries(
    target_platform: TargetPlatform,
    *,
    env_prefix: Path | None = None,
) -> tuple[tuple[Path, str], ...]:
    """Locate LGPL ffmpeg and conda-forge libsndfile/codec shared libs to bundle."""
    prefix = env_prefix if env_prefix is not None else Path(sys.prefix)
    host = detect_host_platform()
    found: list[tuple[Path, str]] = []
    seen_real: set[Path] = set()

    def _add(src: Path, dest_dir: str) -> None:
        if not src.is_file():
            return
        try:
            real = src.resolve()
        except OSError:
            real = src
        if real in seen_real:
            return
        seen_real.add(real)
        found.append((src, dest_dir))

    # 1. LGPL ffmpeg binary -> bundled into bin/ inside the app directory
    ffmpeg_candidates: list[Path] = []
    if target_platform is TargetPlatform.WINDOWS:
        ffmpeg_candidates.extend(
            (prefix / "Library" / "bin" / "ffmpeg.exe", prefix / "Scripts" / "ffmpeg.exe")
        )
    else:
        ffmpeg_candidates.append(prefix / "bin" / "ffmpeg")

    ffmpeg_found = False
    for cand in ffmpeg_candidates:
        if cand.is_file():
            _add(cand, "bin")
            ffmpeg_found = True
            break
    if not ffmpeg_found and target_platform is host:
        which_ff = shutil.which("ffmpeg")
        if which_ff:
            _add(Path(which_ff), "bin")

    # 2. conda-forge libsndfile + permissive/LGPL codec & PortAudio shared libraries
    if target_platform is TargetPlatform.WINDOWS:
        lib_dirs = (prefix / "Library" / "bin",)
    else:
        lib_dirs = (prefix / "lib",)

    def _is_target_shared_lib(name: str) -> bool:
        lname = name.lower()
        if target_platform is TargetPlatform.WINDOWS:
            return lname.endswith(".dll")
        if target_platform is TargetPlatform.MACOS:
            return lname.endswith(".dylib")
        return ".so" in lname and not lname.endswith(".a")

    def _shared_lib_priority(name: str) -> tuple[int, str]:
        """Prefer runtime major-version SONAMEs (e.g. libsndfile.so.1 / libsndfile.1.dylib)."""
        if target_platform is TargetPlatform.LINUX:
            if re.fullmatch(r".+\.so\.[0-9]+", name):
                return (0, name)
            if name.endswith(".so"):
                return (1, name)
            return (2, name)
        if target_platform is TargetPlatform.MACOS:
            if re.fullmatch(r".+\.[0-9]+\.dylib", name):
                return (0, name)
            if name.endswith(".dylib"):
                return (1, name)
            return (2, name)
        return (0, name)

    lower_prefixes = tuple(p.lower() for p in BUNDLED_AUDIO_CODEC_LIB_PREFIXES)
    for lib_dir in lib_dirs:
        if not lib_dir.is_dir():
            continue
        candidates = [
            entry
            for entry in lib_dir.iterdir()
            if entry.is_file()
            and _is_target_shared_lib(entry.name)
            and any(entry.name.lower().startswith(pfx) for pfx in lower_prefixes)
        ]
        candidates.sort(key=lambda p: _shared_lib_priority(p.name))
        for entry in candidates:
            _add(entry, "lib" if target_platform is not TargetPlatform.WINDOWS else ".")

    return tuple(found)


def prune_disallowed_bundle_files(
    dist_root: Path,
    *,
    target_platform: TargetPlatform,
) -> tuple[Path, ...]:
    """Remove any model weight files or Linux GPL-3 libreadline.so* from a built bundle."""
    if not dist_root.is_dir():
        return ()
    removed: list[Path] = []
    for pattern in EXCLUDED_MODEL_WEIGHT_GLOBS:
        for match in sorted(dist_root.rglob(pattern)):
            if match.is_file():
                match.unlink(missing_ok=True)
                removed.append(match)
    if target_platform is TargetPlatform.LINUX:
        for pattern in EXCLUDED_LINUX_NATIVE_LIBS:
            for match in sorted(dist_root.rglob(pattern)):
                if match.is_file() or match.is_symlink():
                    match.unlink(missing_ok=True)
                    removed.append(match)
    return tuple(removed)


def audit_no_bundled_model_weights(search_roots: Sequence[Path] | None = None) -> None:
    """Ensure no neural network checkpoint weight files reside in source or packaging trees."""
    roots = (
        tuple(search_roots)
        if search_roots is not None
        else (REPO_ROOT / "src" / "mashup_studio", REPO_ROOT / "packaging")
    )
    offending: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for pattern in EXCLUDED_MODEL_WEIGHT_GLOBS:
            for match in root.rglob(pattern):
                if match.is_file():
                    offending.append(str(match))
    if offending:
        raise TrackBComplianceError(
            "Model weight files must never be bundled inside the application installer "
            f"(found: {', '.join(sorted(offending))})."
        )


def _assert_no_onefile_tokens(tokens: Sequence[str]) -> None:
    for token in tokens:
        lower = token.strip().lower()
        if (
            lower == "--onefile"
            or lower == "-f"
            or lower.startswith("--onefile=")
            or lower.startswith("--onefile-")
        ):
            raise OnefileForbiddenError(ONEFILE_REJECTION_REASON)


# ---------------------------------------------------------------------------
# Deterministic Command & Plan Builders
# ---------------------------------------------------------------------------


def _platform_packaging_artifacts(target_platform: TargetPlatform) -> tuple[str, ...]:
    if target_platform is TargetPlatform.WINDOWS:
        return ("packaging/windows/mashup_studio.iss",)
    if target_platform is TargetPlatform.MACOS:
        return (
            "packaging/macos/entitlements.plist",
            "packaging/macos/sign_and_notarize.sh",
        )
    return ()


def _build_nuitka_command(
    *,
    python_executable: str,
    entry_point: Path,
    output_dir: Path,
    target_platform: TargetPlatform,
    bundled_binaries: Sequence[tuple[Path, str]],
    extra_args: Sequence[str],
) -> tuple[str, ...]:
    folder_name = DISPLAY_NAME if target_platform is TargetPlatform.MACOS else APP_NAME
    cmd: list[str] = [
        python_executable,
        "-m",
        "nuitka",
        "--standalone",
        "--enable-plugin=pyside6",
        f"--output-dir={output_dir}",
        f"--output-folder-name={folder_name}",
        f"--output-filename={APP_NAME}",
    ]

    for pkg in CORE_INCLUDED_PACKAGES:
        if pkg != "PySide6":
            cmd.append(f"--include-package={pkg}")

    for ext_mod in NATIVE_EXTENSION_MODULES:
        cmd.append(f"--include-module={ext_mod}")

    # Preserve wgpu-native shared libraries and metadata assets inside standalone dir
    for data_pkg in PACKAGE_DATA_MODULES:
        cmd.append(f"--include-package-data={data_pkg}")

    # Bundle LGPL ffmpeg + conda-forge libsndfile/codec shared libraries
    for src_path, dest_dir in bundled_binaries:
        rel_dest = src_path.name if dest_dir in {"", "."} else f"{dest_dir}/{src_path.name}"
        cmd.append(f"--include-data-files={src_path}={rel_dest}")

    # Explicitly exclude banned Track-B copyleft/non-commercial modules and heavy optional torch
    for banned in sorted(BANNED_TRACK_B_PACKAGES):
        cmd.append(f"--nofollow-import-to={banned}")
    cmd.append("--nofollow-import-to=torch")

    # Never package neural network checkpoint weights into the installer
    for weight_glob in EXCLUDED_MODEL_WEIGHT_GLOBS:
        cmd.append(f"--noinclude-data-files={weight_glob}")

    if target_platform is TargetPlatform.LINUX:
        for excluded_lib in EXCLUDED_LINUX_NATIVE_LIBS:
            cmd.append(f"--noinclude-dlls={excluded_lib}")
    elif target_platform is TargetPlatform.WINDOWS:
        cmd.extend(
            [
                "--windows-console-mode=disable",
                f"--product-name={DISPLAY_NAME}",
                f"--product-version={APP_VERSION}",
                "--company-name=Mashup Studio Contributors",
            ]
        )
    elif target_platform is TargetPlatform.MACOS:
        cmd.extend(
            [
                "--macos-create-app-bundle",
                f"--macos-app-name={DISPLAY_NAME}",
                f"--macos-app-version={APP_VERSION}",
                "--macos-target-arch=arm64",
            ]
        )

    cmd.extend(extra_args)
    cmd.append(str(entry_point))
    return tuple(cmd)


def _build_pyinstaller_onedir_command(
    *,
    python_executable: str,
    entry_point: Path,
    output_dir: Path,
    target_platform: TargetPlatform,
    bundled_binaries: Sequence[tuple[Path, str]],
    extra_args: Sequence[str],
) -> tuple[str, ...]:
    bundle_name = DISPLAY_NAME if target_platform is TargetPlatform.MACOS else APP_NAME
    cmd: list[str] = [
        python_executable,
        "-m",
        "PyInstaller",
        "--onedir",
        "--noconfirm",
        "--clean",
        f"--name={bundle_name}",
        f"--distpath={output_dir}",
        f"--workpath={output_dir / 'build'}",
        f"--specpath={output_dir / 'spec'}",
    ]

    if target_platform in (TargetPlatform.WINDOWS, TargetPlatform.MACOS):
        cmd.append("--windowed")

    if target_platform is TargetPlatform.MACOS:
        cmd.extend(
            [
                f"--osx-bundle-identifier={BUNDLE_IDENTIFIER}",
                "--target-arch=arm64",
            ]
        )

    # Keep wgpu site-packages intact so wgpu's built-in PyInstaller wgpu-native hook runs
    cmd.extend(
        [
            "--collect-submodules=mashup_studio",
            "--collect-all=wgpu",
            "--copy-metadata=wgpu",
            "--collect-all=rendercanvas",
            "--collect-submodules=pyloudnorm",
            "--collect-all=pyrekordbox",
            "--collect-all=soundfile",
            "--collect-all=onnxruntime",
        ]
    )

    # Bundle LGPL ffmpeg + conda-forge libsndfile/codec shared libraries
    sep = ";" if target_platform is TargetPlatform.WINDOWS else ":"
    for src_path, dest_dir in bundled_binaries:
        target_dest = dest_dir if dest_dir else "."
        cmd.append(f"--add-binary={src_path}{sep}{target_dest}")

    for ext_mod in NATIVE_EXTENSION_MODULES:
        cmd.append(f"--hidden-import={ext_mod}")

    for banned in sorted(BANNED_TRACK_B_PACKAGES):
        cmd.append(f"--exclude-module={banned}")
    cmd.append("--exclude-module=torch")

    cmd.extend(extra_args)
    cmd.append(str(entry_point))
    return tuple(cmd)


def build_distribution_plan(
    *,
    backend: PackagingBackend,
    target_platform: TargetPlatform,
    output_dir: Path,
    onefile: bool = False,
    entry_point: Path | None = None,
    python_executable: str | None = None,
    extra_args: Sequence[str] = (),
    installed_packages: Iterable[str] | None = None,
    weight_audit_roots: Sequence[Path] | None = None,
    env_prefix: Path | None = None,
) -> BuildPlan:
    """Validate Track-B compliance and build a deterministic multi-file BuildPlan."""
    if onefile:
        raise OnefileForbiddenError(ONEFILE_REJECTION_REASON)
    _assert_no_onefile_tokens(extra_args)

    audit_track_b_packages(installed_packages)
    audit_no_bundled_model_weights(weight_audit_roots)

    resolved_entry = entry_point if entry_point is not None else (REPO_ROOT / ENTRY_POINT_RELATIVE)
    resolved_python = python_executable if python_executable is not None else sys.executable
    bundled_binaries = _discover_bundled_binaries(target_platform, env_prefix=env_prefix)
    excluded_native_libs = (
        EXCLUDED_LINUX_NATIVE_LIBS if target_platform is TargetPlatform.LINUX else ()
    )

    if backend is PackagingBackend.NUITKA:
        command = _build_nuitka_command(
            python_executable=resolved_python,
            entry_point=resolved_entry,
            output_dir=output_dir,
            target_platform=target_platform,
            bundled_binaries=bundled_binaries,
            extra_args=extra_args,
        )
    elif backend is PackagingBackend.PYINSTALLER_ONEDIR:
        command = _build_pyinstaller_onedir_command(
            python_executable=resolved_python,
            entry_point=resolved_entry,
            output_dir=output_dir,
            target_platform=target_platform,
            bundled_binaries=bundled_binaries,
            extra_args=extra_args,
        )
    else:
        raise PackagingError(f"Unsupported packaging backend: {backend!r}")

    # Defense-in-depth: guarantee generated command never emits --onefile / -F
    _assert_no_onefile_tokens(command)

    return BuildPlan(
        app_name=APP_NAME,
        display_name=DISPLAY_NAME,
        version=APP_VERSION,
        backend=backend,
        target_platform=target_platform,
        output_dir=str(output_dir),
        entry_point=str(resolved_entry),
        command=command,
        included_packages=CORE_INCLUDED_PACKAGES,
        native_extensions=NATIVE_EXTENSION_MODULES,
        excluded_packages=tuple(sorted(BANNED_TRACK_B_PACKAGES)),
        excluded_weight_globs=EXCLUDED_MODEL_WEIGHT_GLOBS,
        packaging_artifacts=_platform_packaging_artifacts(target_platform),
        bundled_binaries=tuple(str(src) for src, _dest in bundled_binaries),
        excluded_native_libs=excluded_native_libs,
        onefile_forbidden=True,
        track_b_verified=True,
    )


def execute_build_plan(plan: BuildPlan, *, dry_run: bool = False) -> int:
    """Execute a validated BuildPlan, or print the deterministic plan in dry-run mode."""
    _assert_no_onefile_tokens(plan.command)
    if dry_run:
        return 0
    out_dir = Path(plan.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(list(plan.command), check=False)
    rc = int(completed.returncode)
    if rc == 0:
        prune_disallowed_bundle_files(out_dir, target_platform=plan.target_platform)
        audit_track_b_packages(dist_dir=out_dir)
        audit_no_bundled_model_weights([out_dir])
    return rc


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for multi-file desktop packaging."""
    parser = argparse.ArgumentParser(
        prog="build_dist.py",
        description=(
            "Build multi-file desktop distributions for Mashup Studio using Nuitka "
            "(--standalone) or PyInstaller (--onedir) under Licensing Track B. "
            "--onefile is strictly rejected."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=[b.value for b in PackagingBackend],
        default=PackagingBackend.NUITKA.value,
        help=(
            "Multi-file packaging backend: 'nuitka' (--standalone) or "
            "'pyinstaller-onedir' (--onedir)."
        ),
    )
    parser.add_argument(
        "--platform",
        choices=[p.value for p in TargetPlatform],
        default=detect_host_platform().value,
        help="Target OS platform (linux, windows, macos).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "dist",
        help="Destination directory for the multi-file distribution output.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate Licensing Track B compliance and emit the deterministic build plan "
            "without building."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the build plan as machine-readable JSON.",
    )
    parser.add_argument(
        "-F",
        "--onefile",
        action="store_true",
        help=(
            "FORBIDDEN: passing --onefile or -F exits non-zero per Mashup Studio packaging policy."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the packaging build driver CLI."""
    parser = build_arg_parser()
    args, unknown = parser.parse_known_args(list(argv) if argv is not None else None)

    try:
        plan = build_distribution_plan(
            backend=PackagingBackend(args.backend),
            target_platform=TargetPlatform(args.platform),
            output_dir=args.output_dir,
            onefile=bool(args.onefile),
            extra_args=tuple(unknown),
        )
    except OnefileForbiddenError as err:
        sys.stderr.write(f"ERROR [onefile-forbidden]: {err}\n")
        return 2
    except TrackBComplianceError as err:
        sys.stderr.write(f"ERROR [track-b-compliance]: {err}\n")
        return 3
    except PackagingError as err:
        sys.stderr.write(f"ERROR [packaging]: {err}\n")
        return 1

    if args.json:
        sys.stdout.write(json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n")
    else:
        sys.stdout.write(
            f"Mashup Studio Multi-File Packaging Plan (Track B Verified)\n"
            f"  backend:          {plan.backend.value}\n"
            f"  target_platform:  {plan.target_platform.value}\n"
            f"  output_dir:       {plan.output_dir}\n"
            f"  entry_point:      {plan.entry_point}\n"
            f"  onefile_policy:   FORBIDDEN (--standalone / --onedir only)\n"
            f"  command:          {' '.join(plan.command)}\n"
        )
        if plan.packaging_artifacts:
            sys.stdout.write(f"  artifacts:        {', '.join(plan.packaging_artifacts)}\n")

    return execute_build_plan(plan, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    raise SystemExit(main())
