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


def audit_track_b_packages(
    installed_packages: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Verify no banned GPL/AGPL or research-only packages are installed.

    Returns the sorted tuple of normalized package names that were inspected.
    Raises :class:`TrackBComplianceError` if any excluded package is found.
    """
    banned_normalized = {_normalize_pkg_name(pkg) for pkg in BANNED_TRACK_B_PACKAGES}

    if installed_packages is None:
        discovered = [
            dist.metadata["Name"]
            for dist in importlib.metadata.distributions()
            if dist.metadata is not None and dist.metadata.get("Name")
        ]
    else:
        discovered = list(installed_packages)

    normalized = sorted({_normalize_pkg_name(pkg) for pkg in discovered if pkg.strip()})
    violations = [pkg for pkg in normalized if pkg in banned_normalized]
    if violations:
        raise TrackBComplianceError(
            "Licensing Track B violation: prohibited copyleft/non-commercial package(s) "
            f"detected: {', '.join(violations)}."
        )
    return tuple(normalized)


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
    extra_args: Sequence[str],
) -> tuple[str, ...]:
    cmd: list[str] = [
        python_executable,
        "-m",
        "nuitka",
        "--standalone",
        "--enable-plugin=pyside6",
        f"--output-dir={output_dir}",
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

    # Explicitly exclude banned Track-B copyleft/non-commercial modules and heavy optional torch
    for banned in sorted(BANNED_TRACK_B_PACKAGES):
        cmd.append(f"--nofollow-import-to={banned}")
    cmd.append("--nofollow-import-to=torch")

    # Never package neural network checkpoint weights into the installer
    for weight_glob in EXCLUDED_MODEL_WEIGHT_GLOBS:
        cmd.append(f"--noinclude-data-files={weight_glob}")

    if target_platform is TargetPlatform.WINDOWS:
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
    extra_args: Sequence[str],
) -> tuple[str, ...]:
    cmd: list[str] = [
        python_executable,
        "-m",
        "PyInstaller",
        "--onedir",
        "--noconfirm",
        "--clean",
        f"--name={APP_NAME}",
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
) -> BuildPlan:
    """Validate Track-B compliance and build a deterministic multi-file BuildPlan."""
    if onefile:
        raise OnefileForbiddenError(ONEFILE_REJECTION_REASON)
    _assert_no_onefile_tokens(extra_args)

    audit_track_b_packages(installed_packages)
    audit_no_bundled_model_weights(weight_audit_roots)

    resolved_entry = entry_point if entry_point is not None else (REPO_ROOT / ENTRY_POINT_RELATIVE)
    resolved_python = python_executable if python_executable is not None else sys.executable

    if backend is PackagingBackend.NUITKA:
        command = _build_nuitka_command(
            python_executable=resolved_python,
            entry_point=resolved_entry,
            output_dir=output_dir,
            target_platform=target_platform,
            extra_args=extra_args,
        )
    elif backend is PackagingBackend.PYINSTALLER_ONEDIR:
        command = _build_pyinstaller_onedir_command(
            python_executable=resolved_python,
            entry_point=resolved_entry,
            output_dir=output_dir,
            target_platform=target_platform,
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
        onefile_forbidden=True,
        track_b_verified=True,
    )


def execute_build_plan(plan: BuildPlan, *, dry_run: bool = False) -> int:
    """Execute a validated BuildPlan, or print the deterministic plan in dry-run mode."""
    _assert_no_onefile_tokens(plan.command)
    if dry_run:
        return 0
    Path(plan.output_dir).mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(list(plan.command), check=False)
    return int(completed.returncode)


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
