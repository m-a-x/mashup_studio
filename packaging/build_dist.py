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
import os
import platform
import re
import shutil
import struct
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
# On Linux and macOS, conda-forge Python depends on GPL-3 libreadline for interactive REPL
# use, which must never be shipped inside the Mashup Studio desktop bundle.
EXCLUDED_LINUX_NATIVE_LIBS: Final[tuple[str, ...]] = ("libreadline.so*",)
EXCLUDED_MACOS_NATIVE_LIBS: Final[tuple[str, ...]] = ("libreadline*.dylib",)

# Properly cased module names emitted alongside BANNED_TRACK_B_PACKAGES so
# case-sensitive Linux/macOS bundlers exclude mixed-case packages (PyQt5/PyQt6).
BANNED_TRACK_B_CASED_MODULE_ALIASES: Final[tuple[str, ...]] = (
    "PyQt",
    "PyQt5",
    "PyQt6",
)

# Conda environment packages that are build-time only or explicitly stripped from
# distributed bundles (not shipped to end users).
ALLOWED_CONDA_BUILD_OR_STRIPPED_PACKAGES: Final[frozenset[str]] = frozenset(
    {
        "binutils",
        "binutils-impl-linux-64",
        "kernel-headers-linux-64",
        "ld-impl-linux-64",
        "readline",
        "sysroot-linux-64",
    }
)

BANNED_NATIVE_LIB_PREFIXES: Final[tuple[str, ...]] = (
    "librubberband",
    "libx264",
    "libx265",
    "libessentia",
    "libreadline",
)

_BANNED_WINDOWS_DLL_PREFIXES: Final[tuple[str, ...]] = (
    *BANNED_NATIVE_LIB_PREFIXES,
    "rubberband",
    "x264",
    "x265",
    "essentia",
    "readline",
)

BUNDLED_FFMPEG_LIB_PREFIXES: Final[tuple[str, ...]] = (
    "libavdevice",
    "libavfilter",
    "libavformat",
    "libavcodec",
    "libswresample",
    "libswscale",
    "libavutil",
    "avdevice-",
    "avfilter-",
    "avformat-",
    "avcodec-",
    "swresample-",
    "swscale-",
    "avutil-",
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
    "libpulse-simple",
    "libpulse",
)

_GPL_LICENSE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![a-z])a?gpl(?:v\d|(?![a-z]))", re.IGNORECASE
)
_GPL_EXCEPTION_RE: Final[re.Pattern[str]] = re.compile(
    r"\bwith\s+[a-z0-9._-]*exception", re.IGNORECASE
)
_SPDX_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\(|\)|[^\s()]+")
_FFMPEG_GPL_FLAG_RE: Final[re.Pattern[str]] = re.compile(
    r"--enable-(?:gpl|nonfree|libx264|libx265)\b", re.IGNORECASE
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
        banned_prefixes = (
            _BANNED_WINDOWS_DLL_PREFIXES if lname.endswith(".dll") else BANNED_NATIVE_LIB_PREFIXES
        )
        for prefix in banned_prefixes:
            if lname.startswith(prefix):
                violations.append(str(path))
                break
    return violations


def _leaf_is_copyleft_only(leaf: str) -> bool:
    cleaned = leaf.strip()
    if not cleaned:
        return False
    if _GPL_EXCEPTION_RE.search(cleaned):
        return False
    return _GPL_LICENSE_RE.search(cleaned) is not None


def _tokenize_spdx_license(expr: str) -> list[tuple[str, str]]:
    """Tokenize SPDX-like expression into ('(', ''), (')', ''), ('AND'|'OR', ''), ('LEAF', text)."""
    raw_tokens = _SPDX_TOKEN_RE.findall(expr)
    tokens: list[tuple[str, str]] = []
    leaf_parts: list[str] = []

    def _flush_leaf() -> None:
        if leaf_parts:
            tokens.append(("LEAF", " ".join(leaf_parts)))
            leaf_parts.clear()

    for tok in raw_tokens:
        if tok in {"(", ")"}:
            _flush_leaf()
            tokens.append((tok, tok))
        elif tok.upper() in {"AND", "OR"}:
            _flush_leaf()
            tokens.append((tok.upper(), tok.upper()))
        else:
            leaf_parts.append(tok)
    _flush_leaf()
    return tokens


def _is_copyleft_only_license(license_expr: str) -> bool:
    """Return True if an SPDX-like license expression has no permissive/LGPL option.

    Evaluates proper boolean precedence (``()`` > ``AND`` > ``OR``):
    - ``A OR B`` is copyleft-only iff BOTH ``A`` and ``B`` are copyleft-only.
    - ``A AND B`` is copyleft-only iff EITHER ``A`` or ``B`` is copyleft-only.
    - A leaf term is copyleft-only iff it matches GPL/AGPL without a ``WITH *exception`` clause.
    """
    expr = license_expr.strip()
    if not expr:
        return False
    tokens = _tokenize_spdx_license(expr)
    if not tokens:
        return False

    pos = 0
    malformed = False

    def _parse_or() -> bool:
        nonlocal pos
        val = _parse_and()
        while pos < len(tokens) and tokens[pos][0] == "OR":
            pos += 1
            rhs = _parse_and()
            val = val and rhs
        return val

    def _parse_and() -> bool:
        nonlocal pos
        val = _parse_primary()
        while pos < len(tokens) and tokens[pos][0] == "AND":
            pos += 1
            rhs = _parse_primary()
            val = val or rhs
        return val

    def _parse_primary() -> bool:
        nonlocal pos, malformed
        if pos >= len(tokens):
            malformed = True
            return False
        kind, text = tokens[pos]
        if kind == "(":
            pos += 1
            if pos >= len(tokens) or tokens[pos][0] == ")":
                malformed = True
                if pos < len(tokens) and tokens[pos][0] == ")":
                    pos += 1
                return False
            inner = _parse_or()
            if pos < len(tokens) and tokens[pos][0] == ")":
                pos += 1
            else:
                malformed = True
            return inner
        if kind == "LEAF":
            pos += 1
            return _leaf_is_copyleft_only(text)
        # Unexpected operator/closing paren: mark malformed and advance safely
        malformed = True
        pos += 1
        return False

    result = _parse_or()
    if pos < len(tokens):
        malformed = True
    if malformed:
        # Fail closed conservatively on any malformed expression if any leaf is copyleft-only.
        return any(_leaf_is_copyleft_only(text) for kind, text in tokens if kind == "LEAF")
    return result


def verify_ffmpeg_binary_lgpl(ffmpeg_path: Path) -> None:
    """Probe an executable ffmpeg binary and reject GPL/nonfree configurations."""
    try:
        proc = subprocess.run(
            [str(ffmpeg_path), "-version"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as err:
        raise TrackBComplianceError(
            f"Unable to verify Track-B LGPL configuration of ffmpeg binary {ffmpeg_path}: {err}"
        ) from err
    output = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0 or not output.strip():
        raise TrackBComplianceError(
            f"Unable to verify Track-B LGPL configuration of ffmpeg binary {ffmpeg_path} "
            f"(exit={proc.returncode})."
        )
    match = _FFMPEG_GPL_FLAG_RE.search(output)
    if match is not None:
        raise TrackBComplianceError(
            f"Licensing Track B violation: ffmpeg binary {ffmpeg_path} is built with "
            f"prohibited flag {match.group(0)!r}."
        )


def _trace_unix_shared_deps(
    binary_path: Path,
    *,
    env_lib_dir: Path,
    target_platform: TargetPlatform,
) -> list[tuple[Path, str]]:
    """Collect non-system shared library dependencies inside ``env_lib_dir`` for a binary."""
    if not env_lib_dir.is_dir():
        return []
    try:
        resolved_lib_root = env_lib_dir.resolve()
    except OSError:
        return []

    raw_paths: list[Path] = []
    if target_platform is TargetPlatform.LINUX and shutil.which("ldd"):
        try:
            proc = subprocess.run(
                ["ldd", str(binary_path)],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0:
            return []
        for line in proc.stdout.splitlines():
            if "=>" not in line:
                continue
            lhs_raw, rhs_raw = line.split("=>", 1)
            lhs_soname = lhs_raw.strip()
            lhs_lower = lhs_soname.lower()
            lhs_base_lower = Path(lhs_soname).name.lower() if lhs_soname else ""
            if any(
                lhs_lower.startswith(pfx) or lhs_base_lower.startswith(pfx)
                for pfx in BANNED_NATIVE_LIB_PREFIXES
            ):
                raise TrackBComplianceError(
                    f"Licensing Track B violation: {binary_path.name} depends on banned native "
                    f"library {lhs_soname!r}."
                )
            rhs = rhs_raw.strip()
            if not rhs or rhs.startswith("not found"):
                continue
            lib_token = rhs.split(" (", 1)[0].strip()
            if lib_token:
                lib_path = Path(lib_token)
                if any(lib_path.name.lower().startswith(pfx) for pfx in BANNED_NATIVE_LIB_PREFIXES):
                    raise TrackBComplianceError(
                        f"Licensing Track B violation: {binary_path.name} depends on banned native "
                        f"library {lib_path.name!r}."
                    )
                raw_paths.append(lib_path)
    elif target_platform is TargetPlatform.MACOS and shutil.which("otool"):
        queue: list[Path] = [binary_path]
        visited: set[Path] = set()
        while queue:
            cur = queue.pop(0)
            try:
                cur_real = cur.resolve()
            except OSError:
                continue
            if cur_real in visited:
                continue
            visited.add(cur_real)
            try:
                proc = subprocess.run(
                    ["otool", "-L", str(cur)],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            if proc.returncode != 0:
                continue
            for line in proc.stdout.splitlines()[1:]:
                dep_token = line.strip().split(" (", 1)[0].strip()
                if not dep_token:
                    continue
                dep_name = Path(dep_token).name
                if any(dep_name.lower().startswith(pfx) for pfx in BANNED_NATIVE_LIB_PREFIXES):
                    raise TrackBComplianceError(
                        f"Licensing Track B violation: {binary_path.name} depends on banned native "
                        f"library {dep_name!r}."
                    )
                if dep_token.startswith("@rpath/"):
                    rel_part = Path(dep_token.removeprefix("@rpath/"))
                    if not rel_part.name:
                        continue
                    try:
                        cand = (resolved_lib_root / rel_part.parent).resolve() / rel_part.name
                    except OSError:
                        continue
                elif dep_token.startswith("@loader_path/"):
                    rel_part = Path(dep_token.removeprefix("@loader_path/"))
                    if not rel_part.name:
                        continue
                    try:
                        cand = (cur.parent / rel_part.parent).resolve() / rel_part.name
                    except OSError:
                        continue
                elif dep_token.startswith("@executable_path/"):
                    rel_part = Path(dep_token.removeprefix("@executable_path/"))
                    if not rel_part.name:
                        continue
                    try:
                        cand = (binary_path.parent / rel_part.parent).resolve() / rel_part.name
                    except OSError:
                        continue
                else:
                    cand = Path(dep_token)
                if cand.is_file():
                    raw_paths.append(cand)
                    try:
                        cand_real = cand.resolve()
                    except OSError:
                        continue
                    if cand_real.is_relative_to(resolved_lib_root) and cand_real not in visited:
                        queue.append(cand)

    results: list[tuple[Path, str]] = []
    seen_results: set[tuple[str, str]] = set()
    for raw_path in raw_paths:
        if not raw_path.is_file():
            continue
        lname = raw_path.name.lower()
        if any(lname.startswith(pfx) for pfx in BANNED_NATIVE_LIB_PREFIXES):
            raise TrackBComplianceError(
                f"Licensing Track B violation: {binary_path.name} depends on banned native "
                f"library {raw_path.name!r}."
            )
        try:
            resolved = raw_path.resolve()
            rel_to_lib = resolved.relative_to(resolved_lib_root)
        except (OSError, ValueError):
            continue
        rel_parent = rel_to_lib.parent.as_posix()
        dest_dir = "lib" if rel_parent in {"", "."} else f"lib/{rel_parent}"
        # Keep the DT_NEEDED / LC_LOAD_DYLIB SONAME path (raw_path) verbatim while
        # cleaning redundant `/./` or `/../` path segments when the normalized path matches.
        norm_src = Path(os.path.normpath(str(raw_path)))
        src_path = norm_src if norm_src.is_file() else raw_path
        res_key = (dest_dir, src_path.name)
        if res_key in seen_results:
            continue
        seen_results.add(res_key)
        results.append((src_path, dest_dir))
    return results


def _parse_pe_imported_dlls(pe_path: Path) -> tuple[str, ...]:
    """Parse imported and delay-loaded DLL names from a Windows PE32/PE32+ binary.

    Pure-Python ``struct`` implementation requiring zero third-party packages. Returns an
    empty tuple if ``pe_path`` is unreadable, truncated, or not a valid PE image.
    """
    try:
        data = pe_path.read_bytes()
    except OSError:
        return ()

    data_len = len(data)
    if data_len < 0x40 or data[:2] != b"MZ":
        return ()

    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if e_lfanew + 24 > data_len or data[e_lfanew : e_lfanew + 4] != b"PE\x00\x00":
        return ()

    coff_off = e_lfanew + 4
    _machine, num_sections, _ts, _sym_ptr, _num_syms, opt_size, _chars = struct.unpack_from(
        "<HHIIIHH", data, coff_off
    )
    opt_off = coff_off + 20
    sec_off = opt_off + opt_size
    if opt_size < 2 or sec_off > data_len or sec_off + num_sections * 40 > data_len:
        return ()

    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x10B:  # PE32
        num_rva_off = opt_off + 92
        dd_off = opt_off + 96
    elif magic == 0x20B:  # PE32+ (64-bit)
        num_rva_off = opt_off + 108
        dd_off = opt_off + 112
    else:
        return ()

    if num_rva_off + 4 > sec_off:
        return ()
    num_rva_and_sizes = struct.unpack_from("<I", data, num_rva_off)[0]
    max_dirs_in_opt = max(0, (sec_off - dd_off) // 8)
    effective_dirs = min(num_rva_and_sizes, max_dirs_in_opt)

    sections: list[tuple[int, int, int, int]] = []
    for idx in range(num_sections):
        entry_off = sec_off + idx * 40
        _name, virt_size, virt_addr, raw_size, raw_ptr = struct.unpack_from(
            "<8sIIII", data, entry_off
        )
        sections.append((virt_addr, virt_size, raw_size, raw_ptr))

    def _rva_to_offset(rva: int) -> int | None:
        for virt_addr, virt_size, raw_size, raw_ptr in sections:
            span = max(virt_size, raw_size)
            if virt_addr <= rva < virt_addr + span:
                delta = rva - virt_addr
                if delta < raw_size:
                    file_off = raw_ptr + delta
                    if 0 <= file_off < data_len:
                        return file_off
                return None
        return None

    def _read_c_string(file_off: int) -> str:
        end = data.find(b"\x00", file_off, min(data_len, file_off + 512))
        if end < 0 or end == file_off:
            return ""
        return data[file_off:end].decode("utf-8", errors="ignore").strip()

    dll_names: list[str] = []
    seen_lower: set[str] = set()

    def _record_dll(name: str) -> None:
        if not name:
            return
        key = name.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            dll_names.append(name)

    # IMAGE_DIRECTORY_ENTRY_IMPORT (index 1)
    if effective_dirs > 1:
        imp_rva, imp_size = struct.unpack_from("<II", data, dd_off + 8)
        if imp_rva != 0:
            imp_off = _rva_to_offset(imp_rva)
            if imp_off is not None:
                limit = (
                    min(data_len, imp_off + imp_size)
                    if imp_size > 0
                    else min(data_len, imp_off + 4096 * 20)
                )
                cur = imp_off
                while cur + 20 <= limit:
                    orig_thunk, ts, fwd, name_rva, first_thunk = struct.unpack_from(
                        "<IIIII", data, cur
                    )
                    if (
                        orig_thunk == 0
                        and ts == 0
                        and fwd == 0
                        and name_rva == 0
                        and first_thunk == 0
                    ):
                        break
                    if name_rva != 0:
                        name_off = _rva_to_offset(name_rva)
                        if name_off is not None:
                            _record_dll(_read_c_string(name_off))
                    cur += 20

    # IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT (index 13)
    if effective_dirs > 13:
        delay_rva, delay_size = struct.unpack_from("<II", data, dd_off + 13 * 8)
        if delay_rva != 0:
            delay_off = _rva_to_offset(delay_rva)
            if delay_off is not None:
                limit = (
                    min(data_len, delay_off + delay_size)
                    if delay_size > 0
                    else min(data_len, delay_off + 4096 * 32)
                )
                cur = delay_off
                while cur + 32 <= limit:
                    gr_attrs, name_rva = struct.unpack_from("<II", data, cur)
                    if gr_attrs == 0 and name_rva == 0:
                        break
                    # Bit 0 of grAttrs (dlattrRva == 1) indicates RVA-based descriptors (modern PE)
                    if (gr_attrs & 1) != 0 and name_rva != 0:
                        name_off = _rva_to_offset(name_rva)
                        if name_off is not None:
                            _record_dll(_read_c_string(name_off))
                    cur += 32

    return tuple(dll_names)


def _trace_windows_pe_deps(
    binary_path: Path,
    *,
    env_bin_dir: Path,
) -> list[tuple[Path, str]]:
    """Transitively trace non-system conda-forge DLL dependencies of a Windows PE binary.

    Enforces Licensing Track B banned-prefix checks against every imported DLL name
    (including unresolved dependencies) and returns ``(dll_path, "bin")`` entries for
    all non-system DLLs resolved inside ``env_bin_dir``.
    """
    env_bin_map: dict[str, Path] = {}
    resolved_bin_root: Path | None = None
    if env_bin_dir.is_dir():
        try:
            resolved_bin_root = env_bin_dir.resolve()
        except OSError:
            resolved_bin_root = None
        if resolved_bin_root is not None:
            for entry in sorted(env_bin_dir.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_file():
                    env_bin_map.setdefault(entry.name.lower(), entry)

    queue: list[Path] = [binary_path]
    visited: set[Path] = set()
    results: list[tuple[Path, str]] = []
    seen_dest: set[str] = set()

    while queue:
        cur = queue.pop(0)
        try:
            cur_real = cur.resolve()
        except OSError:
            continue
        if cur_real in visited:
            continue
        visited.add(cur_real)

        for dll_name in _parse_pe_imported_dlls(cur):
            base_name = Path(dll_name.replace("\\", "/")).name
            lname = base_name.lower()
            if any(lname.startswith(pfx) for pfx in _BANNED_WINDOWS_DLL_PREFIXES):
                raise TrackBComplianceError(
                    f"Licensing Track B violation: {binary_path.name} depends on banned native "
                    f"library {base_name!r}."
                )
            if resolved_bin_root is None:
                continue
            cand = env_bin_map.get(lname)
            if cand is None or not cand.is_file():
                continue
            try:
                cand_real = cand.resolve()
            except OSError:
                continue
            if not cand_real.is_relative_to(resolved_bin_root):
                continue
            if lname not in seen_dest:
                seen_dest.add(lname)
                results.append((cand, "bin"))
            if cand_real not in visited:
                queue.append(cand)

    return results


def audit_track_b_packages(
    installed_packages: Iterable[str] | None = None,
    *,
    conda_meta_dir: Path | None = None,
    dist_dir: Path | None = None,
) -> tuple[str, ...]:
    """Verify no banned GPL/AGPL or research-only packages or native libs are present.

    Inspects Python package metadata, conda-forge ``conda-meta/*.json`` metadata
    (including enforcing LGPL ``ffmpeg`` builds and checking package license fields),
    and optional built ``dist_dir`` native shared libraries. Returns the sorted tuple
    of normalized package names inspected, or raises :class:`TrackBComplianceError` on
    any violation.
    """
    banned_normalized = {_normalize_pkg_name(pkg) for pkg in BANNED_TRACK_B_PACKAGES}

    if installed_packages is None:
        discovered = [
            dist.metadata["Name"]
            for dist in importlib.metadata.distributions()
            if dist.metadata is not None and dist.metadata.get("Name")
        ]
        resolved_conda_meta: Path | None = (
            conda_meta_dir if conda_meta_dir is not None else (Path(sys.prefix) / "conda-meta")
        )
    else:
        discovered = list(installed_packages)
        resolved_conda_meta = conda_meta_dir

    gpl_violations: list[str] = []
    if resolved_conda_meta is not None and resolved_conda_meta.is_dir():
        for name, build, lic in _iter_conda_meta_records(resolved_conda_meta):
            discovered.append(name)
            norm_name = _normalize_pkg_name(name)
            build_lower = build.lower()
            if norm_name == "ffmpeg" and (
                ("gpl" in build_lower and "lgpl" not in build_lower)
                or _is_copyleft_only_license(lic)
            ):
                gpl_violations.append(f"ffmpeg (build={build}, license={lic})")
            elif (
                norm_name not in ALLOWED_CONDA_BUILD_OR_STRIPPED_PACKAGES
                and norm_name not in banned_normalized
                and _is_copyleft_only_license(lic)
            ):
                gpl_violations.append(f"{name} (license={lic})")

    normalized = sorted({_normalize_pkg_name(pkg) for pkg in discovered if pkg.strip()})
    violations = [pkg for pkg in normalized if pkg in banned_normalized]
    violations.extend(gpl_violations)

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
    """Locate LGPL ffmpeg, wgpu-native, and libsndfile/codec/PortAudio libs to bundle."""
    prefix = env_prefix if env_prefix is not None else Path(sys.prefix)
    host = detect_host_platform()
    found: list[tuple[Path, str]] = []
    seen_dest_entries: set[tuple[str, str]] = set()
    unix_trace_targets: list[Path] = []
    windows_trace_targets: list[Path] = []

    def _add(src: Path, dest_dir: str) -> None:
        if not src.is_file():
            return
        lname = src.name.lower()
        banned_prefixes = (
            _BANNED_WINDOWS_DLL_PREFIXES
            if target_platform is TargetPlatform.WINDOWS
            else BANNED_NATIVE_LIB_PREFIXES
        )
        if any(lname.startswith(pfx) for pfx in banned_prefixes):
            return
        key = (dest_dir, src.name)
        if key in seen_dest_entries:
            return
        seen_dest_entries.add(key)
        found.append((src, dest_dir))

    # 1. LGPL ffmpeg binary -> bundled into bin/ inside the app directory
    ffmpeg_candidates: list[Path] = []
    if target_platform is TargetPlatform.WINDOWS:
        ffmpeg_candidates.extend(
            (prefix / "Library" / "bin" / "ffmpeg.exe", prefix / "Scripts" / "ffmpeg.exe")
        )
    else:
        ffmpeg_candidates.append(prefix / "bin" / "ffmpeg")

    ffmpeg_path: Path | None = None
    ffmpeg_from_system_path = False
    for cand in ffmpeg_candidates:
        if cand.is_file():
            ffmpeg_path = cand
            break
    if ffmpeg_path is None and target_platform is host:
        which_ff = shutil.which("ffmpeg")
        if which_ff:
            ffmpeg_path = Path(which_ff)
            ffmpeg_from_system_path = True

    if ffmpeg_path is not None:
        # Always verify system PATH fallback (and host conda binaries) are LGPL / non-GPL.
        if ffmpeg_from_system_path or (target_platform is host and env_prefix is None):
            verify_ffmpeg_binary_lgpl(ffmpeg_path)
        _add(ffmpeg_path, "bin")
        if target_platform is TargetPlatform.WINDOWS:
            windows_trace_targets.append(ffmpeg_path)
        elif target_platform is host:
            unix_trace_targets.append(ffmpeg_path)

    # 2. conda-forge libsndfile + FFmpeg + permissive/LGPL codec & PortAudio shared libraries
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

    codec_prefixes = tuple(p.lower() for p in BUNDLED_AUDIO_CODEC_LIB_PREFIXES)
    ffmpeg_lib_prefixes = tuple(p.lower() for p in BUNDLED_FFMPEG_LIB_PREFIXES)
    all_prefixes = codec_prefixes + ffmpeg_lib_prefixes

    for lib_dir in lib_dirs:
        if not lib_dir.is_dir():
            continue
        candidates = [
            entry
            for entry in lib_dir.iterdir()
            if entry.is_file()
            and _is_target_shared_lib(entry.name)
            and any(entry.name.lower().startswith(pfx) for pfx in all_prefixes)
        ]
        candidates.sort(key=lambda p: _shared_lib_priority(p.name))
        seen_real_non_dlopen: set[Path] = set()
        for entry in candidates:
            lname = entry.name.lower()
            is_dlopen_runtime = lname.startswith(
                (
                    "libsndfile",
                    "sndfile",
                    "libportaudio",
                    "portaudio",
                    "libpulse-simple",
                    "libpulse",
                )
            )
            is_ffmpeg_lib = any(lname.startswith(pfx) for pfx in ffmpeg_lib_prefixes)
            # Keep major SONAME (libsndfile.so.1) AND unversioned alias (libsndfile.so /
            # libportaudio.so) for dlopen()/DT_NEEDED parity, while skipping redundant
            # full-patch duplicates (e.g. libsndfile.so.1.0.37) once an alias is added.
            priority = _shared_lib_priority(entry.name)[0]
            try:
                real = entry.resolve()
            except OSError:
                real = entry
            if (not is_dlopen_runtime or priority >= 2) and real in seen_real_non_dlopen:
                continue
            seen_real_non_dlopen.add(real)
            if target_platform is TargetPlatform.WINDOWS:
                if is_ffmpeg_lib:
                    _add(entry, "bin")
                else:
                    # Codec DLLs go to root (Python/soundfile/PortAudio) & bin/ (ffmpeg.exe).
                    _add(entry, ".")
                    _add(entry, "bin")
                if lname.startswith(("sndfile", "libsndfile", "portaudio", "libportaudio")):
                    windows_trace_targets.append(entry)
            else:
                _add(entry, "lib")
                if target_platform is host and lname.startswith(
                    ("libsndfile", "libportaudio", "libpulse-simple")
                ):
                    unix_trace_targets.append(entry)

    # 3. wgpu-native shared library -> bundled into wgpu/resources so frozen Nuitka &
    #    PyInstaller bundles always satisfy wgpu's importlib.resources lookup at startup.
    wgpu_prefix = "wgpu_native" if target_platform is TargetPlatform.WINDOWS else "libwgpu_native"
    seen_wgpu_real: set[Path] = set()
    for lib_dir in lib_dirs:
        if not lib_dir.is_dir():
            continue
        wgpu_candidates = [
            entry
            for entry in lib_dir.iterdir()
            if entry.is_file()
            and _is_target_shared_lib(entry.name)
            and entry.name.lower().startswith(wgpu_prefix)
        ]
        wgpu_candidates.sort(key=lambda p: _shared_lib_priority(p.name))
        for entry in wgpu_candidates:
            priority = _shared_lib_priority(entry.name)[0]
            try:
                real = entry.resolve()
            except OSError:
                real = entry
            if priority >= 2 and real in seen_wgpu_real:
                continue
            seen_wgpu_real.add(real)
            _add(entry, "wgpu/resources")
            if target_platform is TargetPlatform.WINDOWS:
                windows_trace_targets.append(entry)
            elif target_platform is host:
                unix_trace_targets.append(entry)

    # 4. Trace exact runtime non-system shared library dependencies (DT_NEEDED / LC_LOAD_DYLIB
    #    on Unix hosts; PE import tables on Windows targets) so versioned SONAMEs like
    #    libvorbis.so.0.4.9 / libasound.so.2 and transitive conda-forge DLLs are never missed.
    if target_platform is TargetPlatform.WINDOWS:
        traced_win: set[Path] = set()
        win_bin_dir = prefix / "Library" / "bin"
        for target in windows_trace_targets:
            try:
                target_real = target.resolve()
            except OSError:
                target_real = target
            if target_real in traced_win:
                continue
            traced_win.add(target_real)
            for dep_src, dep_dest in _trace_windows_pe_deps(target, env_bin_dir=win_bin_dir):
                _add(dep_src, dep_dest)
    elif target_platform is host:
        traced_unix: set[Path] = set()
        unix_lib_dir = prefix / "lib"
        for target in unix_trace_targets:
            try:
                target_real = target.resolve()
            except OSError:
                target_real = target
            if target_real in traced_unix:
                continue
            traced_unix.add(target_real)
            for dep_src, dep_dest in _trace_unix_shared_deps(
                target,
                env_lib_dir=unix_lib_dir,
                target_platform=target_platform,
            ):
                _add(dep_src, dep_dest)

    return tuple(found)


def prune_disallowed_bundle_files(
    dist_root: Path,
    *,
    target_platform: TargetPlatform,
) -> tuple[Path, ...]:
    """Remove any model weight files or Linux/macOS GPL-3 libreadline from a built bundle."""
    if not dist_root.is_dir():
        return ()
    removed: list[Path] = []
    for pattern in EXCLUDED_MODEL_WEIGHT_GLOBS:
        for match in sorted(dist_root.rglob(pattern)):
            if match.is_file():
                match.unlink(missing_ok=True)
                removed.append(match)
    excluded_native_patterns: tuple[str, ...] = ()
    if target_platform is TargetPlatform.LINUX:
        excluded_native_patterns = EXCLUDED_LINUX_NATIVE_LIBS
    elif target_platform is TargetPlatform.MACOS:
        excluded_native_patterns = EXCLUDED_MACOS_NATIVE_LIBS
    for pattern in excluded_native_patterns:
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
    for idx, token in enumerate(tokens):
        lower = token.strip().lower()
        if (
            lower == "--onefile"
            or lower == "-f"
            or lower.startswith("--onefile=")
            or lower.startswith("--onefile-")
            or lower.startswith("--mode=onefile")
        ):
            raise OnefileForbiddenError(ONEFILE_REJECTION_REASON)
        if lower == "--mode" and idx + 1 < len(tokens):
            next_val = tokens[idx + 1].strip().lower()
            if next_val.startswith("onefile"):
                raise OnefileForbiddenError(ONEFILE_REJECTION_REASON)


def _banned_module_exclusions() -> tuple[str, ...]:
    return tuple(sorted(set(BANNED_TRACK_B_PACKAGES) | set(BANNED_TRACK_B_CASED_MODULE_ALIASES)))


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

    # Bundle LGPL ffmpeg + wgpu-native + conda-forge libsndfile/codec shared libraries
    emitted_nuitka_dests: set[str] = set()
    for src_path, dest_dir in bundled_binaries:
        rel_dest = src_path.name if dest_dir in {"", "."} else f"{dest_dir}/{src_path.name}"
        if rel_dest not in emitted_nuitka_dests:
            emitted_nuitka_dests.add(rel_dest)
            cmd.append(f"--include-data-files={src_path}={rel_dest}")
        # Ensure Windows `soundfile` discovers conda-forge sndfile.dll via both
        # ctypes.util.find_library("sndfile"), dlopen("libsndfile.dll"), and _soundfile_data.
        if (
            target_platform is TargetPlatform.WINDOWS
            and dest_dir in {"", "."}
            and src_path.name.lower() == "sndfile.dll"
        ):
            for alias_dest in ("libsndfile.dll", "_soundfile_data/libsndfile_x64.dll"):
                if alias_dest not in emitted_nuitka_dests:
                    emitted_nuitka_dests.add(alias_dest)
                    cmd.append(f"--include-data-files={src_path}={alias_dest}")

    # Explicitly exclude banned Track-B copyleft/non-commercial modules and heavy optional torch
    for banned in _banned_module_exclusions():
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
        for excluded_lib in EXCLUDED_MACOS_NATIVE_LIBS:
            cmd.append(f"--noinclude-dlls={excluded_lib}")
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

    for banned in _banned_module_exclusions():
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

    audit_track_b_packages(
        installed_packages,
        conda_meta_dir=(env_prefix / "conda-meta") if env_prefix is not None else None,
    )
    audit_no_bundled_model_weights(weight_audit_roots)

    resolved_entry = entry_point if entry_point is not None else (REPO_ROOT / ENTRY_POINT_RELATIVE)
    resolved_python = python_executable if python_executable is not None else sys.executable
    bundled_binaries = _discover_bundled_binaries(target_platform, env_prefix=env_prefix)
    if target_platform is TargetPlatform.LINUX:
        excluded_native_libs: tuple[str, ...] = EXCLUDED_LINUX_NATIVE_LIBS
    elif target_platform is TargetPlatform.MACOS:
        excluded_native_libs = EXCLUDED_MACOS_NATIVE_LIBS
    else:
        excluded_native_libs = ()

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
    except OnefileForbiddenError as err:
        sys.stderr.write(f"ERROR [onefile-forbidden]: {err}\n")
        return 2
    except TrackBComplianceError as err:
        sys.stderr.write(f"ERROR [track-b-compliance]: {err}\n")
        return 3
    except PackagingError as err:
        sys.stderr.write(f"ERROR [packaging]: {err}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
