"""Verification tests for multi-file desktop packaging, Track-B audits, & OS signing scripts.

Tests cover:
- ``packaging/build_dist.py`` dry-run plans for BOTH ``nuitka`` (``--standalone``) and
  ``pyinstaller-onedir`` (``--onedir``) across ``linux``, ``windows``, and ``macos``.
- Hard rejection of ``--onefile`` and ``-F`` via both Python API and CLI.
- Licensing Track B banned-package & bundled-model-weight compliance guards.
- Valid XML ``plistlib`` parsing of ``packaging/macos/entitlements.plist``.
- Structural verification of ``packaging/windows/mashup_studio.iss`` (multi-file ``--onedir``,
  ``.mashup`` association, ``WIN_PD_OVERRIDE_*`` note, ``SignTool``).
- ``bash -n`` syntax verification and ``--dry-run`` execution of
  ``packaging/macos/sign_and_notarize.sh``.
"""

from __future__ import annotations

import importlib.util
import json
import plistlib
import struct
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGING_DIR = REPO_ROOT / "packaging"
BUILD_DIST_PATH = PACKAGING_DIR / "build_dist.py"
INNO_ISS_PATH = PACKAGING_DIR / "windows" / "mashup_studio.iss"
ENTITLEMENTS_PLIST_PATH = PACKAGING_DIR / "macos" / "entitlements.plist"
SIGN_SCRIPT_PATH = PACKAGING_DIR / "macos" / "sign_and_notarize.sh"
PACKAGING_README_PATH = PACKAGING_DIR / "README.md"


def _load_build_dist_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mashup_packaging_build_dist", BUILD_DIST_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Nuitka --standalone & PyInstaller --onedir Dry-Run Plans
# ---------------------------------------------------------------------------


class TestBuildDistPlans:
    @pytest.mark.parametrize("target_os", ["linux", "windows", "macos"])
    def test_nuitka_standalone_dry_run_all_platforms(
        self,
        target_os: str,
        tmp_path: Path,
    ) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(BUILD_DIST_PATH),
                "--backend",
                "nuitka",
                "--dry-run",
                "--json",
                "--platform",
                target_os,
                "--output-dir",
                str(tmp_path / "dist"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        plan: dict[str, Any] = json.loads(proc.stdout)
        cmd = plan["command"]
        assert isinstance(cmd, list)
        assert plan["backend"] == "nuitka"
        assert plan["target_platform"] == target_os
        assert plan["onefile_forbidden"] is True
        assert plan["track_b_verified"] is True

        # Mandatory Nuitka standalone & PySide6 / wgpu / compiled extension flags
        assert "--standalone" in cmd
        assert "--enable-plugin=pyside6" in cmd
        expected_folder = "Mashup Studio" if target_os == "macos" else "mashup-studio"
        assert f"--output-folder-name={expected_folder}" in cmd
        assert "--include-package=wgpu" in cmd
        assert "--include-package-data=wgpu" in cmd
        assert "--include-package=rendercanvas" in cmd
        assert "--include-package=pyloudnorm" in cmd
        assert "--include-package=pyrekordbox" in cmd
        assert "--include-module=mashup_studio._dsp_stretch" in cmd
        assert "--include-module=mashup_studio._rt_audio" in cmd

        # Track-B copyleft and model weight exclusions
        for banned in (
            "mutagen",
            "pedalboard",
            "librubberband",
            "essentia",
            "aalink",
            "pyqt5",
            "pyqt6",
            "pyqt",
            "libx264",
            "libx265",
            "x264",
            "x265",
        ):
            assert f"--nofollow-import-to={banned}" in cmd
        assert "--noinclude-data-files=*.onnx" in cmd
        assert "--noinclude-data-files=*.ckpt" in cmd

        # Strict --onefile ban
        assert "--onefile" not in cmd
        assert "-F" not in cmd

        if target_os == "linux":
            assert "--noinclude-dlls=libreadline.so*" in cmd
            assert any("ffmpeg" in b for b in plan["bundled_binaries"])
            assert any(Path(b).name == "libsndfile.so.1" for b in plan["bundled_binaries"])
        elif target_os == "windows":
            assert "--windows-console-mode=disable" in cmd
            assert "packaging/windows/mashup_studio.iss" in plan["packaging_artifacts"]
        elif target_os == "macos":
            assert "--macos-create-app-bundle" in cmd
            assert "--macos-target-arch=arm64" in cmd
            assert "--noinclude-dlls=libreadline*.dylib" in cmd
            assert "libreadline*.dylib" in plan["excluded_native_libs"]
            assert "packaging/macos/entitlements.plist" in plan["packaging_artifacts"]
            assert "packaging/macos/sign_and_notarize.sh" in plan["packaging_artifacts"]

    @pytest.mark.parametrize("target_os", ["linux", "windows", "macos"])
    def test_pyinstaller_onedir_dry_run_all_platforms(
        self,
        target_os: str,
        tmp_path: Path,
    ) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(BUILD_DIST_PATH),
                "--backend",
                "pyinstaller-onedir",
                "--dry-run",
                "--json",
                "--platform",
                target_os,
                "--output-dir",
                str(tmp_path / "dist"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        plan: dict[str, Any] = json.loads(proc.stdout)
        cmd = plan["command"]
        assert isinstance(cmd, list)
        assert plan["backend"] == "pyinstaller-onedir"
        assert plan["target_platform"] == target_os
        assert plan["onefile_forbidden"] is True

        # Multi-file --onedir keeping wgpu site-packages & wgpu-native hook intact
        assert "--onedir" in cmd
        assert "--collect-all=wgpu" in cmd
        assert "--copy-metadata=wgpu" in cmd
        assert "--collect-all=rendercanvas" in cmd
        assert "--collect-submodules=pyloudnorm" in cmd
        assert "--collect-all=pyrekordbox" in cmd
        assert "--hidden-import=mashup_studio._dsp_stretch" in cmd
        assert "--hidden-import=mashup_studio._rt_audio" in cmd

        # Track-B banned exclusions
        for banned in (
            "mutagen",
            "pedalboard",
            "librubberband",
            "essentia",
            "aalink",
            "pyqt5",
            "pyqt6",
            "pyqt",
            "libx264",
            "libx265",
            "x264",
            "x265",
        ):
            assert f"--exclude-module={banned}" in cmd

        # Strict --onefile ban
        assert "--onefile" not in cmd
        assert "-F" not in cmd

        if target_os == "macos":
            assert "--target-arch=arm64" in cmd
            assert "--windowed" in cmd
        elif target_os == "windows":
            assert "--windowed" in cmd

    @pytest.mark.parametrize("bad_flag", ["--onefile", "-F"])
    def test_onefile_is_hard_rejected_via_cli_and_api(
        self,
        bad_flag: str,
        tmp_path: Path,
    ) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(BUILD_DIST_PATH),
                "--backend",
                "pyinstaller-onedir",
                "--dry-run",
                bad_flag,
                "--output-dir",
                str(tmp_path / "dist"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2
        assert "onefile" in proc.stderr.lower()

        mod = _load_build_dist_module()
        with pytest.raises(mod.OnefileForbiddenError):
            mod.build_distribution_plan(
                backend=mod.PackagingBackend.NUITKA,
                target_platform=mod.TargetPlatform.LINUX,
                output_dir=tmp_path / "dist",
                onefile=True,
            )
        with pytest.raises(mod.OnefileForbiddenError):
            mod.build_distribution_plan(
                backend=mod.PackagingBackend.PYINSTALLER_ONEDIR,
                target_platform=mod.TargetPlatform.WINDOWS,
                output_dir=tmp_path / "dist",
                extra_args=(bad_flag,),
            )


# ---------------------------------------------------------------------------
# 2. Licensing Track B Banned-Package & Model-Weight Guards
# ---------------------------------------------------------------------------


class TestTrackBPackagingGuards:
    def test_active_environment_passes_track_b_audit(self) -> None:
        mod = _load_build_dist_module()
        inspected = mod.audit_track_b_packages()
        assert len(inspected) > 0
        mod.audit_no_bundled_model_weights()

    @pytest.mark.parametrize(
        "banned_pkg",
        [
            "mutagen",
            "pedalboard",
            "librubberband",
            "essentia",
            "aalink",
            "madmom",
            "htdemucs",
            "pyqt5",
            "pyqt6",
            "pyqt",
            "libx264",
            "libx265",
            "x264",
            "x265",
        ],
    )
    def test_banned_track_b_package_raises_compliance_error(self, banned_pkg: str) -> None:
        mod = _load_build_dist_module()
        with pytest.raises(mod.TrackBComplianceError, match=banned_pkg):
            mod.audit_track_b_packages(["PySide6", "wgpu", "pyrekordbox", banned_pkg])

    def test_bundled_model_weight_file_rejected(self, tmp_path: Path) -> None:
        mod = _load_build_dist_module()
        fake_weight = tmp_path / "vocal_model.onnx"
        fake_weight.write_bytes(b"fake-onnx")
        with pytest.raises(mod.TrackBComplianceError, match=r"vocal_model\.onnx"):
            mod.audit_no_bundled_model_weights([tmp_path])

    def test_conda_meta_gpl_ffmpeg_and_dist_libreadline_rejected(self, tmp_path: Path) -> None:
        mod = _load_build_dist_module()
        conda_meta = tmp_path / "conda-meta"
        conda_meta.mkdir()
        (conda_meta / "ffmpeg-7.0-gpl_h1234_0.json").write_text(
            json.dumps({"name": "ffmpeg", "build": "gpl_h1234_0", "license": "GPL-3.0"}),
            encoding="utf-8",
        )
        with pytest.raises(mod.TrackBComplianceError, match="ffmpeg"):
            mod.audit_track_b_packages(["PySide6"], conda_meta_dir=conda_meta)

        dist_dir = tmp_path / "dist_linux"
        dist_dir.mkdir()
        readline_so = dist_dir / "libreadline.so.8"
        readline_so.write_bytes(b"fake-elf")
        weight_file = dist_dir / "leaked.onnx"
        weight_file.write_bytes(b"fake-onnx")
        with pytest.raises(mod.TrackBComplianceError, match="libreadline"):
            mod.audit_track_b_packages(["PySide6"], dist_dir=dist_dir)

        pruned = mod.prune_disallowed_bundle_files(
            dist_dir, target_platform=mod.TargetPlatform.LINUX
        )
        assert readline_so in pruned
        assert weight_file in pruned
        assert not readline_so.exists()
        assert not weight_file.exists()
        mod.audit_track_b_packages(["PySide6"], dist_dir=dist_dir)
        mod.audit_no_bundled_model_weights([dist_dir])


# ---------------------------------------------------------------------------
# 3. macOS Entitlements Plist, Windows InnoSetup Script, & macOS Signing Script
# ---------------------------------------------------------------------------


class TestPlatformPackagingArtifacts:
    def test_macos_entitlements_plist_valid_xml_and_hardened_runtime_keys(self) -> None:
        assert ENTITLEMENTS_PLIST_PATH.is_file()
        parsed = plistlib.loads(ENTITLEMENTS_PLIST_PATH.read_bytes())
        assert isinstance(parsed, dict)
        assert parsed.get("com.apple.security.cs.allow-unsigned-executable-memory") is True
        assert parsed.get("com.apple.security.cs.allow-jit") is True
        assert parsed.get("com.apple.security.cs.disable-library-validation") is True
        assert "com.apple.security.device.audio-input" not in parsed

    def test_windows_innosetup_script_onedir_association_signtool_and_override_note(self) -> None:
        assert INNO_ISS_PATH.is_file()
        text = INNO_ISS_PATH.read_text(encoding="utf-8")
        assert "[Setup]" in text
        assert "[Files]" in text
        assert "[Registry]" in text
        assert "recursesubdirs" in text
        assert ".mashup" in text
        assert '--project ""%1""' in text
        assert "SignTool=" in text
        assert "WIN_PD_OVERRIDE_LOCAL_APPDATA" in text
        assert "WIN_PD_OVERRIDE_APPDATA" in text
        assert "WIN_PD_OVERRIDE_DATA_DIR" not in text
        assert "NEVER package `--onefile`" in text

        # SignTool and SignedUninstaller MUST be guarded inside #ifdef SIGN_ENABLED ... #endif
        ifdef_idx = text.index("#ifdef SIGN_ENABLED")
        signtool_idx = text.index("SignTool=mashup_signtool")
        signed_uninst_idx = text.index("SignedUninstaller=yes")
        endif_idx = text.index("#endif", ifdef_idx)
        assert ifdef_idx < signtool_idx < signed_uninst_idx < endif_idx

    def test_macos_sign_and_notarize_script_bash_syntax_and_dry_run(self, tmp_path: Path) -> None:
        assert SIGN_SCRIPT_PATH.is_file()
        syntax = subprocess.run(
            ["bash", "-n", str(SIGN_SCRIPT_PATH)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert syntax.returncode == 0, syntax.stderr

        # Build a realistic fake .app bundle containing .dylib, .so, .framework, & Mach-O exec
        fake_app = tmp_path / "Mashup Studio.app"
        fw_dir = fake_app / "Contents" / "Frameworks" / "QtCore.framework"
        macos_dir = fake_app / "Contents" / "MacOS"
        fw_dir.mkdir(parents=True)
        macos_dir.mkdir(parents=True)

        dylib_path = fake_app / "Contents" / "Frameworks" / "libwgpu_native.dylib"
        dylib_path.write_bytes(b"fake-dylib")
        so_path = fake_app / "Contents" / "MacOS" / "_dsp_stretch.so"
        so_path.write_bytes(b"fake-so")
        # 64-bit arm64 Mach-O executable header (MH_MAGIC_64, CPU_TYPE_ARM64, MH_EXECUTE)
        macho_exec = macos_dir / "mashup-studio"
        macho_exec.write_bytes(
            b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01\x00\x00\x00\x00\x02\x00\x00\x00" + b"\x00" * 16
        )
        macho_exec.chmod(0o755)
        # 64-bit arm64 Mach-O dylib inside framework (extensionless, 0644 perms, MH_DYLIB = 6)
        fw_ver_dir = fw_dir / "Versions" / "A"
        fw_ver_dir.mkdir(parents=True)
        fw_bin = fw_ver_dir / "QtCore"
        fw_bin.write_bytes(
            b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01\x00\x00\x00\x00\x06\x00\x00\x00" + b"\x00" * 16
        )
        fw_bin.chmod(0o644)

        fake_dmg = tmp_path / "MashupStudio-arm64.dmg"
        dry = subprocess.run(
            [
                "bash",
                str(SIGN_SCRIPT_PATH),
                "--dry-run",
                str(fake_app),
                str(fake_dmg),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry.returncode == 0, dry.stderr
        assert "codesign --force --options runtime --timestamp" in dry.stdout
        assert "hdiutil create" in dry.stdout
        assert "xcrun notarytool submit" in dry.stdout
        assert "--wait" in dry.stdout
        assert "xcrun stapler staple" in dry.stdout

        codesign_lines = [
            line
            for line in dry.stdout.splitlines()
            if line.startswith("[dry-run] codesign --force ")
        ]
        dylib_lines = [line for line in codesign_lines if "libwgpu_native.dylib" in line]
        so_lines = [line for line in codesign_lines if "_dsp_stretch.so" in line]
        fw_bin_lines = [line for line in codesign_lines if line.endswith("QtCore")]
        fw_dir_lines = [line for line in codesign_lines if line.endswith("QtCore.framework")]
        exec_lines = [line for line in codesign_lines if line.endswith("mashup-studio")]
        app_lines = [line for line in codesign_lines if line.endswith("Mashup\\ Studio.app")]

        assert len(dylib_lines) == 1
        assert len(so_lines) == 1
        assert len(fw_bin_lines) == 1
        assert len(fw_dir_lines) == 1
        assert len(exec_lines) == 1
        assert len(app_lines) == 1

        # Shared libraries and frameworks MUST NOT receive --entitlements
        assert "--entitlements" not in dylib_lines[0]
        assert "--entitlements" not in so_lines[0]
        assert "--entitlements" not in fw_bin_lines[0]
        assert "--entitlements" not in fw_dir_lines[0]

        # Mach-O executables and the top-level .app bundle MUST receive --entitlements
        assert "--entitlements" in exec_lines[0]
        assert "--entitlements" in app_lines[0]

    def test_packaging_readme_present_and_complete(self) -> None:
        assert PACKAGING_README_PATH.is_file()
        readme = PACKAGING_README_PATH.read_text(encoding="utf-8")
        assert "--standalone" in readme
        assert "--onedir" in readme
        assert "--onefile" in readme
        assert "/DSIGN_ENABLED" in readme
        assert "WIN_PD_OVERRIDE_LOCAL_APPDATA" in readme
        assert "WIN_PD_OVERRIDE_APPDATA" in readme
        assert "WIN_PD_OVERRIDE_DATA_DIR" not in readme
        assert "com.apple.security.device.audio-input" not in readme
        assert "notarytool" in readme
        assert "Track B" in readme


class TestGoal2SliceAPackagingHardening:
    @pytest.mark.parametrize(
        "bad_args",
        [
            ("--mode=onefile",),
            ("--mode=onefile_cached",),
            ("--mode", "onefile"),
        ],
    )
    def test_nuitka_mode_onefile_variants_are_hard_rejected(
        self,
        bad_args: tuple[str, ...],
        tmp_path: Path,
    ) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(BUILD_DIST_PATH),
                "--backend",
                "nuitka",
                "--dry-run",
                *bad_args,
                "--output-dir",
                str(tmp_path / "dist"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2
        assert "onefile" in proc.stderr.lower()

    def test_cased_pyqt_exclusions_ffmpeg_libs_and_gpl_license_audits(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mod = _load_build_dist_module()
        plan = mod.build_distribution_plan(
            backend=mod.PackagingBackend.NUITKA,
            target_platform=mod.TargetPlatform.LINUX,
            output_dir=tmp_path / "dist",
        )
        # Mixed-case PyQt5/PyQt6 exclusions are emitted for case-sensitive Linux imports
        for alias in ("PyQt", "PyQt5", "PyQt6"):
            assert f"--nofollow-import-to={alias}" in plan.command

        # Linux bundle carries FFmpeg shared libs, both libsndfile.so.1 & libsndfile.so, & portaudio
        names = {Path(p).name for p in plan.bundled_binaries}
        assert any(n.startswith("libavcodec.so") for n in names)
        assert "libsndfile.so.1" in names
        assert "libsndfile.so" in names
        assert "libportaudio.so" in names

        # Conda-meta license check catches GPL-only runtime package even with unknown name
        conda_meta = tmp_path / "conda-meta"
        conda_meta.mkdir()
        (conda_meta / "some-gpl-lib-1.0.json").write_text(
            json.dumps({"name": "some-gpl-lib", "build": "h0", "license": "GPL-3.0-only"}),
            encoding="utf-8",
        )
        with pytest.raises(mod.TrackBComplianceError, match="some-gpl-lib"):
            mod.audit_track_b_packages(["PySide6"], conda_meta_dir=conda_meta)

        # verify_ffmpeg_binary_lgpl rejects a GPL ffmpeg binary and accepts LGPL
        fake_gpl = tmp_path / "ffmpeg_gpl"
        fake_gpl.write_text("#!/bin/sh\necho 'configuration: --enable-gpl --enable-libx264'\n")
        fake_gpl.chmod(0o755)
        with pytest.raises(mod.TrackBComplianceError, match="--enable-gpl"):
            mod.verify_ffmpeg_binary_lgpl(fake_gpl)

        fake_lgpl = tmp_path / "ffmpeg_lgpl"
        fake_lgpl.write_text("#!/bin/sh\necho 'configuration: --disable-gpl --enable-version3'\n")
        fake_lgpl.chmod(0o755)
        mod.verify_ffmpeg_binary_lgpl(fake_lgpl)

        # main() catches post-build TrackBComplianceError from execute_build_plan and exits 3
        def _boom(_plan: object, *, dry_run: bool = False) -> int:
            raise mod.TrackBComplianceError("post-build violation")

        monkeypatch.setattr(mod, "execute_build_plan", _boom)
        rc = mod.main(
            [
                "--backend",
                "nuitka",
                "--dry-run",
                "--platform",
                "linux",
                "--output-dir",
                str(tmp_path / "dist"),
            ]
        )
        assert rc == 3

    def test_macos_sign_script_handles_trailing_slash_nested_bundles_and_ditto(
        self,
        tmp_path: Path,
    ) -> None:
        script_text = SIGN_SCRIPT_PATH.read_text(encoding="utf-8")
        assert 'ditto "$APP_BUNDLE"' in script_text

        fake_app = tmp_path / "Mashup Studio.app"
        helper_app = (
            fake_app
            / "Contents"
            / "Frameworks"
            / "QtWebEngineCore.framework"
            / "Helpers"
            / "QtWebEngineProcess.app"
        )
        plugin_bundle = fake_app / "Contents" / "PlugIns" / "audio.bundle"
        helper_app.mkdir(parents=True)
        plugin_bundle.mkdir(parents=True)

        fake_dmg = tmp_path / "MashupStudio-arm64.dmg"
        dry = subprocess.run(
            [
                "bash",
                str(SIGN_SCRIPT_PATH),
                "--dry-run",
                f"{fake_app}/",  # trailing slash!
                str(fake_dmg),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry.returncode == 0, dry.stderr
        assert "QtWebEngineProcess.app" in dry.stdout
        assert "audio.bundle" in dry.stdout
        # Nested helper .app must be signed BEFORE its enclosing .framework and outer .app
        idx_helper = dry.stdout.index("QtWebEngineProcess.app")
        idx_fw = dry.stdout.index("QtWebEngineCore.framework\n")
        assert idx_helper < idx_fw

    def test_pass2_spdx_boolean_license_parser_and_macos_otool_tracing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mod = _load_build_dist_module()

        # Pass-2 #1: GPLv2/GPLv3/AGPLv3 and compound AND/OR/exception precedence
        for bad_lic in (
            "GPLv3",
            "GPLv2",
            "GPLv2+",
            "AGPLv3",
            "GPL-3.0-only AND (MIT OR Apache-2.0)",
            "(MIT OR Apache-2.0) AND GPL-2.0-only",
            "GPL-3.0-only AND LGPL-2.0-or-later WITH exceptions",
        ):
            assert mod._is_copyleft_only_license(bad_lic) is True, bad_lic

        for ok_lic in (
            "MIT",
            "LGPL-3.0-only",
            "LGPLv2.1",
            "GPL-2.0-only OR FTL",
            "AFL-2.1 OR GPL-2.0-or-later",
            "BSD-2-Clause OR GPL-2.0-or-later",
            "GPL-3.0-only WITH GCC-exception-3.1",
            "(GPL-3.0-only AND MIT) OR Apache-2.0",
        ):
            assert mod._is_copyleft_only_license(ok_lic) is False, ok_lic

        # Active conda environment must still pass with strict SPDX evaluator
        mod.audit_track_b_packages()

        # Pass-2 #7: macOS otool tracing resolves @executable_path/ and rejects external banned libs
        env_prefix = tmp_path / "env"
        env_bin = env_prefix / "bin"
        env_lib = env_prefix / "lib"
        ext_lib = tmp_path / "homebrew" / "lib"
        env_bin.mkdir(parents=True)
        env_lib.mkdir(parents=True)
        ext_lib.mkdir(parents=True)

        fake_ffmpeg = env_bin / "ffmpeg"
        fake_ffmpeg.write_bytes(b"macho")
        avcodec = env_lib / "libavcodec.61.dylib"
        avcodec.write_bytes(b"dylib")
        banned_x264 = ext_lib / "libx264.164.dylib"
        banned_x264.write_bytes(b"gpl")

        monkeypatch.setattr(
            mod.shutil, "which", lambda name: "/usr/bin/otool" if name == "otool" else None
        )

        def _fake_otool_ok(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            target = Path(cmd[-1])
            if target == fake_ffmpeg:
                out = f"{target}:\n\t@executable_path/../lib/libavcodec.61.dylib (compat 1)\n"
            else:
                out = f"{target}:\n\t/usr/lib/libSystem.B.dylib (compat 1)\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        monkeypatch.setattr(mod.subprocess, "run", _fake_otool_ok)
        deps = mod._trace_unix_shared_deps(
            fake_ffmpeg, env_lib_dir=env_lib, target_platform=mod.TargetPlatform.MACOS
        )
        assert (avcodec, "lib") in deps

        def _fake_otool_banned(
            cmd: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            out = f"{cmd[-1]}:\n\t{banned_x264} (compat 1)\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        monkeypatch.setattr(mod.subprocess, "run", _fake_otool_banned)
        with pytest.raises(mod.TrackBComplianceError, match="libx264"):
            mod._trace_unix_shared_deps(
                fake_ffmpeg, env_lib_dir=env_lib, target_platform=mod.TargetPlatform.MACOS
            )

    def test_pass3_malformed_spdx_delimiters_soname_symlinks_unresolved_banned_and_macos_prune(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mod = _load_build_dist_module()

        # Pass-3 #1: Malformed SPDX expressions with GPL/AGPL fail CLOSED (True)
        for malformed_bad in (
            "GPL-3.0-only OR",
            "OR GPL-3.0-only",
            "GPL-3.0-only OR ()",
            "(GPL-3.0-only",
            "GPL-3.0-only OR )",
            "GPL-3.0-only OR MIT )",
            "GPL-3.0-only OR AND MIT",
            "(GPL-3.0-only AND )",
            "AGPL-3.0-only OR ()",
        ):
            assert mod._is_copyleft_only_license(malformed_bad) is True, malformed_bad

        for malformed_ok in (
            "MIT OR",
            "()",
            "(",
            "MIT OR )",
            "GPL-3.0-only WITH GCC-exception-3.1 OR",
        ):
            assert mod._is_copyleft_only_license(malformed_ok) is False, malformed_ok

        # Pass-3 #2: _GPL_LICENSE_RE matches GPL/AGPL tokens followed by ), ,, /, ;
        for delim_bad in (
            "GPL)",
            "GPL, MIT",
            "GPL/MIT",
            "GPL; MIT",
            "AGPL)",
            "AGPL, BSD-3-Clause",
            "AGPL/Apache-2.0",
            "AGPL; MIT",
            "(GPL)",
            "MIT/GPL",
        ):
            assert mod._is_copyleft_only_license(delim_bad) is True, delim_bad

        for delim_ok in (
            "LGPL)",
            "LGPL, MIT",
            "LGPL/MIT",
            "LGPL; MIT",
            "MIT/LGPL",
        ):
            assert mod._is_copyleft_only_license(delim_ok) is False, delim_ok

        # Pass-3 #3a: macOS otool @executable_path/ and @loader_path/ preserve SONAME symlinks
        env_prefix = tmp_path / "env_mac"
        env_bin = env_prefix / "bin"
        env_lib = env_prefix / "lib"
        env_bin.mkdir(parents=True)
        env_lib.mkdir(parents=True)

        fake_ffmpeg = env_bin / "ffmpeg"
        fake_ffmpeg.write_bytes(b"macho")
        avcodec_real = env_lib / "libavcodec.61.19.100.dylib"
        avcodec_real.write_bytes(b"dylib-avcodec")
        avcodec_soname = env_lib / "libavcodec.61.dylib"
        avcodec_soname.symlink_to(avcodec_real.name)
        avutil_real = env_lib / "libavutil.59.39.100.dylib"
        avutil_real.write_bytes(b"dylib-avutil")
        avutil_soname = env_lib / "libavutil.59.dylib"
        avutil_soname.symlink_to(avutil_real.name)

        monkeypatch.setattr(
            mod.shutil, "which", lambda name: "/usr/bin/otool" if name == "otool" else None
        )

        def _fake_otool_symlinks(
            cmd: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            target = Path(cmd[-1])
            if target == fake_ffmpeg:
                out = f"{target}:\n\t@executable_path/../lib/libavcodec.61.dylib (compat 1)\n"
            elif target.name.startswith("libavcodec"):
                out = f"{target}:\n\t@loader_path/libavutil.59.dylib (compat 1)\n"
            else:
                out = f"{target}:\n\t/usr/lib/libSystem.B.dylib (compat 1)\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        monkeypatch.setattr(mod.subprocess, "run", _fake_otool_symlinks)
        deps = mod._trace_unix_shared_deps(
            fake_ffmpeg, env_lib_dir=env_lib, target_platform=mod.TargetPlatform.MACOS
        )
        assert (avcodec_soname, "lib") in deps
        assert (avutil_soname, "lib") in deps
        dep_names = {p.name for p, _ in deps}
        assert "libavcodec.61.dylib" in dep_names
        assert "libavutil.59.dylib" in dep_names
        assert "libavcodec.61.19.100.dylib" not in dep_names
        assert "libavutil.59.39.100.dylib" not in dep_names

        # Pass-3 #3b: Unresolved/missing banned libs fail Track-B on macOS otool AND Linux ldd
        def _fake_otool_missing_banned(
            cmd: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            out = f"{cmd[-1]}:\n\t@rpath/libx264.164.dylib (compat 1)\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        monkeypatch.setattr(mod.subprocess, "run", _fake_otool_missing_banned)
        with pytest.raises(mod.TrackBComplianceError, match="libx264"):
            mod._trace_unix_shared_deps(
                fake_ffmpeg, env_lib_dir=env_lib, target_platform=mod.TargetPlatform.MACOS
            )

        monkeypatch.setattr(
            mod.shutil, "which", lambda name: "/usr/bin/ldd" if name == "ldd" else None
        )

        def _fake_ldd_not_found_banned(
            cmd: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            out = "\tlibx264.so.164 => not found\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        monkeypatch.setattr(mod.subprocess, "run", _fake_ldd_not_found_banned)
        with pytest.raises(mod.TrackBComplianceError, match="libx264"):
            mod._trace_unix_shared_deps(
                fake_ffmpeg, env_lib_dir=env_lib, target_platform=mod.TargetPlatform.LINUX
            )

        # Pass-3 #4: macOS prune_disallowed_bundle_files removes libreadline*.dylib + Nuitka plan
        dist_mac = tmp_path / "dist_macos"
        fw_dir = dist_mac / "Mashup Studio.app" / "Contents" / "Frameworks"
        fw_dir.mkdir(parents=True)
        rl_dylib = fw_dir / "libreadline.8.dylib"
        rl_dylib.write_bytes(b"gpl-readline")
        rl_link = fw_dir / "libreadline.dylib"
        rl_link.symlink_to(rl_dylib.name)
        ok_dylib = fw_dir / "libavcodec.61.dylib"
        ok_dylib.write_bytes(b"lgpl-avcodec")

        with pytest.raises(mod.TrackBComplianceError, match="libreadline"):
            mod.audit_track_b_packages(["PySide6"], dist_dir=dist_mac)

        pruned = mod.prune_disallowed_bundle_files(
            dist_mac, target_platform=mod.TargetPlatform.MACOS
        )
        assert rl_dylib in pruned
        assert rl_link in pruned
        assert not rl_dylib.exists()
        assert not rl_link.exists()
        assert ok_dylib.is_file()
        mod.audit_track_b_packages(["PySide6"], dist_dir=dist_mac)

        mac_plan = mod.build_distribution_plan(
            backend=mod.PackagingBackend.NUITKA,
            target_platform=mod.TargetPlatform.MACOS,
            output_dir=tmp_path / "dist_mac_plan",
        )
        assert "--noinclude-dlls=libreadline*.dylib" in mac_plan.command
        assert mac_plan.excluded_native_libs == ("libreadline*.dylib",)


def _build_synthetic_pe(
    imported_dlls: tuple[str, ...],
    *,
    pe32_plus: bool = True,
    delay_dlls: tuple[str, ...] = (),
) -> bytes:
    """Build a minimal valid PE32/PE32+ image with standard & optional delay import tables."""
    e_lfanew = 0x80
    opt_magic = 0x20B if pe32_plus else 0x10B
    dd_rel = 112 if pe32_plus else 96
    num_dirs = 16
    opt_size = dd_rel + num_dirs * 8
    sec_off = e_lfanew + 4 + 20 + opt_size
    rdata_raw_off = 0x200
    rdata_rva = 0x2000

    # Assemble .rdata payload: [import descriptors][delay descriptors][null-terminated DLL strings]
    imp_desc_size = (len(imported_dlls) + 1) * 20 if imported_dlls else 0
    delay_desc_size = (len(delay_dlls) + 1) * 32 if delay_dlls else 0
    strings_rel = imp_desc_size + delay_desc_size

    string_blob = bytearray()
    imp_name_rvas: list[int] = []
    for name in imported_dlls:
        imp_name_rvas.append(rdata_rva + strings_rel + len(string_blob))
        string_blob.extend(name.encode("ascii") + b"\x00")
    delay_name_rvas: list[int] = []
    for name in delay_dlls:
        delay_name_rvas.append(rdata_rva + strings_rel + len(string_blob))
        string_blob.extend(name.encode("ascii") + b"\x00")

    rdata = bytearray()
    if imported_dlls:
        for name_rva in imp_name_rvas:
            rdata.extend(struct.pack("<IIIII", 0, 0, 0, name_rva, 0))
        rdata.extend(b"\x00" * 20)
    if delay_dlls:
        for name_rva in delay_name_rvas:
            # grAttrs=1 (dlattrRva) -> name_rva is an RVA
            rdata.extend(struct.pack("<IIIIIIII", 1, name_rva, 0, 0, 0, 0, 0, 0))
        rdata.extend(b"\x00" * 32)
    rdata.extend(string_blob)

    image = bytearray(rdata_raw_off + len(rdata))
    # DOS header
    image[0:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, e_lfanew)
    # PE signature + COFF header
    image[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"
    machine = 0x8664 if pe32_plus else 0x014C
    struct.pack_into("<HHIIIHH", image, e_lfanew + 4, machine, 1, 0, 0, 0, opt_size, 0x0002)
    # Optional header magic + NumberOfRvaAndSizes + data directories
    opt_off = e_lfanew + 24
    struct.pack_into("<H", image, opt_off, opt_magic)
    struct.pack_into("<I", image, opt_off + dd_rel - 4, num_dirs)
    if imported_dlls:
        struct.pack_into("<II", image, opt_off + dd_rel + 1 * 8, rdata_rva, imp_desc_size)
    if delay_dlls:
        struct.pack_into(
            "<II", image, opt_off + dd_rel + 13 * 8, rdata_rva + imp_desc_size, delay_desc_size
        )
    # Single .rdata section header (40 bytes)
    struct.pack_into(
        "<8sIIII",
        image,
        sec_off,
        b".rdata\x00\x00",
        len(rdata),
        rdata_rva,
        len(rdata),
        rdata_raw_off,
    )
    image[rdata_raw_off : rdata_raw_off + len(rdata)] = rdata
    return bytes(image)


class TestGoal2RemediationSliceAPackaging:
    def test_wgpu_native_and_unix_shared_deps_bundled_on_linux(self, tmp_path: Path) -> None:
        mod = _load_build_dist_module()
        nuitka_plan = mod.build_distribution_plan(
            backend=mod.PackagingBackend.NUITKA,
            target_platform=mod.TargetPlatform.LINUX,
            output_dir=tmp_path / "dist_nuitka",
        )
        pyi_plan = mod.build_distribution_plan(
            backend=mod.PackagingBackend.PYINSTALLER_ONEDIR,
            target_platform=mod.TargetPlatform.LINUX,
            output_dir=tmp_path / "dist_pyi",
        )

        # Defect 1: libwgpu_native.so bundled into wgpu/resources for BOTH Nuitka & PyInstaller
        assert any(
            arg.startswith("--include-data-files=")
            and arg.endswith("=wgpu/resources/libwgpu_native.so")
            for arg in nuitka_plan.command
        )
        assert any(
            arg.startswith("--add-binary=")
            and "libwgpu_native.so" in arg
            and arg.endswith(":wgpu/resources")
            for arg in pyi_plan.command
        )

        # Defect 8: exact DT_NEEDED SONAMEs of libsndfile/libportaudio/libpulse-simple/wgpu bundled
        bundled_names = {Path(p).name for p in nuitka_plan.bundled_binaries}
        assert "libwgpu_native.so" in bundled_names
        assert "libasound.so.2" in bundled_names
        assert "libvorbis.so.0.4.9" in bundled_names
        assert "libvorbisenc.so.2.0.12" in bundled_names

        # macOS synthetic prefix bundles libwgpu_native.dylib into wgpu/resources
        mac_env = tmp_path / "mac_env"
        (mac_env / "lib").mkdir(parents=True)
        (mac_env / "lib" / "libwgpu_native.dylib").write_bytes(b"macho-wgpu")
        mac_nuitka = mod.build_distribution_plan(
            backend=mod.PackagingBackend.NUITKA,
            target_platform=mod.TargetPlatform.MACOS,
            output_dir=tmp_path / "dist_mac_nuitka",
            installed_packages=["PySide6"],
            env_prefix=mac_env,
        )
        mac_pyi = mod.build_distribution_plan(
            backend=mod.PackagingBackend.PYINSTALLER_ONEDIR,
            target_platform=mod.TargetPlatform.MACOS,
            output_dir=tmp_path / "dist_mac_pyi",
            installed_packages=["PySide6"],
            env_prefix=mac_env,
        )
        assert any(
            arg.endswith("=wgpu/resources/libwgpu_native.dylib") for arg in mac_nuitka.command
        )
        assert any(
            "libwgpu_native.dylib" in arg and arg.endswith(":wgpu/resources")
            for arg in mac_pyi.command
        )

    def test_windows_pe_parser_transitive_dll_tracer_sndfile_and_wgpu(self, tmp_path: Path) -> None:
        mod = _load_build_dist_module()

        # Direct unit tests for PE32+, PE32, delay imports, and invalid/truncated files
        pe64 = tmp_path / "sample64.exe"
        pe64.write_bytes(
            _build_synthetic_pe(
                ("KERNEL32.dll", "avcodec-61.dll", "zlib.dll"),
                pe32_plus=True,
                delay_dlls=("libwinpthread-1.dll",),
            )
        )
        assert mod._parse_pe_imported_dlls(pe64) == (
            "KERNEL32.dll",
            "avcodec-61.dll",
            "zlib.dll",
            "libwinpthread-1.dll",
        )

        pe32 = tmp_path / "sample32.dll"
        pe32.write_bytes(_build_synthetic_pe(("USER32.dll", "FLAC.dll"), pe32_plus=False))
        assert mod._parse_pe_imported_dlls(pe32) == ("USER32.dll", "FLAC.dll")

        bad_pe = tmp_path / "not_a_pe.bin"
        bad_pe.write_bytes(b"NOT-PE-DATA")
        assert mod._parse_pe_imported_dlls(bad_pe) == ()
        trunc_pe = tmp_path / "trunc.exe"
        trunc_pe.write_bytes(b"MZ" + b"\x00" * 10)
        assert mod._parse_pe_imported_dlls(trunc_pe) == ()

        # Build a realistic synthetic Windows conda-forge prefix with PE import graphs
        win_env = tmp_path / "win_env"
        win_bin = win_env / "Library" / "bin"
        win_bin.mkdir(parents=True)

        (win_bin / "ffmpeg.exe").write_bytes(
            _build_synthetic_pe(("KERNEL32.dll", "avcodec-61.dll"))
        )
        (win_bin / "avcodec-61.dll").write_bytes(
            _build_synthetic_pe(("KERNEL32.dll", "custom_codec_dep.dll"))
        )
        (win_bin / "custom_codec_dep.dll").write_bytes(
            _build_synthetic_pe(("KERNEL32.dll", "transitive_zlib.dll"))
        )
        (win_bin / "transitive_zlib.dll").write_bytes(_build_synthetic_pe(("KERNEL32.dll",)))
        (win_bin / "sndfile.dll").write_bytes(
            _build_synthetic_pe(("KERNEL32.dll", "custom_snd_dep.dll"))
        )
        (win_bin / "custom_snd_dep.dll").write_bytes(_build_synthetic_pe(("KERNEL32.dll",)))
        (win_bin / "portaudio_x64.dll").write_bytes(
            _build_synthetic_pe(("KERNEL32.dll", "custom_pa_dep.dll"))
        )
        (win_bin / "custom_pa_dep.dll").write_bytes(_build_synthetic_pe(("KERNEL32.dll",)))
        (win_bin / "wgpu_native.dll").write_bytes(
            _build_synthetic_pe(("d3d12.dll", "custom_wgpu_dep.dll"))
        )
        (win_bin / "custom_wgpu_dep.dll").write_bytes(_build_synthetic_pe(("KERNEL32.dll",)))

        win_nuitka = mod.build_distribution_plan(
            backend=mod.PackagingBackend.NUITKA,
            target_platform=mod.TargetPlatform.WINDOWS,
            output_dir=tmp_path / "dist_win_nuitka",
            installed_packages=["PySide6"],
            env_prefix=win_env,
        )
        win_pyi = mod.build_distribution_plan(
            backend=mod.PackagingBackend.PYINSTALLER_ONEDIR,
            target_platform=mod.TargetPlatform.WINDOWS,
            output_dir=tmp_path / "dist_win_pyi",
            installed_packages=["PySide6"],
            env_prefix=win_env,
        )

        # Transitive non-system conda-forge DLLs are bundled into bin/; system DLLs are excluded
        for expected_dep in (
            "custom_codec_dep.dll",
            "transitive_zlib.dll",
            "custom_snd_dep.dll",
            "custom_pa_dep.dll",
            "custom_wgpu_dep.dll",
        ):
            assert any(arg.endswith(f"=bin/{expected_dep}") for arg in win_nuitka.command), (
                f"Missing {expected_dep} in Nuitka Windows plan"
            )
            assert any(expected_dep in arg and arg.endswith(";bin") for arg in win_pyi.command), (
                f"Missing {expected_dep} in PyInstaller Windows plan"
            )
        assert not any("KERNEL32.dll" in arg for arg in win_nuitka.command)
        assert not any("d3d12.dll" in arg for arg in win_nuitka.command)

        # Defect 1 (Windows): wgpu_native.dll bundled into wgpu/resources
        assert any(arg.endswith("=wgpu/resources/wgpu_native.dll") for arg in win_nuitka.command)
        assert any(
            "wgpu_native.dll" in arg and arg.endswith(";wgpu/resources") for arg in win_pyi.command
        )

        # Defect 3 (Windows soundfile): sndfile.dll in root, bin/, libsndfile.dll, _soundfile_data
        assert any(arg.endswith("=sndfile.dll") for arg in win_nuitka.command)
        assert any(arg.endswith("=bin/sndfile.dll") for arg in win_nuitka.command)
        assert any(arg.endswith("=libsndfile.dll") for arg in win_nuitka.command)
        assert any(
            arg.endswith("=_soundfile_data/libsndfile_x64.dll") for arg in win_nuitka.command
        )
        assert any("sndfile.dll" in arg and arg.endswith(";.") for arg in win_pyi.command)
        assert any("sndfile.dll" in arg and arg.endswith(";bin") for arg in win_pyi.command)

        # Track-B enforcement: PE importing banned library (even if absent on disk) fails loudly
        banned_pe = win_bin / "bad_ffmpeg.exe"
        banned_pe.write_bytes(_build_synthetic_pe(("KERNEL32.dll", "libx264-164.dll")))
        with pytest.raises(mod.TrackBComplianceError, match="libx264"):
            mod._trace_windows_pe_deps(banned_pe, env_bin_dir=win_bin)

    def test_build_distribution_plan_audits_env_prefix_conda_meta(self, tmp_path: Path) -> None:
        """Defect 16: build_distribution_plan forwards env_prefix/conda-meta to Track-B audit."""
        mod = _load_build_dist_module()
        bad_env = tmp_path / "gpl_env"
        conda_meta = bad_env / "conda-meta"
        conda_meta.mkdir(parents=True)
        (conda_meta / "ffmpeg-7.0-gpl_0.json").write_text(
            json.dumps({"name": "ffmpeg", "build": "gpl_0", "license": "GPL-3.0-only"}),
            encoding="utf-8",
        )
        with pytest.raises(mod.TrackBComplianceError, match="ffmpeg"):
            mod.build_distribution_plan(
                backend=mod.PackagingBackend.NUITKA,
                target_platform=mod.TargetPlatform.LINUX,
                output_dir=tmp_path / "dist",
                installed_packages=["PySide6"],
                env_prefix=bad_env,
            )

    def test_macos_sign_script_single_depth_pass_signs_framework_inside_plugin_and_helper_first(
        self, tmp_path: Path
    ) -> None:
        """Defect 17: merged -depth loop signs nested .framework inside .plugin/.app bottom-up."""
        fake_app = tmp_path / "Mashup Studio.app"
        # Case A: helper .app inside .framework
        helper_in_fw = (
            fake_app / "Contents" / "Frameworks" / "Outer.framework" / "Helpers" / "InnerHelper.app"
        )
        # Case B: .framework inside .plugin AND .framework inside nested .app
        fw_in_plugin = (
            fake_app
            / "Contents"
            / "PlugIns"
            / "AudioHost.plugin"
            / "Contents"
            / "Frameworks"
            / "InnerLib.framework"
        )
        fw_in_helper = (
            fake_app
            / "Contents"
            / "PlugIns"
            / "SubHelper.app"
            / "Contents"
            / "Frameworks"
            / "SubLib.framework"
        )
        xpc_bundle = fake_app / "Contents" / "XPCServices" / "Worker.xpc"
        for d in (helper_in_fw, fw_in_plugin, fw_in_helper, xpc_bundle):
            d.mkdir(parents=True)

        dry = subprocess.run(
            [
                "bash",
                str(SIGN_SCRIPT_PATH),
                "--dry-run",
                str(fake_app),
                str(tmp_path / "out.dmg"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry.returncode == 0, dry.stderr
        lines = [
            line
            for line in dry.stdout.splitlines()
            if line.startswith("[dry-run] codesign --force ")
        ]

        def _find_line(suffix: str) -> tuple[int, str]:
            matches = [(i, ln) for i, ln in enumerate(lines) if ln.endswith(suffix)]
            assert len(matches) == 1, f"Expected 1 codesign line ending with {suffix!r}: {matches}"
            return matches[0]

        idx_helper_in_fw, ln_helper_in_fw = _find_line("InnerHelper.app")
        idx_outer_fw, ln_outer_fw = _find_line("Outer.framework")
        idx_fw_in_plugin, ln_fw_in_plugin = _find_line("InnerLib.framework")
        idx_plugin, ln_plugin = _find_line("AudioHost.plugin")
        idx_fw_in_helper, ln_fw_in_helper = _find_line("SubLib.framework")
        idx_sub_helper, ln_sub_helper = _find_line("SubHelper.app")
        _idx_xpc, ln_xpc = _find_line("Worker.xpc")

        # Strict bottom-up order for BOTH nesting directions
        assert idx_helper_in_fw < idx_outer_fw
        assert idx_fw_in_plugin < idx_plugin
        assert idx_fw_in_helper < idx_sub_helper

        # Entitlements ONLY on .app and .xpc; NEVER on .framework or .plugin
        assert "--entitlements" in ln_helper_in_fw
        assert "--entitlements" in ln_sub_helper
        assert "--entitlements" in ln_xpc
        assert "--entitlements" not in ln_outer_fw
        assert "--entitlements" not in ln_fw_in_plugin
        assert "--entitlements" not in ln_plugin
        assert "--entitlements" not in ln_fw_in_helper

    def test_pass2_slice_a_frozen_startup_order_before_freeze_support(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pass-2 Slice A #2: stdio & DLL search paths initialize BEFORE freeze_support()."""
        import multiprocessing
        import runpy

        import mashup_studio.app as app_mod

        # 1. Verify mashup_studio.app.main() initializes stdio + DLL paths before freeze_support()
        app_order: list[str] = []

        def _app_stdio() -> None:
            app_order.append("ensure_stdio_streams")

        def _app_dlls() -> tuple[Path, ...]:
            app_order.append("configure_frozen_dll_search_paths")
            return ()

        def _app_freeze_exit() -> None:
            app_order.append("freeze_support")
            raise SystemExit(0)

        monkeypatch.setattr(app_mod, "ensure_stdio_streams", _app_stdio)
        monkeypatch.setattr(app_mod, "configure_frozen_dll_search_paths", _app_dlls)
        monkeypatch.setattr(multiprocessing, "freeze_support", _app_freeze_exit)

        with pytest.raises(SystemExit) as exc_info:
            app_mod.main([])
        assert exc_info.value.code == 0
        assert app_order == [
            "ensure_stdio_streams",
            "configure_frozen_dll_search_paths",
            "freeze_support",
        ]

        # 2. Verify __main__.py initializes stdio + DLL paths before freeze_support()
        main_order: list[str] = []

        def _main_stdio() -> None:
            main_order.append("ensure_stdio_streams")

        def _main_dlls() -> tuple[Path, ...]:
            main_order.append("configure_frozen_dll_search_paths")
            return ()

        def _main_freeze_exit() -> None:
            main_order.append("freeze_support")
            raise SystemExit(0)

        def _unexpected_main(_argv: object = None) -> int:
            main_order.append("main")
            return 0

        monkeypatch.setattr(app_mod, "ensure_stdio_streams", _main_stdio)
        monkeypatch.setattr(app_mod, "configure_frozen_dll_search_paths", _main_dlls)
        monkeypatch.setattr(app_mod, "main", _unexpected_main)
        monkeypatch.setattr(multiprocessing, "freeze_support", _main_freeze_exit)

        main_py = REPO_ROOT / "src" / "mashup_studio" / "__main__.py"
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_path(str(main_py), run_name="__main__")
        assert exc_info.value.code == 0
        assert main_order == [
            "ensure_stdio_streams",
            "configure_frozen_dll_search_paths",
            "freeze_support",
        ]

    @pytest.mark.parametrize(
        "banned_dll",
        [
            "x264.dll",
            "X264-164.DLL",
            "x265.dll",
            "rubberband.dll",
            "essentia.dll",
            "readline.dll",
            "libx264-164.dll",
        ],
    )
    def test_pass2_slice_a_audit_dist_catches_unprefixed_windows_copyleft_dlls(
        self,
        banned_dll: str,
        tmp_path: Path,
    ) -> None:
        """Pass-2 Slice A #3: _audit_dist_native_libs catches unprefixed copyleft Windows DLLs."""
        mod = _load_build_dist_module()
        dist_dir = tmp_path / "dist_win"
        bin_dir = dist_dir / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / banned_dll).write_bytes(b"MZ-fake-dll")

        with pytest.raises(mod.TrackBComplianceError, match=banned_dll):
            mod.audit_track_b_packages(["PySide6"], dist_dir=dist_dir)

    def test_pass2_slice_a_audit_dist_allows_cpython_readline_so_on_unix(
        self,
        tmp_path: Path,
    ) -> None:
        """Non-DLL Unix files keep BANNED_NATIVE_LIB_PREFIXES so CPython readline*.so passes."""
        mod = _load_build_dist_module()
        dist_dir = tmp_path / "dist_linux"
        dist_dir.mkdir()
        (dist_dir / "readline.cpython-313-x86_64-linux-gnu.so").write_bytes(b"fake-elf")

        mod.audit_track_b_packages(["PySide6"], dist_dir=dist_dir)
