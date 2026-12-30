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
