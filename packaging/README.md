# Mashup Studio Desktop Packaging & Signing Guide (Licensing Track B)

Mashup Studio distributes **multi-file directory builds only** (`nuitka --standalone` or `pyinstaller --onedir`). Single-file `--onefile` packaging is strictly forbidden because unpacking PySide6, ONNX Runtime, and `wgpu-native` into a temporary directory on every launch severely degrades startup latency and triggers frequent Microsoft Defender false positives against stock PyInstaller bootloaders.

## 1. Licensing Track B Compliance Rules

Before building any release artifact, `packaging/build_dist.py` automatically audits the environment and source tree to enforce Licensing Track B (Permissive / LGPLv3):

- **Excluded copyleft / non-commercial packages** (never imported or bundled): `librubberband`, `rubberband`, `pyrubberband`, `pedalboard`, `mutagen`, `aalink`, `essentia`, `madmom`, `htdemucs`, `demucs`.
- **No bundled AI model weights**: `.onnx`, `.ckpt`, `.pth`, `.pt`, and `.safetensors` checkpoints are never packaged inside desktop installers. End users fetch SHA-256 verified weights into `platformdirs` `user_data_dir` via the in-app Model Manager (displaying mandatory attribution for `UVR (Anjok07 & aufr33)`).
- **LGPL FFmpeg & PySide6**: Ship dynamically linked PySide6 (LGPLv3) and conda-forge `lgpl_*` FFmpeg builds so LGPL relinking obligations remain satisfied.

## 2. Multi-File Build Commands (`packaging/build_dist.py`)

Prefix all Python invocations with `pixi run` on Linux (`linux-64`) and Windows (`win-64`). Note that `pixi.toml` locks `platforms = ["linux-64", "win-64"]` by default per `docs/SPEC.md`; to run native macOS Apple Silicon (`osx-arm64`) packaging builds on a Mac host, either add `osx-arm64` to a local Pixi environment or run `packaging/build_dist.py` inside a Python 3.13 conda-forge environment with the same Track-B dependencies installed.

### Nuitka `--standalone` (Recommended for release CI)

Translates Python modules to C linked against `libpython`, avoiding PyInstaller bootloader false positives:

```bash
# Dry-run plan verification (Linux / Windows / macOS)
pixi run python packaging/build_dist.py --backend nuitka --dry-run --platform linux --output-dir dist
pixi run python packaging/build_dist.py --backend nuitka --dry-run --platform windows --output-dir dist
pixi run python packaging/build_dist.py --backend nuitka --dry-run --platform macos --output-dir dist

# Real standalone build
pixi run python packaging/build_dist.py --backend nuitka --output-dir dist
```

### PyInstaller `--onedir` (Fast iteration / `wgpu-native` built-in hook)

Keeps `wgpu` installed cleanly in site-packages so its built-in `wgpu-native` PyInstaller hook collects native WebGPU libraries automatically:

```bash
pixi run python packaging/build_dist.py --backend pyinstaller-onedir --dry-run --platform windows --output-dir dist
pixi run python packaging/build_dist.py --backend pyinstaller-onedir --output-dir dist
```

Passing `--onefile` or `-F` is hard-rejected with exit code `2`.

## 3. Windows Signed Installer (`packaging/windows/mashup_studio.iss`)

Wrap the multi-file `--onedir` or `--standalone` output directory with InnoSetup 6+:

```powershell
iscc ^
  "/DSIGN_ENABLED" ^
  "/DSourceDistDir=..\..\dist\mashup-studio" ^
  "/Smashup_signtool=signtool.exe sign /fd sha256 /tr http://timestamp.digicert.com /td sha256 /a $f" ^
  packaging\windows\mashup_studio.iss
```

- Registers `.mashup` non-destructive project manifests to launch `mashup-studio.exe --project "%1"`.
- **Secondary Drive Cache Relocation (`WIN_PD_OVERRIDE_*`)**: Mashup Studio resolves data, cache, and config paths through `platformdirs` (`>= 4.16`), automatically honoring `platformdirs`'s Windows directory override environment variables (`WIN_PD_OVERRIDE_LOCAL_APPDATA` and `WIN_PD_OVERRIDE_APPDATA`) when Windows DJs move multi-gigabyte model checkpoints and separated stem caches onto secondary drives.

## 4. macOS Apple Silicon (arm64) Code Signing & Notarization

Apple Gatekeeper requires Developer ID code signing with `--options runtime` (Hardened Runtime) and `--timestamp` on every nested `.dylib`, `.so`, `.framework`, and Mach-O executable before signing the outer `Mashup Studio.app` bundle (emitted at `dist/Mashup Studio.app` by both Nuitka and PyInstaller `--onedir`) and `.dmg`:

- Entitlements: `packaging/macos/entitlements.plist` grants:
  - `com.apple.security.cs.allow-unsigned-executable-memory`
  - `com.apple.security.cs.allow-jit`
  - `com.apple.security.cs.disable-library-validation`
- Signing, DMG creation, `notarytool`, and `stapler` script:

```bash
# Store Apple notarization credentials once in macOS Keychain:
xcrun notarytool store-credentials "mashup-notary-profile" \
  --apple-id "dev@example.com" --team-id "TEAMID1234" --password "<app-specific-password>"

# Sign nested binaries + .app, build & sign .dmg, notarize (--wait), and staple:
export DEVELOPER_ID_APP="Developer ID Application: Example Audio Inc. (TEAMID1234)"
export NOTARY_KEYCHAIN_PROFILE="mashup-notary-profile"
./packaging/macos/sign_and_notarize.sh "dist/Mashup Studio.app" "dist/MashupStudio-0.1.0-arm64.dmg"
```
