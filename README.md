# Mashup Studio

Non-destructive, phrase-aligned Python + C++17 desktop DJ mashup studio built under **Licensing Track B** (permissive MIT / BSD-3 / Apache-2.0 / LGPLv3 stack).

Combines sample-exact Signalsmith Stretch time/pitch DSP, a lock-free PortAudio C++ real-time mixer, ONNX Runtime stem separation, musical intelligence (beatgrid, downbeats, HPCP key & A440 micro-tuning, Camelot transposition solver, phrase alignment), GPU-accelerated WebGPU (`wgpu-py`) RGB waveforms in PySide6, BS.1770-4 two-pass mastering, and DJ ecosystem exports (WAV/FLAC/MP3 tags, Native Instruments 5-track `.stem.mp4`/`.stem.m4a`, and Rekordbox XML).

---

## Platform Setup & Installation

Mashup Studio uses [Pixi](https://pixi.sh/) to manage Python 3.13, native audio/video libraries (`portaudio`, `libsndfile`, LGPL `ffmpeg`), compilers, and editable C++17 `nanobind` extensions (`_dsp_stretch`, `_rt_audio`). Always prefix Python, build, lint, typecheck, and test commands with `pixi run`.

> **Hardware baseline:** 64-bit CPU, Vulkan / DirectX 12 / Metal-capable GPU (or software fallback for headless CI), and at least **8 GB RAM** (16 GB recommended if running the 953 MB `Kim Mel-Band RoFormer` vocal separator on CPU).

### Windows 10 / 11 (`win-64`)

1. **Install prerequisites:**
   - **Git for Windows** (`winget install Git.Git`).
   - **Visual Studio 2022 Build Tools** with the **"Desktop development with C++"** workload (MSVC v143 toolset + Windows 10/11 SDK) so CMake/Ninja can compile `_dsp_stretch` and `_rt_audio`:
     ```powershell
     winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
     ```
   - **Pixi** (open a new PowerShell window after installation so `pixi` is on `PATH`):
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"
     ```
   - Ensure your GPU drivers (DirectX 12 / Vulkan) are up to date for `wgpu-py` hardware-accelerated waveform rendering.
2. **Clone, install dependencies, and compile native C++17 extensions:**
   ```powershell
   git clone https://github.com/m-a-x/mashup_studio.git
   cd mashup_studio
   pixi install
   ```
   `pixi install` resolves the locked `win-64` Track-B environment (Python 3.13, `cmake`, `ninja`, `nanobind`, `portaudio`, `libsndfile`, LGPL `ffmpeg`, `pyside6`, `wgpu-py`, `onnxruntime`, `pyloudnorm`, `pyrekordbox`) and automatically builds `_dsp_stretch` and `_rt_audio` with `/O2` optimization.
3. **Launch Mashup Studio:**
   ```powershell
   pixi run app            # Empty studio workspace
   pixi run app --demo     # Interactive 4-stem mashup showcase
   ```
4. **Windows-specific tips:**
   - **Audio Output:** Uses Windows **WASAPI** automatically for low-latency playback (falling back to DirectSound/MME if needed). Switch output devices anytime from the bottom Transport dock.
   - **Data & Cache Paths:** Stored under `%LOCALAPPDATA%\mashup-studio` (models, SQLite analysis DB, stem & mipmap caches). To move multi-gigabyte models/caches onto a secondary drive (e.g. `D:\`), set `WIN_PD_OVERRIDE_LOCAL_APPDATA` (and optionally `WIN_PD_OVERRIDE_APPDATA`) before launching:
     ```powershell
     $env:WIN_PD_OVERRIDE_LOCAL_APPDATA = "D:\MashupStudioData"
     pixi run app
     ```
   - **Rebuilding C++ after edits:** Run `pixi run build-ext` from a standard PowerShell prompt (Pixi activates the MSVC toolchain automatically).

### macOS (`osx-arm64` Apple Silicon & `osx-64` Intel)

1. **Install prerequisites:**
   - **Xcode Command Line Tools** (provides Apple Clang, CoreAudio headers, and Metal SDK):
     ```bash
     xcode-select --install
     ```
   - **Pixi** (restart your shell or run `source ~/.zshrc` afterward):
     ```bash
     curl -fsSL https://pixi.sh/install.sh | bash
     ```
2. **Clone and enable macOS platform support:**
   > The repository's committed `pixi.toml` locks `platforms = ["linux-64", "win-64"]` by default per `docs/SPEC.md`. On macOS, add your Mac architecture once locally before installing (use `osx-arm64` on Apple Silicon M1–M4, or `osx-64` on Intel Macs):
   ```bash
   git clone https://github.com/m-a-x/mashup_studio.git
   cd mashup_studio

   # Apple Silicon (M1/M2/M3/M4):
   pixi workspace platform add osx-arm64
   # (Intel Mac users: run `pixi workspace platform add osx-64` instead)

   pixi install
   ```
   *(If a pinned build string in `pixi.toml` is specific to Linux/Windows on your macOS version, check `pixi.toml` for the `ffmpeg` / `onnxruntime` build selectors after adding `osx-arm64`.)*
3. **Launch Mashup Studio:**
   ```bash
   pixi run app            # Empty studio workspace
   pixi run app --demo     # Interactive 4-stem mashup showcase
   ```
4. **macOS-specific tips:**
   - **Audio & Graphics:** Uses native **CoreAudio** (via PortAudio) for low-latency audio output and **Metal** (via `wgpu-py`) for 60 fps WebGPU RGB waveform rendering.
   - **Data & Cache Paths:** Stored under `~/Library/Application Support/mashup-studio` (models & SQLite DB) and `~/Library/Caches/mashup-studio` (stems & mipmap pyramids).
   - **Gatekeeper & Release Signing:** For distributing signed `.app`/`.dmg` bundles on Apple Silicon, see [`packaging/README.md`](packaging/README.md) and `packaging/macos/sign_and_notarize.sh`.

### Linux (`linux-64`, including WSL2 / WSLg)

1. **Install Pixi** (`curl -fsSL https://pixi.sh/install.sh | bash`) and clone the repository.
2. **Install and launch:**
   ```bash
   git clone https://github.com/m-a-x/mashup_studio.git
   cd mashup_studio
   pixi install
   pixi run app            # Or `pixi run app --demo`
   ```
   - **Audio Output:** Automatically prefers **PulseAudio / PipeWire** on Linux (including WSLg) with seamless ALSA fallback.
   - **Headless Servers / CI:** Prefix GUI checks with `QT_QPA_PLATFORM=offscreen`.

### CLI Options

```bash
pixi run app --project path/to/set.mashup   # Open a non-destructive .mashup project
pixi run app --paths                        # Print OS-native data/cache/config paths
pixi run app --no-audio                     # Launch without PortAudio hardware probing
pixi run app --headless-check               # Verify PySide6 + WebGPU offscreen render (CI)
pixi run app --demo --screenshot out.png    # Render UI + WebGPU timeline to PNG
```

---

## Studio Workflow & Shortcuts

1. **Import & Analyze (`Ctrl+I`)** — Decodes audio (44.1/48 kHz), estimates BPM/downbeats (`beat_this` ONNX or DSP fallback), concert pitch (A440 cent detuning), Camelot key, and loudness (-16 LUFS reference), persisted in SQLite (`track_analysis.sqlite3`).
2. **Separate Stems (`Ctrl+Shift+T` or toolbar `Stems`)** — Runs cancellable subprocess ONNX separation (using CPU `onnxruntime` by default per `pixi.toml`, with automatic DirectML/CoreML/CUDA provider priority whenever a GPU-enabled `onnxruntime` build is present) with phase-exact instrumental subtraction, two-stage dry lead vocals, live color-coded output stem previews, bleed gating, and stem-fed phrase alignment.
   - Use one-click **Download Recommended Pack** in **Tools → Model Manager** (or directly inside **Separate Stems**) to install the 5-model Track-B starter pack (~250 MB: `SCNet 4-Stem`, `Kim Vocal 2`, `UVR Inst HQ 3`, `UVR Karaoke 2`, `CPJKU/beat_this small0`) with persistent SHA-256 verification receipts (no weights are bundled in the repo).
   - **Large SOTA Models (e.g. `Kim Mel-Band RoFormer`, 953 MB):** Automatically engage low-memory CPU session options (`enable_cpu_mem_arena=False`, `enable_mem_pattern=False`, `ORT_DISABLE_ALL`, prepacking disabled) so CPU-only systems stay around ~4.0 GB peak RAM instead of hitting OS OOM kills (`SIGKILL` / exit code `-9`). For rapid CPU turnaround on 8 GB machines, prefer `Kim Vocal 2` or `SCNet 4-Stem`.
3. **Align, Warp & Mix** — Arrange stems with collapsible 4-stem/overlay lane modes, direct-manipulation `[M]`/`[S]` lane header controls, translucent Clip HUD telemetry pills, live Active Phrase status pill, magnetic 4/8/16-bar phrase snapping, non-destructive edge trimming, beatgrid slipping, elastic warp anchors, interactive 24-key Camelot Wheel & Split-Transposition (with A440 micro-tuning indicator), 100 Hz vocal HPF, interactive FabFilter-style 3-band full-kill LR4 EQ curve (246 Hz / 2.5 kHz) with 1-click DJ EQ preset chips (`Bass Swap`, `Vocal Clean`, `Pocket -4`, `Air +3`), dynamic Vocal Pocket Carve EQ, Stereo peak dBFS metering, and Mono Club Check.
4. **Master & Export (`Ctrl+E`)** — Applies two-pass ITU-R BS.1770-4 normalization (`-14` / `-11` / `-9` LUFS presets) with a `-1.0 dBTP` true-peak lookahead limiter and a live Export Summary bar; exports 24-bit WAV/FLAC, 320 kbps CBR MP3 (ID3v2.3/v2.4), 5-track `.stem.mp4`/`.stem.m4a` (Mixxx 2.6 / Traktor), and Rekordbox XML beatgrid + hot-cue sidecars (with interactive Cue Jump-to-Playhead management).

| Category | Shortcut / Gesture | Action |
|---|---|---|
| **Transport** | `Space` / `L` / `C` | Play/Pause · Toggle Loop Brace · Drop Hot Cue |
| **Navigation** | `F` / `Tab` / `Wheel` | Zoom to Fit · Timeline Focus Mode · Cursor Zoom |
| **Timeline** | `Drag` / `Alt+Drag` / `Space+Drag` | Magnetic Phrase Snap · Fine Nudge · Pan |
| **Clip & Warp** | `Drag Edge` / `Shift+Drag Lane` | Non-Destructive Trim · Slip Track Beatgrid |
| **Warp Pins** | `Ctrl+Click` or `Dbl-Click` / `Right-Click` | Pin Elastic WarpAnchor · Remove WarpAnchor |
| **Phrases** | `Shift+Click` / `Dbl-Click Phrase` | Jump to Phrase · Jump & Loop Phrase |
| **Harmony** | `Click Wheel` / `Shift+Click Wheel` | Transpose Selected Clip · Set Master Key |
| **Mixer & EQ** | `M` / `S` / `Drag EQ` / `Right-Click EQ` / `Dbl-Click` | Mute · Solo · Sculpt Band (`Shift` = Fine) · Toggle Full-Kill · Reset 0.0 dB |
| **Studio** | `Ctrl+K` (`Tab`/`Shift+Tab`) / `Ctrl+Z` / `Ctrl+Y` / `Esc` | Command Palette (Category Filter) · Undo · Redo · Cancel Drag |

---

## Development, Testing & Verification

Manage dependencies strictly via `pixi add` (conda-forge) or `pixi add --pypi` (never `pip install` or `uv add`).

```bash
pixi run build-ext         # Rebuild C++17 extensions (_dsp_stretch, _rt_audio) after C++ edits
pixi run lint              # ruff check .
pixi run format-check      # ruff format --check .
pixi run typecheck         # ty check && mypy src tests
QT_QPA_PLATFORM=offscreen pixi run test   # Full pytest suite (run sequentially for RT tests)
```

---

## Codebase Map

| Module(s) | Responsibility |
|---|---|
| `src/mashup_studio/contracts.py` | Frozen immutable dataclasses, Protocols, `.mashup` JSON manifest schema, Camelot math |
| `src/mashup_studio/_dsp_stretch.cpp`, `stretch.py` | C++17 nanobind + vendored MIT Signalsmith Stretch (constant-pitch warp, micro-tuning, formants) |
| `src/mashup_studio/_rt_audio.cpp`, `mixer.py` | Lock-free C++ PortAudio & Linux PulseAudio/PipeWire mixer (FTZ/DAZ, 64B SPSC rings, atomic swaps, HPF/LR4/Pocket Carve) + `memmap` feeder |
| `src/mashup_studio/mir_rhythm.py`, `mir_harmony.py`, `storage.py` | Beat/downbeat tracking, A440 detuning, 36-bin HPCP key detection, Camelot solver, SQLite WAL store |
| `src/mashup_studio/model_manager.py`, `sep_worker.py`, `stem_post.py`, `phrase_align.py` | Track-B SHA-256 Model Manager, subprocess ONNX separation pool (adaptive low-RAM CPU mode for large checkpoints), post-processing, phrase snapping |
| `src/mashup_studio/mipmap.py`, `timeline_state.py`, `timeline_wgpu.py` | 10-level Bessel 3-band RGB `memmap` mipmaps, timeline state/undo engine, WGSL WebGPU renderer |
| `src/mashup_studio/gui_models.py`, `gui_widgets.py`, `gui_main.py`, `app.py` | Virtualized Qt models, bespoke studio widgets (`StudioComboBox`, interactive EQ, Camelot wheel), main window/dialogs, CLI entrypoint |
| `src/mashup_studio/mastering.py`, `stem_mux.py`, `exporters.py` | BS.1770-4 two-pass loudness mastering, `.stem.mp4`/`.stem.m4a` muxer, WAV/FLAC/MP3 tags & Rekordbox XML |
| `packaging/build_dist.py`, `packaging/README.md` | Multi-file `--standalone` (Nuitka) / `--onedir` (PyInstaller) Track-B bundler & OS signing scripts |

---

## Packaging & Licensing (Track B)

Desktop releases use **multi-file directory builds only** (`--onefile` / `-F` / `--mode=onefile` are hard-rejected). See [`packaging/README.md`](packaging/README.md) for Windows InnoSetup signing and macOS notarization details.

```bash
pixi run python packaging/build_dist.py --backend nuitka --dry-run --output-dir dist
pixi run python packaging/build_dist.py --backend pyinstaller-onedir --dry-run --output-dir dist
```

- **Portable OS Directories**: Data, models, SQLite DB, and caches resolve via `platformdirs` (honoring `WIN_PD_OVERRIDE_LOCAL_APPDATA` / `WIN_PD_OVERRIDE_APPDATA` on Windows).
- **Licensing Track B**: Uses permissive/LGPL dependencies only (`PySide6`, `lgpl_*` FFmpeg, Signalsmith Stretch, PortAudio, `libsndfile`, `onnxruntime`, `wgpu`, `pyloudnorm`, `pyrekordbox`). Excludes GPL/AGPL packages (`librubberband`, `pedalboard`, `mutagen`, `aalink`, `Essentia`, `PyQt*`, `libx264`/`libx265`) and non-commercial model weights (`HTDemucs`, `madmom`). Full architecture details live in [`docs/SPEC.md`](docs/SPEC.md).
