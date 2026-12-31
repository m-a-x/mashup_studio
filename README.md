# Mashup Studio

Non-destructive, phrase-aligned Python + C++17 desktop DJ mashup studio built under **Licensing Track B** (permissive MIT / BSD-3 / Apache-2.0 / LGPLv3 stack).

Combines sample-exact Signalsmith Stretch time/pitch DSP, a lock-free PortAudio C++ real-time mixer, ONNX Runtime stem separation, musical intelligence (beatgrid, downbeats, HPCP key & A440 micro-tuning, Camelot transposition solver, phrase alignment), GPU-accelerated WebGPU (`wgpu-py`) RGB waveforms in PySide6, BS.1770-4 two-pass mastering, and DJ ecosystem exports (WAV/FLAC/MP3 tags, Native Instruments 5-track `.stem.mp4`/`.stem.m4a`, and Rekordbox XML).

---

## Quick Start

Requires [Pixi](https://pixi.sh/) (targets Python 3.13 on `linux-64` and `win-64`). Always prefix Python, build, lint, typecheck, and test commands with `pixi run`.

```bash
# 1. Install environment and compile C++17 nanobind extensions (_dsp_stretch, _rt_audio)
pixi install

# 2. Launch the desktop app (or pass --demo for a 4-stem mashup showcase)
pixi run app
pixi run app --demo
```

### CLI Options

```bash
pixi run app --project path/to/set.mashup   # Open a non-destructive .mashup project
pixi run app --paths                        # Print OS-native data/cache/config paths
pixi run app --no-audio                     # Launch without PortAudio hardware probing
pixi run app --headless-check               # Verify PySide6 + WebGPU offscreen render (CI)
pixi run app --demo --screenshot out.png    # Render UI + WebGPU timeline to PNG
```

On headless servers without a display, prefix GUI checks with `QT_QPA_PLATFORM=offscreen`.

---

## Studio Workflow & Shortcuts

1. **Import & Analyze (`Ctrl+I`)** — Decodes audio (44.1/48 kHz), estimates BPM/downbeats (`beat_this` ONNX or DSP fallback), concert pitch (A440 cent detuning), Camelot key, and loudness (-16 LUFS reference), persisted in SQLite (`track_analysis.sqlite3`).
2. **Separate Stems (`Ctrl+Shift+T` or toolbar `Stems`)** — Runs cancellable subprocess ONNX separation (DirectML/CUDA/CPU) with phase-exact instrumental subtraction, two-stage dry lead vocals, live color-coded output stem previews, bleed gating, and stem-fed phrase alignment. Use one-click **Download Recommended Pack** in **Tools → Model Manager** (or directly inside **Separate Stems**) to install the 5-model Track-B starter pack (`SCNet 4-Stem`, `Kim Vocal 2`, `UVR Inst HQ 3`, `UVR Karaoke 2`, `CPJKU/beat_this small0`) with persistent SHA-256 verification receipts, or download flagship checkpoints such as `Kim Mel-Band RoFormer` individually (no weights are bundled in the repo).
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
| `src/mashup_studio/model_manager.py`, `sep_worker.py`, `stem_post.py`, `phrase_align.py` | Track-B SHA-256 Model Manager, subprocess ONNX separation pool, post-processing, phrase snapping |
| `src/mashup_studio/mipmap.py`, `timeline_state.py`, `timeline_wgpu.py` | 10-level Bessel 3-band RGB `memmap` mipmaps, timeline state/undo engine, WGSL WebGPU renderer |
| `src/mashup_studio/gui_models.py`, `gui_widgets.py`, `gui_main.py`, `app.py` | Virtualized Qt models, bespoke studio widgets, main window/dialogs, CLI entrypoint |
| `src/mashup_studio/mastering.py`, `stem_mux.py`, `exporters.py` | BS.1770-4 two-pass loudness mastering, `.stem.mp4`/`.m4a` muxer, WAV/FLAC/MP3 tags & Rekordbox XML |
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
