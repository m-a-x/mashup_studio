"""PySide6 dockable Mashup Studio main window, panels, dialogs, and lifecycle manager.

Implements Phase 5 Step 3 under Licensing Track B (``PySide6`` LGPLv3, ``wgpu`` /
``rendercanvas`` BSD-2-Clause, stdlib, and internal ``mashup_studio`` modules only):

- :class:`AtomicProjectManifestStore`: atomic temp-file ``.mashup`` JSON persistence.
- :class:`TrackLibraryDock`: virtualized ``QTableView`` library browser over 5,000+
  tracks with instant text, BPM (including 0.5x/2x), and Camelot filtering + DnD.
- :class:`HarmonicMatchBadgeWidget` & :class:`HarmonicMatchDock`: color-coded 3-tier
  vocal transposition safety badge, A440 cent-detuning readout, mandatory formant lock
  at ``>= 3 st``, and one-click Compatible / Exact / atomic Split-Transposition actions.
- :class:`TransportIsolatorDock`: master transport (RTZ, Play/Pause, Stop, BPM, Key,
  Mono Club Check, safe PortAudio device picker) and selected-clip 3-band full-kill DJ
  isolator (``Low <246 Hz``, ``Mid``, ``High >2.5 kHz``), 100 Hz vocal HPF, vocal pocket
  carve EQ, Gain, Mute, and Solo with drag-coalesced undo transactions.
- :class:`ModelManagerDialog`: Track-B SHA-256 checkpoint manager with prominent
  mandatory ``"UVR (Anjok07 & aufr33)"`` credit banner, opt-in tier toggles, local-file
  install/verify, and read-only Excluded Non-Commercial Audit view.
- :class:`MashupMainWindow`: cohesive dark DJ studio shell embedding
  :class:`mashup_studio.timeline_wgpu.WaveformTimelineWidget` inside a ``QSplitter``
  with bullet-proof teardown ordering in :meth:`MashupMainWindow.dispose`.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.contracts import (
    DEFAULT_CONCERT_PITCH_HZ,
    DEFAULT_EXPORT_TARGET_LUFS,
    DEFAULT_SAMPLE_RATE_HZ,
    DEFAULT_TRUE_PEAK_CEILING_DBTP,
    DEFAULT_VOCAL_HPF_HZ,
    MAX_BPM,
    MAX_GAIN_DB,
    MIN_BPM,
    MIN_GAIN_DB,
    AudioProcessingError,
    BeatGrid,
    BeatMarker,
    BpmRangePreset,
    CacheIntegrityError,
    CamelotKey,
    CamelotRing,
    ContractValidationError,
    ExportAudioFormat,
    ExportMetadata,
    ExportRequest,
    Id3Version,
    IsolatorSettings,
    KeyAnalysis,
    KeyCandidate,
    KeyProfile,
    KeyTagNotation,
    LicenseComplianceError,
    LoudnessMasterer,
    ManifestSerializationError,
    MashupProjectManifest,
    MashupStudioError,
    MasteringConfig,
    MasteringPreset,
    MipmapDType,
    MusicalMode,
    PhraseLabel,
    PhraseSegment,
    PitchShiftSpec,
    SourceTrackRef,
    StemClip,
    StemContainerMuxer,
    StemKind,
    StemMuxCodec,
    WarpAnchor,
    tuning_offset_cents,
)
from mashup_studio.exporters import ExportResult, export_mashup
from mashup_studio.gui_models import (
    TRACK_MIME_TYPE,
    VOCAL_STEM_KINDS,
    ExcludedModelsTableModel,
    HarmonicMatchBadgeState,
    HarmonicMatchViewModel,
    ModelCatalogTableModel,
    ModelStatusKind,
    TrackLibraryColumn,
    TrackLibraryFilterProxyModel,
    TrackLibraryTableModel,
    decode_track_mime_payload,
)
from mashup_studio.mipmap import (
    BackgroundMipmapWorker,
    BesselRgbMipmapBuilder,
    MemoryMappedMipmap,
)
from mashup_studio.mir_rhythm import (
    GridMultiplier,
    apply_grid_multiplier,
    decode_audio_file,
    fold_beat_grid_to_preset,
)
from mashup_studio.mixer import AudioDeviceInfo, MashupMixer, list_audio_devices
from mashup_studio.model_manager import (
    BEAT_THIS_TRAINING_DATA_NOTE,
    BUILTIN_MODEL_CATALOG,
    GPL_EXTERNAL_DATA_NOTICE,
    UNSTATED_COMMERCIAL_VERIFY_NOTICE,
    UVR_MANDATORY_CREDIT,
    ModelCatalogEntry,
    ModelDownloader,
    ModelManager,
)
from mashup_studio.storage import TrackAnalysisRecord, TrackAnalysisStore
from mashup_studio.timeline_state import (
    LaneDisplayMode,
    TimelineInteractionMode,
    TimelineState,
    TimelineViewport,
    snap_timeline_frame,
)
from mashup_studio.timeline_wgpu import WaveformTimelineWidget

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    import wgpu
    from numpy.typing import NDArray

    from mashup_studio.contracts import DirectoryProvider


# ---------------------------------------------------------------------------
# Constants, Supported Extensions, & High-Contrast Dark DJ Studio QSS
# ---------------------------------------------------------------------------

SUPPORTED_AUDIO_DROP_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3"}
)
PROJECT_FILE_EXTENSION: Final[str] = ".mashup"
PLAYHEAD_TIMER_INTERVAL_MS: Final[int] = 16  # ~60 Hz non-blocking playhead sync

ALL_CAMELOT_KEYS: Final[tuple[CamelotKey, ...]] = tuple(
    [CamelotKey(n, CamelotRing.A) for n in range(1, 13)]
    + [CamelotKey(n, CamelotRing.B) for n in range(1, 13)]
)
_DEFAULT_MASTER_KEY: Final[CamelotKey] = CamelotKey(8, CamelotRing.A)

STUDIO_DARK_QSS: Final[str] = """
QMainWindow, QDialog {
    background-color: #101115;
    color: #E8ECF4;
    font-family: "Inter", "Segoe UI", "DejaVu Sans", sans-serif;
    font-size: 12px;
}
QMenuBar {
    background-color: #14161D;
    color: #E8ECF4;
    border-bottom: 1px solid #262B38;
    padding: 2px 6px;
}
QMenuBar::item {
    padding: 4px 10px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: #252B3B;
}
QMenu {
    background-color: #181B24;
    color: #E8ECF4;
    border: 1px solid #2D3446;
}
QMenu::item:selected {
    background-color: #293247;
}
QToolBar {
    background-color: #151820;
    border-bottom: 1px solid #262B38;
    spacing: 6px;
    padding: 4px 8px;
}
QToolButton {
    background-color: #1E2433;
    color: #E8ECF4;
    border: 1px solid #30394E;
    border-radius: 4px;
    padding: 4px 10px;
    font-weight: 600;
}
QToolButton:hover {
    background-color: #2A3246;
    border-color: #475577;
    color: #FFFFFF;
}
QToolButton:pressed {
    background-color: #161A25;
}
QCheckBox {
    color: #E2E8F0;
    spacing: 6px;
}
QCheckBox:disabled {
    color: #94A3B8;
}
QDockWidget {
    color: #E8ECF4;
    font-weight: 600;
    titlebar-close-icon: none;
}
QDockWidget::title {
    background-color: #171A23;
    border-bottom: 1px solid #262B38;
    padding: 6px 10px;
    text-align: left;
    color: #CBD5E1;
}
QWidget#DockContent, QFrame#PanelCard {
    background-color: #14171F;
}
QFrame#SectionCard {
    background-color: #191D28;
    border: 1px solid #282E3E;
    border-radius: 6px;
}
QFrame#TimelineToolbar {
    background-color: #161922;
    border-bottom: 1px solid #272D3D;
}
QLabel {
    color: #E2E8F0;
}
QLabel#MutedLabel {
    color: #94A3B8;
    font-size: 11px;
}
QLabel#SectionTitle {
    color: #93C5FD;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.6px;
}
QLabel#PlayheadLcd {
    background-color: #0B0D12;
    color: #38BDF8;
    border: 1px solid #293448;
    border-radius: 4px;
    padding: 3px 10px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 13px;
    font-weight: 700;
}
QLabel#DbReadout {
    color: #CBD5E1;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
}
QFrame#HarmonicBadgeBanner[tier="optimal"] {
    background-color: #0F2E22;
    border: 1px solid #22C55E;
    border-radius: 6px;
}
QFrame#HarmonicBadgeBanner[tier="caution"] {
    background-color: #35240B;
    border: 1px solid #F59E0B;
    border-radius: 6px;
}
QFrame#HarmonicBadgeBanner[tier="split"] {
    background-color: #3B1219;
    border: 1px solid #EF4444;
    border-radius: 6px;
}
QFrame#HarmonicBadgeBanner[tier="unassigned"] {
    background-color: #1B202C;
    border: 1px solid #3A4357;
    border-radius: 6px;
}
QLabel#HarmonicBadgeTitle {
    font-size: 12px;
    font-weight: 700;
    color: #F8FAFC;
}
QLabel#HarmonicBadgeSummary {
    font-size: 11px;
    color: #E2E8F0;
}
QLabel#FormantLockBadge {
    background-color: #78350F;
    color: #FEF3C7;
    border: 1px solid #F59E0B;
    border-radius: 4px;
    padding: 2px 6px;
    font-size: 10px;
    font-weight: 700;
}
QFrame#UvrCreditBanner {
    background-color: #132A3E;
    border: 1px solid #38BDF8;
    border-radius: 6px;
}
QFrame#ModelStatusBanner[severity="info"], QFrame#ExportStatusBanner[severity="info"] {
    background-color: #162332;
    border: 1px solid #38BDF8;
    border-radius: 5px;
}
QFrame#ModelStatusBanner[severity="ok"], QFrame#ExportStatusBanner[severity="ok"] {
    background-color: #0F2E22;
    border: 1px solid #22C55E;
    border-radius: 5px;
}
QFrame#ModelStatusBanner[severity="error"], QFrame#ExportStatusBanner[severity="error"] {
    background-color: #3B1219;
    border: 1px solid #EF4444;
    border-radius: 5px;
}
QPushButton {
    background-color: #202635;
    color: #E8ECF4;
    border: 1px solid #323B52;
    border-radius: 4px;
    padding: 4px 10px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #2A3246;
    border-color: #475577;
}
QPushButton:pressed {
    background-color: #181D29;
}
QPushButton:disabled {
    background-color: #171A23;
    color: #64748B;
    border-color: #232837;
}
QPushButton#PrimaryButton {
    background-color: #1D4ED8;
    border-color: #3B82F6;
    color: #FFFFFF;
}
QPushButton#PrimaryButton:hover {
    background-color: #2563EB;
}
QPushButton#PlayButton:checked {
    background-color: #15803D;
    border-color: #22C55E;
    color: #FFFFFF;
}
QPushButton#KillButton {
    background-color: #261C22;
    border-color: #5C2B34;
    color: #FCA5A5;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 700;
}
QPushButton#KillButton:checked {
    background-color: #DC2626;
    border-color: #F87171;
    color: #FFFFFF;
}
QPushButton#MuteButton:checked {
    background-color: #B45309;
    border-color: #F59E0B;
    color: #FFFFFF;
}
QPushButton#SoloButton:checked {
    background-color: #0284C7;
    border-color: #38BDF8;
    color: #FFFFFF;
}
QPushButton#MonoCheckButton:checked {
    background-color: #7C3AED;
    border-color: #A78BFA;
    color: #FFFFFF;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {
    background-color: #0E1016;
    color: #F1F5F9;
    border: 1px solid #2D3446;
    border-radius: 4px;
    padding: 3px 6px;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #38BDF8;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    background-color: #13161E;
    color: #64748B;
    border-color: #232837;
}
QTableView {
    background-color: #0E1016;
    alternate-background-color: #131620;
    color: #E2E8F0;
    gridline-color: #1E2330;
    border: 1px solid #272D3D;
    selection-background-color: #1E3A5F;
    selection-color: #FFFFFF;
}
QHeaderView::section {
    background-color: #181C26;
    color: #94A3B8;
    border: none;
    border-right: 1px solid #262C3B;
    border-bottom: 1px solid #262C3B;
    padding: 4px 6px;
    font-weight: 600;
    font-size: 11px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #232837;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
    background: #38BDF8;
    border: 1px solid #E0F2FE;
}
QSlider::sub-page:horizontal {
    background: #2563EB;
    border-radius: 3px;
}
QTabWidget::pane {
    border: 1px solid #272D3D;
    background-color: #14171F;
}
QTabBar::tab {
    background-color: #191D28;
    color: #94A3B8;
    border: 1px solid #272D3D;
    padding: 6px 14px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #232A3B;
    color: #F8FAFC;
    border-bottom-color: #38BDF8;
}
QStatusBar {
    background-color: #13161E;
    color: #94A3B8;
    border-top: 1px solid #252B3A;
}
QSplitter::handle {
    background-color: #242A38;
}
"""


# ---------------------------------------------------------------------------
# Atomic .mashup Project Manifest Store & Pure Domain Helpers
# ---------------------------------------------------------------------------


class AtomicProjectManifestStore:
    """Non-destructive ``.mashup`` manifest store using atomic temp-file replacement.

    Conforms to :class:`mashup_studio.contracts.ProjectManifestStore`.
    """

    def load(self, path: Path) -> MashupProjectManifest:
        """Load and validate a ``.mashup`` JSON manifest from disk."""
        try:
            payload = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as err:
            raise ManifestSerializationError(
                f"Failed to read project manifest {path}: {err}"
            ) from err
        return MashupProjectManifest.from_json(payload)

    def save(self, manifest: MashupProjectManifest, path: Path) -> None:
        """Atomically serialize and write a ``.mashup`` JSON manifest to disk."""
        payload = manifest.to_json(indent=2)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            raise ManifestSerializationError(
                f"Failed to prepare directory for {path}: {err}"
            ) from err
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)
        except OSError as err:
            tmp_path.unlink(missing_ok=True)
            raise ManifestSerializationError(
                f"Failed to write project manifest {path}: {err}"
            ) from err


def format_playhead_readout(
    frame: int,
    *,
    sample_rate_hz: int,
    master_bpm: float,
    beat_grid: BeatGrid | None = None,
) -> str:
    """Format a timeline sample frame as ``Bar BBB:B | MM:SS.mmm``."""
    safe_frame = max(0, int(frame))
    seconds = float(safe_frame) / float(sample_rate_hz)
    total_ms = round(seconds * 1000.0)
    mins, rem_ms = divmod(total_ms, 60_000)
    secs, millis = divmod(rem_ms, 1000)

    bar_num = 1
    beat_num = 1
    if beat_grid is not None and beat_grid.beats:
        slip = beat_grid.slip_offset_frames
        local = safe_frame - slip
        beats = beat_grid.beats
        if local < beats[0].sample_frame:
            bar_num = 1
            beat_num = 1
        elif local >= beats[-1].sample_frame:
            last = beats[-1]
            frames_per_beat = max(1.0, (60.0 / beat_grid.nominal_bpm) * float(sample_rate_hz))
            extra_beats = int((local - last.sample_frame) / frames_per_beat)
            total_b = (
                (last.bar_index * beat_grid.beats_per_bar) + (last.beat_in_bar - 1) + extra_beats
            )
            bar_num = (total_b // beat_grid.beats_per_bar) + 1
            beat_num = (total_b % beat_grid.beats_per_bar) + 1
        else:
            lo = 0
            hi = len(beats) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if beats[mid].sample_frame <= local:
                    lo = mid
                else:
                    hi = mid - 1
            bm = beats[lo]
            bar_num = bm.bar_index + 1
            beat_num = bm.beat_in_bar
    else:
        beats_per_bar = 4
        frames_per_beat = max(1.0, (60.0 / master_bpm) * float(sample_rate_hz))
        total_beats = int(safe_frame / frames_per_beat)
        bar_num = (total_beats // beats_per_bar) + 1
        beat_num = (total_beats % beats_per_bar) + 1

    return f"Bar {bar_num:03d}:{beat_num} | {mins:02d}:{secs:02d}.{millis:03d}"


def create_clip_for_track(
    track: SourceTrackRef,
    *,
    stem_kind: StemKind = StemKind.FULL_MIX,
    timeline_offset_frames: int = 0,
    existing_clip_ids: Collection[str] = frozenset(),
    clip_id: str | None = None,
    isolator: IsolatorSettings | None = None,
) -> StemClip:
    """Create a validated :class:`StemClip` with automatic 100 Hz HPF on vocal stems."""
    if clip_id is None:
        base = f"clip-{track.track_id}-{stem_kind.value}"
        candidate = base
        counter = 2
        while candidate in existing_clip_ids:
            candidate = f"{base}-{counter}"
            counter += 1
        resolved_clip_id = candidate
    else:
        resolved_clip_id = clip_id

    if isolator is None:
        if stem_kind in VOCAL_STEM_KINDS:
            resolved_iso = IsolatorSettings(
                high_pass_enabled=True,
                high_pass_hz=DEFAULT_VOCAL_HPF_HZ,
            )
        else:
            resolved_iso = IsolatorSettings()
    else:
        resolved_iso = isolator

    return StemClip(
        clip_id=resolved_clip_id,
        track_id=track.track_id,
        stem_kind=stem_kind,
        source_in_frame=0,
        source_out_frame=track.duration_frames,
        timeline_offset_frames=max(0, int(timeline_offset_frames)),
        isolator=resolved_iso,
    )


def create_default_project_manifest(
    *,
    title: str = "Untitled Mashup",
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    master_bpm: float = 128.0,
    master_key: CamelotKey | None = _DEFAULT_MASTER_KEY,
) -> MashupProjectManifest:
    """Create a clean empty Track-B project manifest."""
    return MashupProjectManifest(
        project_id=f"proj-{uuid.uuid4().hex[:8]}",
        title=title,
        sample_rate_hz=sample_rate_hz,
        master_bpm=master_bpm,
        master_key=master_key,
    )


def _safe_list_audio_devices(*, no_audio: bool = False) -> tuple[AudioDeviceInfo, ...]:
    """Enumerate PortAudio devices safely, returning empty tuple under headless/no-audio."""
    if no_audio:
        return ()
    try:
        return tuple(d for d in list_audio_devices() if d.max_output_channels > 0)
    except Exception:
        return ()


def apply_studio_dark_palette(app: QtWidgets.QApplication) -> None:
    """Apply Fusion style + high-contrast dark QPalette for crisp native arrows & checkmarks."""
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#101115"))
    pal.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor("#E8ECF4"))
    pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor("#0E1016"))
    pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor("#131620"))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor("#1B202C"))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor("#F8FAFC"))
    pal.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor("#F1F5F9"))
    pal.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor("#202635"))
    pal.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor("#E8ECF4"))
    pal.setColor(QtGui.QPalette.ColorRole.BrightText, QtGui.QColor("#FFFFFF"))
    pal.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor("#2563EB"))
    pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor("#FFFFFF"))
    pal.setColor(QtGui.QPalette.ColorRole.PlaceholderText, QtGui.QColor("#64748B"))
    pal.setColor(QtGui.QPalette.ColorRole.Mid, QtGui.QColor("#334155"))
    pal.setColor(QtGui.QPalette.ColorRole.Light, QtGui.QColor("#475569"))
    pal.setColor(
        QtGui.QPalette.ColorGroup.Disabled,
        QtGui.QPalette.ColorRole.Text,
        QtGui.QColor("#64748B"),
    )
    pal.setColor(
        QtGui.QPalette.ColorGroup.Disabled,
        QtGui.QPalette.ColorRole.ButtonText,
        QtGui.QColor("#64748B"),
    )
    app.setPalette(pal)


def _no_focus(button: QtWidgets.QAbstractButton) -> None:
    button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)


def _is_text_or_value_input(widget: QtWidgets.QWidget | None) -> bool:
    return isinstance(
        widget,
        (
            QtWidgets.QLineEdit,
            QtWidgets.QTextEdit,
            QtWidgets.QPlainTextEdit,
            QtWidgets.QAbstractSpinBox,
            QtWidgets.QComboBox,
        ),
    )


# ---------------------------------------------------------------------------
# Demo Showcase Builder (Used by `--demo` & `--screenshot` Headless Renders)
# ---------------------------------------------------------------------------


def _make_demo_beat_grid(
    total_frames: int,
    *,
    bpm: float,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
) -> BeatGrid:
    beat_frames = (60.0 / bpm) * float(sample_rate_hz)
    beats: list[BeatMarker] = []
    idx = 0
    while True:
        frame = round(idx * beat_frames)
        if frame >= total_frames:
            break
        beat_in_bar = (idx % 4) + 1
        beats.append(
            BeatMarker(
                time_seconds=frame / float(sample_rate_hz),
                sample_frame=frame,
                beat_in_bar=beat_in_bar,
                bar_index=idx // 4,
                is_downbeat=(beat_in_bar == 1),
                confidence=0.96,
            )
        )
        idx += 1
    return BeatGrid(
        sample_rate_hz=sample_rate_hz,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=tuple(beats),
        beats_per_bar=4,
        first_downbeat_frame=0,
        range_preset=BpmRangePreset.BPM_70_140,
    )


def _synth_demo_stem_audio(
    frames: int,
    sample_rate_hz: int,
    *,
    stem_kind: StemKind,
    bpm: float,
) -> NDArray[np.float32]:
    t = np.arange(frames, dtype=np.float64) / float(sample_rate_hz)
    beat_hz = bpm / 60.0
    beat_phase = (t * beat_hz) % 1.0

    if stem_kind is StemKind.DRUMS:
        # Punchy sub-kick + crisp hi-hat transients
        kick = np.exp(-beat_phase * 22.0) * np.sin(2.0 * math.pi * 65.0 * t)
        hat_phase = (t * beat_hz * 4.0) % 1.0
        hat = 0.45 * np.exp(-hat_phase * 45.0) * np.sin(2.0 * math.pi * 6_800.0 * t)
        sig = 0.72 * kick + hat
    elif stem_kind is StemKind.BASS:
        env = 0.55 + 0.45 * np.sin(2.0 * math.pi * (beat_hz * 0.25) * t)
        sig = 0.78 * env * np.sin(2.0 * math.pi * 110.0 * t)
    elif stem_kind is StemKind.OTHER:
        chord = (
            np.sin(2.0 * math.pi * 440.0 * t)
            + 0.7 * np.sin(2.0 * math.pi * 659.25 * t)
            + 0.5 * np.sin(2.0 * math.pi * 1_318.5 * t)
        )
        env = 0.35 + 0.45 * np.maximum(0.0, np.sin(2.0 * math.pi * (beat_hz * 0.125) * t))
        sig = 0.38 * env * chord
    else:
        # Expressive mid/upper vocal melody contour with phrase pauses
        phrase_env = np.where(((t * beat_hz) % 16.0) < 12.0, 1.0, 0.12)
        vibrato = 880.0 + 14.0 * np.sin(2.0 * math.pi * 5.2 * t)
        sig = (
            0.55
            * phrase_env
            * (
                np.sin(2.0 * math.pi * vibrato * t)
                + 0.4 * np.sin(2.0 * math.pi * 2_200.0 * t)
                + 0.25 * np.sin(2.0 * math.pi * 5_200.0 * t)
            )
        )
    mono = np.clip(sig, -0.96, 0.96).astype(np.float32)
    stereo = np.stack([mono, mono], axis=1)
    return np.ascontiguousarray(stereo, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class DemoShowcaseWorkspace:
    """Assembled demo showcase with manifest, library records, mipmaps, and stem audio."""

    manifest: MashupProjectManifest
    records: tuple[TrackAnalysisRecord, ...]
    mipmaps: dict[tuple[str, StemKind], MemoryMappedMipmap]
    audio_buffers: dict[tuple[str, StemKind], NDArray[np.float32]]


def build_demo_showcase_workspace(cache_dir: Path) -> DemoShowcaseWorkspace:
    """Build a realistic Track-B DJ mashup showcase with real mipmaps and stem audio."""
    sr = DEFAULT_SAMPLE_RATE_HZ
    # 32 seconds (~16 bars at 128 BPM) for vivid full-resolution waveforms & phrases
    inst_frames = sr * 32
    vox_frames = sr * 24

    inst_sha = hashlib.sha256(b"demo-midnight-club-inst-128bpm").hexdigest()
    vox_sha = hashlib.sha256(b"demo-neon-skyline-acapella-124bpm").hexdigest()

    inst_grid = _make_demo_beat_grid(inst_frames, bpm=128.0, sample_rate_hz=sr)
    vox_grid = _make_demo_beat_grid(vox_frames, bpm=124.0, sample_rate_hz=sr)

    downbeats = {db.bar_index: db for db in inst_grid.downbeats}

    def _bar_frame(bar_idx: int) -> int:
        if bar_idx in downbeats:
            return downbeats[bar_idx].sample_frame
        return inst_frames

    inst_phrases = (
        PhraseSegment(
            label=PhraseLabel.INTRO,
            start_seconds=0.0,
            end_seconds=_bar_frame(4) / float(sr),
            start_frame=0,
            end_frame=_bar_frame(4),
            start_bar=0,
            end_bar=4,
            confidence=0.96,
        ),
        PhraseSegment(
            label=PhraseLabel.VERSE,
            start_seconds=_bar_frame(4) / float(sr),
            end_seconds=_bar_frame(8) / float(sr),
            start_frame=_bar_frame(4),
            end_frame=_bar_frame(8),
            start_bar=4,
            end_bar=8,
            confidence=0.93,
        ),
        PhraseSegment(
            label=PhraseLabel.CHORUS,
            start_seconds=_bar_frame(8) / float(sr),
            end_seconds=_bar_frame(12) / float(sr),
            start_frame=_bar_frame(8),
            end_frame=_bar_frame(12),
            start_bar=8,
            end_bar=12,
            confidence=0.97,
        ),
        PhraseSegment(
            label=PhraseLabel.DROP,
            start_seconds=_bar_frame(12) / float(sr),
            end_seconds=inst_frames / float(sr),
            start_frame=_bar_frame(12),
            end_frame=inst_frames,
            start_bar=12,
            end_bar=16,
            confidence=0.98,
        ),
    )

    inst_key = KeyAnalysis(
        primary=KeyCandidate("A", MusicalMode.MINOR, CamelotKey(8, CamelotRing.A), 0.94),
        tuning_frequency_hz=440.0,
        detuning_cents=0.0,
        confidence=0.94,
        first_to_second_relative_strength=0.42,
        profile=KeyProfile.EDMA,
    )
    vox_key = KeyAnalysis(
        primary=KeyCandidate("Eb", MusicalMode.MINOR, CamelotKey(2, CamelotRing.A), 0.91),
        tuning_frequency_hz=432.0,
        detuning_cents=tuning_offset_cents(432.0, 440.0),
        confidence=0.91,
        first_to_second_relative_strength=0.39,
        profile=KeyProfile.BGATE,
    )

    track_inst = SourceTrackRef(
        track_id="track-inst",
        audio_sha256=inst_sha,
        original_filename="Midnight_Club_Instrumental_128bpm.flac",
        duration_frames=inst_frames,
        sample_rate_hz=sr,
        channels=2,
        integrated_lufs=-14.1,
        loudness_range_lu=4.8,
        beat_grid=inst_grid,
        phrases=inst_phrases,
        key_analysis=inst_key,
    )
    track_vox = SourceTrackRef(
        track_id="track-vox",
        audio_sha256=vox_sha,
        original_filename="Neon_Skyline_Acapella_124bpm_432Hz.wav",
        duration_frames=vox_frames,
        sample_rate_hz=sr,
        channels=2,
        integrated_lufs=-15.8,
        loudness_range_lu=6.4,
        beat_grid=vox_grid,
        phrases=(
            PhraseSegment(
                label=PhraseLabel.CHORUS,
                start_seconds=0.0,
                end_seconds=vox_frames / float(sr),
                start_frame=0,
                end_frame=vox_frames,
                start_bar=0,
                end_bar=12,
                confidence=0.94,
            ),
        ),
        key_analysis=vox_key,
    )

    clips = (
        StemClip(
            clip_id="clip-inst-drums",
            track_id="track-inst",
            stem_kind=StemKind.DRUMS,
            source_out_frame=inst_frames,
            timeline_offset_frames=0,
        ),
        StemClip(
            clip_id="clip-inst-bass",
            track_id="track-inst",
            stem_kind=StemKind.BASS,
            source_out_frame=inst_frames,
            timeline_offset_frames=0,
        ),
        StemClip(
            clip_id="clip-inst-other",
            track_id="track-inst",
            stem_kind=StemKind.OTHER,
            source_out_frame=inst_frames,
            timeline_offset_frames=0,
            isolator=IsolatorSettings(vocal_pocket_carve_db=-3.5),
        ),
        StemClip(
            clip_id="clip-vox-lead",
            track_id="track-vox",
            stem_kind=StemKind.LEAD_VOCALS,
            source_out_frame=vox_frames,
            timeline_offset_frames=_bar_frame(4),
            time_map=(
                WarpAnchor(source_frame=0, target_frame=0, pinned=True),
                WarpAnchor(
                    source_frame=vox_frames // 2,
                    target_frame=round(vox_frames * 0.484),
                    pinned=True,
                ),
                WarpAnchor(
                    source_frame=vox_frames,
                    target_frame=round(vox_frames * (124.0 / 128.0)),
                    pinned=True,
                ),
            ),
            pitch_shift=PitchShiftSpec(
                semitone_interval=0,
                micro_tuning_cents=31.77,
                formant_preserve=True,
                formant_base_hz=400.0,
            ),
            isolator=IsolatorSettings(
                high_pass_enabled=True,
                high_pass_hz=DEFAULT_VOCAL_HPF_HZ,
            ),
        ),
    )

    manifest = MashupProjectManifest(
        project_id="proj-demo-showcase",
        title="Midnight Neon Club Mashup",
        sample_rate_hz=sr,
        master_bpm=128.0,
        master_key=CamelotKey(8, CamelotRing.A),
        concert_pitch_hz=DEFAULT_CONCERT_PITCH_HZ,
        tracks=(track_inst, track_vox),
        clips=clips,
    )

    # Build real Bessel RGB mipmap pyramids and retain exact stereo audio buffers
    builder = BesselRgbMipmapBuilder()
    cache_dir.mkdir(parents=True, exist_ok=True)
    mipmaps: dict[tuple[str, StemKind], MemoryMappedMipmap] = {}
    audio_buffers: dict[tuple[str, StemKind], NDArray[np.float32]] = {}
    for track, stem_kind, bpm in (
        (track_inst, StemKind.DRUMS, 128.0),
        (track_inst, StemKind.BASS, 128.0),
        (track_inst, StemKind.OTHER, 128.0),
        (track_vox, StemKind.LEAD_VOCALS, 124.0),
    ):
        audio = _synth_demo_stem_audio(track.duration_frames, sr, stem_kind=stem_kind, bpm=bpm)
        audio_buffers[(track.track_id, stem_kind)] = audio
        msmp_path = cache_dir / f"demo_{track.track_id}_{stem_kind.value}.msmp"
        builder.build_to_file(
            audio,
            msmp_path,
            source_digest=track.audio_sha256,
            stem_kind=stem_kind,
            sample_rate_hz=sr,
            dtype=MipmapDType.FLOAT32,
        )
        mipmaps[(track.track_id, stem_kind)] = MemoryMappedMipmap.open(msmp_path)

    # Extra DJ library rows for a rich, realistic virtualized browser preview
    extra_specs: tuple[tuple[str, float, str, MusicalMode, float, float], ...] = (
        ("Pulse_Horizon_Dub_128bpm.flac", 128.0, "A", MusicalMode.MINOR, 440.0, -13.8),
        ("Velvet_Bassline_126bpm.wav", 126.0, "E", MusicalMode.MINOR, 440.0, -14.5),
        ("Solar_Flare_Vox_128bpm.flac", 128.0, "D", MusicalMode.MINOR, 440.0, -15.2),
        ("Hyperdrive_DnB_174bpm.flac", 174.0, "C", MusicalMode.MAJOR, 440.0, -12.9),
        ("Sub_Zero_Halftime_64bpm.wav", 64.0, "A", MusicalMode.MINOR, 438.5, -14.0),
        ("Chrome_Echoes_Synth_130bpm.flac", 130.0, "F#", MusicalMode.MINOR, 440.0, -14.9),
        ("Velvet_Night_Acapella_125bpm.wav", 125.0, "Bb", MusicalMode.MINOR, 442.0, -16.1),
        ("Club_Weapon_Perc_128bpm.flac", 128.0, "G", MusicalMode.MINOR, 440.0, -13.4),
        ("Afterhours_Pad_122bpm.wav", 122.0, "B", MusicalMode.MINOR, 440.0, -15.6),
        ("Warehouse_Kick_132bpm.flac", 132.0, "C", MusicalMode.MINOR, 440.0, -13.1),
    )

    records: list[TrackAnalysisRecord] = [
        TrackAnalysisRecord(track=track_inst, created_at_utc="", updated_at_utc=""),
        TrackAnalysisRecord(track=track_vox, created_at_utc="", updated_at_utc=""),
    ]
    for idx, (fname, bpm, tonic, mode, tuning_hz, lufs) in enumerate(extra_specs):
        sha = hashlib.sha256(f"demo-lib-{idx}:{fname}".encode()).hexdigest()
        dur_frames = sr * (180 + idx * 12)
        cam = CamelotKey.from_tonic_mode(tonic, mode)
        t_ref = SourceTrackRef(
            track_id=f"demo-lib-{idx:02d}",
            audio_sha256=sha,
            original_filename=fname,
            duration_frames=dur_frames,
            sample_rate_hz=sr,
            channels=2,
            integrated_lufs=lufs,
            loudness_range_lu=5.2,
            beat_grid=BeatGrid(
                sample_rate_hz=sr,
                total_frames=dur_frames,
                nominal_bpm=bpm,
                beats=(),
                range_preset=BpmRangePreset.BPM_70_140,
            ),
            key_analysis=KeyAnalysis(
                primary=KeyCandidate(tonic, mode, cam, 0.90),
                tuning_frequency_hz=tuning_hz,
                detuning_cents=tuning_offset_cents(tuning_hz, 440.0),
                confidence=0.90,
                first_to_second_relative_strength=0.40,
                profile=KeyProfile.EDMA,
            ),
        )
        records.append(TrackAnalysisRecord(track=t_ref, created_at_utc="", updated_at_utc=""))

    return DemoShowcaseWorkspace(
        manifest=manifest,
        records=tuple(records),
        mipmaps=mipmaps,
        audio_buffers=audio_buffers,
    )


def create_demo_showcase_workspace(
    cache_dir: Path,
) -> tuple[
    MashupProjectManifest,
    tuple[TrackAnalysisRecord, ...],
    dict[tuple[str, StemKind], MemoryMappedMipmap],
]:
    """Build a realistic Track-B DJ mashup showcase with real Bessel RGB ``.msmp`` pyramids."""
    workspace = build_demo_showcase_workspace(cache_dir)
    return (workspace.manifest, workspace.records, workspace.mipmaps)


# ---------------------------------------------------------------------------
# 1. Virtualized Track Library Dock (`TrackLibraryDock`)
# ---------------------------------------------------------------------------


class TrackLibraryDock(QtWidgets.QDockWidget):
    """Virtualized multi-thousand-track DJ library browser dock with instant filtering & DnD."""

    track_add_requested = QtCore.Signal(object, object)  # (SourceTrackRef, StemKind)

    def __init__(
        self,
        *,
        master_key: CamelotKey | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__("Track Library", parent)
        self.setObjectName("TrackLibraryDock")
        self.setMinimumWidth(300)
        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
            | QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
        )

        self._model = TrackLibraryTableModel(master_key=master_key, parent=self)
        self._proxy = TrackLibraryFilterProxyModel(parent=self)
        self._proxy.setSourceModel(self._model)
        self._proxy.set_master_key(master_key)

        container = QtWidgets.QWidget(self)
        container.setObjectName("DockContent")
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Search input
        self._search_edit = QtWidgets.QLineEdit(container)
        self._search_edit.setPlaceholderText("Search track, Camelot (8A), Open Key (1m), BPM...")
        self._search_edit.setClearButtonEnabled(True)
        layout.addWidget(self._search_edit)

        # BPM range + half/double toggle row
        bpm_row = QtWidgets.QHBoxLayout()
        bpm_row.setSpacing(6)
        bpm_lbl = QtWidgets.QLabel("BPM:", container)
        bpm_lbl.setObjectName("MutedLabel")
        bpm_row.addWidget(bpm_lbl)

        self._min_bpm_spin = QtWidgets.QDoubleSpinBox(container)
        self._min_bpm_spin.setRange(MIN_BPM - 1.0, MAX_BPM)
        self._min_bpm_spin.setDecimals(0)
        self._min_bpm_spin.setValue(MIN_BPM - 1.0)
        self._min_bpm_spin.setSpecialValueText("Min")
        self._min_bpm_spin.setFixedWidth(58)
        bpm_row.addWidget(self._min_bpm_spin)

        dash_lbl = QtWidgets.QLabel("\u2013", container)
        dash_lbl.setObjectName("MutedLabel")
        bpm_row.addWidget(dash_lbl)

        self._max_bpm_spin = QtWidgets.QDoubleSpinBox(container)
        self._max_bpm_spin.setRange(MIN_BPM, MAX_BPM)
        self._max_bpm_spin.setDecimals(0)
        self._max_bpm_spin.setValue(MAX_BPM)
        self._max_bpm_spin.setFixedWidth(58)
        bpm_row.addWidget(self._max_bpm_spin)

        self._half_double_check = QtWidgets.QCheckBox("0.5x / 2x", container)
        self._half_double_check.setToolTip("Include half-time (0.5x) and double-time (2x) matches")
        bpm_row.addWidget(self._half_double_check)
        bpm_row.addStretch(1)
        layout.addLayout(bpm_row)

        # Harmonic compatibility filter + visible track count row
        key_row = QtWidgets.QHBoxLayout()
        key_row.setSpacing(6)
        self._compat_check = QtWidgets.QCheckBox("Compatible Key Only", container)
        key_row.addWidget(self._compat_check)
        key_row.addStretch(1)
        self._count_label = QtWidgets.QLabel("0 / 0 tracks", container)
        self._count_label.setObjectName("MutedLabel")
        key_row.addWidget(self._count_label)
        layout.addLayout(key_row)

        # True Qt Model/View virtualized QTableView (zero QTableWidget, zero setIndexWidget)
        self._table_view = QtWidgets.QTableView(container)
        self._table_view.setModel(self._proxy)
        self._table_view.setSortingEnabled(True)
        self._table_view.setAlternatingRowColors(True)
        self._table_view.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._table_view.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self._table_view.setDragEnabled(True)
        self._table_view.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.DragOnly)
        self._table_view.setDefaultDropAction(QtCore.Qt.DropAction.CopyAction)
        self._table_view.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table_view.setWordWrap(False)
        self._table_view.setTextElideMode(QtCore.Qt.TextElideMode.ElideRight)

        v_header = self._table_view.verticalHeader()
        v_header.setVisible(False)
        v_header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Fixed)
        v_header.setDefaultSectionSize(26)

        h_header = self._table_view.horizontalHeader()
        h_header.setStretchLastSection(False)
        h_header.setDefaultAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        col_widths = (142, 50, 68, 62, 76, 98, 58, 52, 54)
        for col_idx, width in enumerate(col_widths):
            self._table_view.setColumnWidth(col_idx, width)

        layout.addWidget(self._table_view, stretch=1)

        # Action footer
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(6)
        self._add_mix_btn = QtWidgets.QPushButton("Add Mix", container)
        self._add_mix_btn.setObjectName("PrimaryButton")
        _no_focus(self._add_mix_btn)
        btn_row.addWidget(self._add_mix_btn, stretch=1)

        self._add_vocal_btn = QtWidgets.QPushButton("Add Vocals (100Hz HPF)", container)
        _no_focus(self._add_vocal_btn)
        btn_row.addWidget(self._add_vocal_btn, stretch=1)
        layout.addLayout(btn_row)

        self.setWidget(container)

        # Wire filter signals
        self._search_edit.textChanged.connect(self._on_filter_ui_changed)
        self._min_bpm_spin.valueChanged.connect(self._on_filter_ui_changed)
        self._max_bpm_spin.valueChanged.connect(self._on_filter_ui_changed)
        self._half_double_check.toggled.connect(self._on_filter_ui_changed)
        self._compat_check.toggled.connect(self._on_filter_ui_changed)

        self._table_view.doubleClicked.connect(self._on_row_double_clicked)
        self._add_mix_btn.clicked.connect(lambda: self._emit_add_selected(StemKind.FULL_MIX))
        self._add_vocal_btn.clicked.connect(lambda: self._emit_add_selected(StemKind.LEAD_VOCALS))

        self._proxy.modelReset.connect(self.update_count_label)
        self._proxy.rowsInserted.connect(self.update_count_label)
        self._proxy.rowsRemoved.connect(self.update_count_label)
        self._proxy.layoutChanged.connect(self.update_count_label)
        self.update_count_label()

    @property
    def model(self) -> TrackLibraryTableModel:
        return self._model

    @property
    def proxy_model(self) -> TrackLibraryFilterProxyModel:
        return self._proxy

    @property
    def table_view(self) -> QtWidgets.QTableView:
        return self._table_view

    @property
    def search_edit(self) -> QtWidgets.QLineEdit:
        return self._search_edit

    @property
    def min_bpm_spin(self) -> QtWidgets.QDoubleSpinBox:
        return self._min_bpm_spin

    @property
    def max_bpm_spin(self) -> QtWidgets.QDoubleSpinBox:
        return self._max_bpm_spin

    @property
    def half_double_check(self) -> QtWidgets.QCheckBox:
        return self._half_double_check

    @property
    def compatible_only_check(self) -> QtWidgets.QCheckBox:
        return self._compat_check

    def set_records(self, records: Sequence[TrackAnalysisRecord | SourceTrackRef]) -> int:
        count = self._model.set_records(records)
        self.update_count_label()
        return count

    def load_from_store(self, store: TrackAnalysisStore) -> int:
        count = self._model.load_from_store(store)
        self.update_count_label()
        return count

    def set_master_key(self, master_key: CamelotKey | None) -> None:
        self._model.set_master_key(master_key)
        self._proxy.set_master_key(master_key)
        label = f"Compatible ({master_key.code})" if master_key is not None else "Compatible Key"
        self._compat_check.setText(label)
        self.update_count_label()

    def selected_track(self) -> SourceTrackRef | None:
        sel: QtCore.QItemSelectionModel | None = self._table_view.selectionModel()
        if sel is None:
            return None
        rows = sel.selectedRows()
        if not rows:
            return None
        src_idx = self._proxy.mapToSource(rows[0])
        return self._model.track_at(src_idx.row())

    def update_count_label(self) -> None:
        visible = self._proxy.rowCount()
        total = self._model.rowCount()
        self._count_label.setText(f"{visible:,} / {total:,}")

    def _on_filter_ui_changed(self) -> None:
        min_val = float(self._min_bpm_spin.value())
        max_val = float(self._max_bpm_spin.value())
        self._proxy.set_filters(
            text_query=self._search_edit.text(),
            min_bpm=None if min_val < MIN_BPM else min_val,
            max_bpm=None if max_val >= MAX_BPM else max_val,
            include_half_double_bpm=self._half_double_check.isChecked(),
            compatible_only=self._compat_check.isChecked(),
            update_bpm_bounds=True,
        )
        self.update_count_label()

    def _on_row_double_clicked(self, proxy_index: QtCore.QModelIndex) -> None:
        if not proxy_index.isValid():
            return
        src_idx = self._proxy.mapToSource(proxy_index)
        track = self._model.track_at(src_idx.row())
        if track is not None:
            self.track_add_requested.emit(track, StemKind.FULL_MIX)

    def _emit_add_selected(self, stem_kind: StemKind) -> None:
        track = self.selected_track()
        if track is None and self._proxy.rowCount() > 0:
            src_idx = self._proxy.mapToSource(self._proxy.index(0, int(TrackLibraryColumn.TITLE)))
            track = self._model.track_at(src_idx.row())
        if track is not None:
            self.track_add_requested.emit(track, stem_kind)


# ---------------------------------------------------------------------------
# 2. Harmonic Match Assistant Badge & Dock (`HarmonicMatchBadgeWidget`)
# ---------------------------------------------------------------------------


class HarmonicMatchBadgeWidget(QtWidgets.QWidget):
    """Harmonic Match Assistant badge, micro-tuning readout, and transposition controls."""

    semitone_edited = QtCore.Signal(str, int, bool)  # (clip_id, semitones, formant_preserve)
    apply_compatible_requested = QtCore.Signal(str, int)  # (clip_id, semitones)
    apply_exact_requested = QtCore.Signal(str, int)  # (clip_id, semitones)
    apply_split_requested = QtCore.Signal(str)  # (selected_clip_id)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._state: HarmonicMatchBadgeState | None = None
        self._syncing = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Prominent Color-Coded Tier Banner
        self._banner = QtWidgets.QFrame(self)
        self._banner.setObjectName("HarmonicBadgeBanner")
        self._banner.setProperty("tier", "unassigned")
        banner_lay = QtWidgets.QVBoxLayout(self._banner)
        banner_lay.setContentsMargins(10, 8, 10, 8)
        banner_lay.setSpacing(4)

        self._badge_title = QtWidgets.QLabel("HARMONIC MATCH · NO KEY", self._banner)
        self._badge_title.setObjectName("HarmonicBadgeTitle")
        self._badge_title.setWordWrap(True)
        banner_lay.addWidget(self._badge_title)

        self._badge_summary = QtWidgets.QLabel(
            "Select a clip to analyze Camelot key and micro-tuning alignment.",
            self._banner,
        )
        self._badge_summary.setObjectName("HarmonicBadgeSummary")
        self._badge_summary.setWordWrap(True)
        banner_lay.addWidget(self._badge_summary)
        layout.addWidget(self._banner)

        # Key & Micro-Tuning Info Card
        info_card = QtWidgets.QFrame(self)
        info_card.setObjectName("SectionCard")
        info_grid = QtWidgets.QGridLayout(info_card)
        info_grid.setContentsMargins(10, 8, 10, 8)
        info_grid.setHorizontalSpacing(8)
        info_grid.setVerticalSpacing(5)

        def _add_row(row: int, label_text: str) -> QtWidgets.QLabel:
            lbl = QtWidgets.QLabel(label_text, info_card)
            lbl.setObjectName("MutedLabel")
            val = QtWidgets.QLabel("—", info_card)
            val.setWordWrap(True)
            info_grid.addWidget(lbl, row, 0)
            info_grid.addWidget(val, row, 1)
            return val

        self._clip_value = _add_row(0, "Active Clip")
        self._source_key_value = _add_row(1, "Source Key")
        self._applied_key_value = _add_row(2, "Applied Key")
        self._target_key_value = _add_row(3, "Master Target")
        self._tuning_value = _add_row(4, "A440 Tuning")
        info_grid.setColumnStretch(1, 1)
        layout.addWidget(info_card)

        # Manual Semitone & Formant Controls
        ctrl_card = QtWidgets.QFrame(self)
        ctrl_card.setObjectName("SectionCard")
        ctrl_lay = QtWidgets.QVBoxLayout(ctrl_card)
        ctrl_lay.setContentsMargins(10, 8, 10, 8)
        ctrl_lay.setSpacing(6)

        semi_row = QtWidgets.QHBoxLayout()
        semi_lbl = QtWidgets.QLabel("Pitch Shift:", ctrl_card)
        semi_row.addWidget(semi_lbl)
        self._semitone_spin = QtWidgets.QSpinBox(ctrl_card)
        self._semitone_spin.setRange(-12, 12)
        self._semitone_spin.setSuffix(" st")
        self._semitone_spin.setFixedWidth(84)
        semi_row.addWidget(self._semitone_spin)
        semi_row.addStretch(1)
        ctrl_lay.addLayout(semi_row)

        formant_row = QtWidgets.QHBoxLayout()
        self._formant_check = QtWidgets.QCheckBox("Formant Preserve", ctrl_card)
        self._formant_check.setChecked(True)
        formant_row.addWidget(self._formant_check)
        self._formant_lock_badge = QtWidgets.QLabel("LOCK MANDATORY", ctrl_card)
        self._formant_lock_badge.setObjectName("FormantLockBadge")
        self._formant_lock_badge.setVisible(False)
        formant_row.addWidget(self._formant_lock_badge)
        formant_row.addStretch(1)
        ctrl_lay.addLayout(formant_row)
        layout.addWidget(ctrl_card)

        # One-Click Match Actions
        self._apply_compat_btn = QtWidgets.QPushButton("Apply Compatible Match", self)
        self._apply_compat_btn.setObjectName("PrimaryButton")
        _no_focus(self._apply_compat_btn)
        layout.addWidget(self._apply_compat_btn)

        self._apply_exact_btn = QtWidgets.QPushButton("Apply Exact Match", self)
        _no_focus(self._apply_exact_btn)
        layout.addWidget(self._apply_exact_btn)

        self._apply_split_btn = QtWidgets.QPushButton("Apply Split-Transposition", self)
        _no_focus(self._apply_split_btn)
        layout.addWidget(self._apply_split_btn)

        layout.addStretch(1)

        # Wire control signals
        self._semitone_spin.valueChanged.connect(self._on_manual_pitch_changed)
        self._formant_check.toggled.connect(self._on_manual_pitch_changed)
        self._apply_compat_btn.clicked.connect(self._on_apply_compatible)
        self._apply_exact_btn.clicked.connect(self._on_apply_exact)
        self._apply_split_btn.clicked.connect(self._on_apply_split)

        self.set_badge_state(HarmonicMatchViewModel.compute_state(None, None))

    @property
    def badge_state(self) -> HarmonicMatchBadgeState | None:
        return self._state

    @property
    def badge_title_label(self) -> QtWidgets.QLabel:
        return self._badge_title

    @property
    def badge_summary_label(self) -> QtWidgets.QLabel:
        return self._badge_summary

    @property
    def semitone_spin(self) -> QtWidgets.QSpinBox:
        return self._semitone_spin

    @property
    def formant_check(self) -> QtWidgets.QCheckBox:
        return self._formant_check

    @property
    def formant_lock_badge(self) -> QtWidgets.QLabel:
        return self._formant_lock_badge

    @property
    def apply_compatible_button(self) -> QtWidgets.QPushButton:
        return self._apply_compat_btn

    @property
    def apply_exact_button(self) -> QtWidgets.QPushButton:
        return self._apply_exact_btn

    @property
    def apply_split_button(self) -> QtWidgets.QPushButton:
        return self._apply_split_btn

    def set_badge_state(self, state: HarmonicMatchBadgeState) -> None:
        """Synchronize all visual labels, tier styling, and controls without signal loops."""
        self._state = state
        self._syncing = True
        try:
            self._banner.setProperty("tier", state.badge_level)
            style = self._banner.style()
            if style is not None:
                style.unpolish(self._banner)
                style.polish(self._banner)

            self._badge_title.setText(state.badge_title)
            self._badge_summary.setText(state.badge_summary)
            self._clip_value.setText(state.selected_clip_id or "None selected")

            if state.source_notation is not None:
                aliases = (
                    f" ({state.source_notation.enharmonic_aliases[1]})"
                    if len(state.source_notation.enharmonic_aliases) > 1
                    else ""
                )
                self._source_key_value.setText(
                    f"{state.source_notation.camelot} · {state.source_notation.open_key} · "
                    f"{state.source_notation.canonical_name}{aliases}"
                )
            else:
                self._source_key_value.setText("Unanalyzed")

            if state.current_landed_notation is not None:
                self._applied_key_value.setText(
                    f"{state.current_landed_notation.camelot} · "
                    f"{state.current_landed_notation.open_key} · "
                    f"{state.current_landed_notation.canonical_name} "
                    f"({state.current_semitone_shift:+d} st)"
                )
            else:
                self._applied_key_value.setText("—")

            if state.target_notation is not None:
                self._target_key_value.setText(
                    f"{state.target_notation.camelot} · {state.target_notation.open_key} · "
                    f"{state.target_notation.canonical_name}"
                )
            else:
                self._target_key_value.setText("Unset")

            self._tuning_value.setText(
                f"{state.source_tuning_hz:.1f} Hz ({state.source_detuning_cents:+.1f}c → "
                f"{state.micro_tuning_compensation_cents:+.1f}c comp)"
            )

            has_clip = state.selected_clip_id is not None
            with (
                QtCore.QSignalBlocker(self._semitone_spin),
                QtCore.QSignalBlocker(self._formant_check),
            ):
                self._semitone_spin.setEnabled(has_clip)
                self._semitone_spin.setValue(state.current_semitone_shift)

                mandatory = state.current_formant_lock_mandatory
                self._formant_check.setChecked(
                    True if mandatory else state.current_formant_preserve
                )
                self._formant_check.setEnabled(has_clip and not mandatory)
                self._formant_lock_badge.setVisible(mandatory)

            if state.has_keys and has_clip and state.recommended_compatible_key is not None:
                self._apply_compat_btn.setEnabled(True)
                self._apply_compat_btn.setText(
                    f"Apply Compatible ({state.recommended_compatible_shift:+d} st → "
                    f"{state.recommended_compatible_key.code})"
                )
            else:
                self._apply_compat_btn.setEnabled(False)
                self._apply_compat_btn.setText("Apply Compatible Match")

            if state.has_keys and has_clip and state.solution is not None:
                self._apply_exact_btn.setEnabled(True)
                lock_hint = " [Formant Lock]" if abs(state.exact_shift) >= 3 else ""
                self._apply_exact_btn.setText(
                    f"Apply Exact ({state.exact_shift:+d} st → "
                    f"{state.solution.exact_landed_key.code}){lock_hint}"
                )
            else:
                self._apply_exact_btn.setEnabled(False)
                self._apply_exact_btn.setText("Apply Exact Match")

            if state.can_apply_split and state.split_plan is not None:
                plan = state.split_plan
                self._apply_split_btn.setEnabled(True)
                self._apply_split_btn.setToolTip(
                    f"Atomically shift vocal {plan.vocal_semitone_shift:+d} st and "
                    f"companion pitched clip(s) {plan.instrumental_semitone_shift:+d} st "
                    f"to lock at {plan.vocal_landed_key.code}."
                )
                self._apply_split_btn.setText(
                    f"Apply Split (Voc {plan.vocal_semitone_shift:+d} / "
                    f"Inst {plan.instrumental_semitone_shift:+d} → {plan.vocal_landed_key.code})"
                )
            else:
                self._apply_split_btn.setEnabled(False)
                self._apply_split_btn.setText("Apply Split-Transposition")
                self._apply_split_btn.setToolTip(
                    "Available when vocal & companion tracks sit ±4..±6 semitones apart."
                )
        finally:
            self._syncing = False

    def _on_manual_pitch_changed(self) -> None:
        if self._syncing or self._state is None or self._state.selected_clip_id is None:
            return
        st = int(self._semitone_spin.value())
        formant = bool(self._formant_check.isChecked())
        if self._state.selected_is_vocal and abs(st) >= 3:
            formant = True
        self.semitone_edited.emit(self._state.selected_clip_id, st, formant)

    def _on_apply_compatible(self) -> None:
        if self._state is None or not self._state.has_keys or self._state.selected_clip_id is None:
            return
        self.apply_compatible_requested.emit(
            self._state.selected_clip_id,
            self._state.recommended_compatible_shift,
        )

    def _on_apply_exact(self) -> None:
        if self._state is None or not self._state.has_keys or self._state.selected_clip_id is None:
            return
        self.apply_exact_requested.emit(self._state.selected_clip_id, self._state.exact_shift)

    def _on_apply_split(self) -> None:
        if self._state is None or not self._state.can_apply_split:
            return
        clip_id = self._state.selected_clip_id or self._state.split_vocal_clip_id
        if clip_id is not None:
            self.apply_split_requested.emit(clip_id)


class HarmonicMatchDock(QtWidgets.QDockWidget):
    """Dockable panel hosting :class:`HarmonicMatchBadgeWidget`."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Harmonic Match Assistant", parent)
        self.setObjectName("HarmonicMatchDock")
        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
        )
        self._badge_widget = HarmonicMatchBadgeWidget(self)
        self._badge_widget.setObjectName("DockContent")
        self.setWidget(self._badge_widget)

    @property
    def badge_widget(self) -> HarmonicMatchBadgeWidget:
        return self._badge_widget


# ---------------------------------------------------------------------------
# 3. Transport & Selected-Clip 3-Band Isolator Dock (`TransportIsolatorDock`)
# ---------------------------------------------------------------------------


class TransportIsolatorDock(QtWidgets.QDockWidget):
    """Master transport, Mono Club Check, audio device picker, and 3-band full-kill isolator."""

    play_pause_toggled = QtCore.Signal()
    stop_requested = QtCore.Signal()
    rtz_requested = QtCore.Signal()
    master_bpm_changed = QtCore.Signal(float)
    master_key_changed = QtCore.Signal(object)  # CamelotKey
    mono_club_check_toggled = QtCore.Signal(bool)
    audio_device_changed = QtCore.Signal(object)  # int | None

    isolator_edit_started = QtCore.Signal(str, str)  # (clip_id, description)
    isolator_live_changed = QtCore.Signal(str, object, bool)  # (clip_id, IsolatorSettings, undo)
    isolator_edit_finished = QtCore.Signal(str)  # (clip_id)

    mix_edit_started = QtCore.Signal(str, str)  # (clip_id, description)
    mix_live_changed = QtCore.Signal(str, object, object, object, bool)
    mix_edit_finished = QtCore.Signal(str)  # (clip_id)
    slider_edit_cancelled = QtCore.Signal()

    def __init__(
        self,
        *,
        no_audio: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__("Transport && 3-Band Isolator Mixer", parent)
        self.setObjectName("TransportIsolatorDock")
        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
            | QtCore.Qt.DockWidgetArea.TopDockWidgetArea
        )

        self._syncing = False
        self._active_clip_id: str | None = None
        self._current_isolator: IsolatorSettings = IsolatorSettings()
        self._current_gain_db: float = 0.0
        self._current_muted: bool = False
        self._current_solo: bool = False
        self._dragging_isolator: bool = False
        self._dragging_gain: bool = False

        container = QtWidgets.QWidget(self)
        container.setObjectName("DockContent")
        root = QtWidgets.QHBoxLayout(container)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(10)

        # ---- Left Card: Master Transport & Output ----
        transport_card = QtWidgets.QFrame(container)
        transport_card.setObjectName("SectionCard")
        t_lay = QtWidgets.QVBoxLayout(transport_card)
        t_lay.setContentsMargins(10, 8, 10, 8)
        t_lay.setSpacing(6)

        t_title = QtWidgets.QLabel("MASTER TRANSPORT & OUTPUT", transport_card)
        t_title.setObjectName("SectionTitle")
        t_lay.addWidget(t_title)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(6)
        self._rtz_btn = QtWidgets.QPushButton("|< RTZ", transport_card)
        _no_focus(self._rtz_btn)
        btn_row.addWidget(self._rtz_btn)

        self._play_btn = QtWidgets.QPushButton("Play", transport_card)
        self._play_btn.setObjectName("PlayButton")
        self._play_btn.setCheckable(True)
        self._play_btn.setMinimumWidth(84)
        _no_focus(self._play_btn)
        btn_row.addWidget(self._play_btn)

        self._stop_btn = QtWidgets.QPushButton("Stop", transport_card)
        _no_focus(self._stop_btn)
        btn_row.addWidget(self._stop_btn)

        self._mono_btn = QtWidgets.QPushButton("Mono Club Check", transport_card)
        self._mono_btn.setObjectName("MonoCheckButton")
        self._mono_btn.setCheckable(True)
        _no_focus(self._mono_btn)
        btn_row.addWidget(self._mono_btn)
        t_lay.addLayout(btn_row)

        master_row = QtWidgets.QHBoxLayout()
        master_row.setSpacing(6)
        bpm_lbl = QtWidgets.QLabel("Master BPM:", transport_card)
        bpm_lbl.setObjectName("MutedLabel")
        master_row.addWidget(bpm_lbl)

        self._master_bpm_spin = QtWidgets.QDoubleSpinBox(transport_card)
        self._master_bpm_spin.setRange(MIN_BPM, MAX_BPM)
        self._master_bpm_spin.setDecimals(1)
        self._master_bpm_spin.setSingleStep(0.5)
        self._master_bpm_spin.setValue(128.0)
        self._master_bpm_spin.setFixedWidth(78)
        master_row.addWidget(self._master_bpm_spin)

        key_lbl = QtWidgets.QLabel("Master Key:", transport_card)
        key_lbl.setObjectName("MutedLabel")
        master_row.addWidget(key_lbl)

        self._master_key_combo = QtWidgets.QComboBox(transport_card)
        for ckey in ALL_CAMELOT_KEYS:
            self._master_key_combo.addItem(
                f"{ckey.code} · {ckey.canonical_name} ({ckey.open_key})",
                ckey,
            )
        self._master_key_combo.setMinimumWidth(148)
        master_row.addWidget(self._master_key_combo, stretch=1)
        t_lay.addLayout(master_row)

        dev_row = QtWidgets.QHBoxLayout()
        dev_row.setSpacing(6)
        dev_lbl = QtWidgets.QLabel("Audio Output:", transport_card)
        dev_lbl.setObjectName("MutedLabel")
        dev_row.addWidget(dev_lbl)

        self._device_combo = QtWidgets.QComboBox(transport_card)
        self._populate_audio_devices(no_audio=no_audio)
        dev_row.addWidget(self._device_combo, stretch=1)
        t_lay.addLayout(dev_row)
        t_lay.addStretch(1)

        root.addWidget(transport_card, stretch=4)

        # ---- Right Card: Selected Clip 3-Band Isolator & Mix Strip ----
        iso_card = QtWidgets.QFrame(container)
        iso_card.setObjectName("SectionCard")
        i_lay = QtWidgets.QVBoxLayout(iso_card)
        i_lay.setContentsMargins(10, 8, 10, 8)
        i_lay.setSpacing(6)

        iso_hdr = QtWidgets.QHBoxLayout()
        self._clip_header_label = QtWidgets.QLabel("SELECTED CLIP ISOLATOR · None", iso_card)
        self._clip_header_label.setObjectName("SectionTitle")
        iso_hdr.addWidget(self._clip_header_label)
        iso_hdr.addStretch(1)

        self._hpf_check = QtWidgets.QCheckBox("100 Hz Vocal HPF", iso_card)
        iso_hdr.addWidget(self._hpf_check)

        self._mute_btn = QtWidgets.QPushButton("M", iso_card)
        self._mute_btn.setObjectName("MuteButton")
        self._mute_btn.setCheckable(True)
        self._mute_btn.setFixedWidth(34)
        self._mute_btn.setToolTip("Mute selected clip")
        _no_focus(self._mute_btn)
        iso_hdr.addWidget(self._mute_btn)

        self._solo_btn = QtWidgets.QPushButton("S", iso_card)
        self._solo_btn.setObjectName("SoloButton")
        self._solo_btn.setCheckable(True)
        self._solo_btn.setFixedWidth(34)
        self._solo_btn.setToolTip("Solo selected clip")
        _no_focus(self._solo_btn)
        iso_hdr.addWidget(self._solo_btn)
        i_lay.addLayout(iso_hdr)

        # 3-Band Full-Kill Isolator Grid
        band_grid = QtWidgets.QGridLayout()
        band_grid.setHorizontalSpacing(8)
        band_grid.setVerticalSpacing(4)

        def _make_band_row(
            row: int,
            title: str,
            kill_text: str,
            band_name: str,
        ) -> tuple[QtWidgets.QSlider, QtWidgets.QLabel, QtWidgets.QPushButton]:
            lbl = QtWidgets.QLabel(title, iso_card)
            lbl.setMinimumWidth(86)
            slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal, iso_card)
            slider.setRange(int(MIN_GAIN_DB * 10), int(MAX_GAIN_DB * 10))
            slider.setSingleStep(5)
            slider.setPageStep(30)
            slider.setValue(0)
            readout = QtWidgets.QLabel("0.0 dB", iso_card)
            readout.setObjectName("DbReadout")
            readout.setFixedWidth(62)
            readout.setAlignment(
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
            )
            kill_btn = QtWidgets.QPushButton(kill_text, iso_card)
            kill_btn.setObjectName("KillButton")
            kill_btn.setCheckable(True)
            kill_btn.setFixedWidth(84)
            _no_focus(kill_btn)

            band_grid.addWidget(lbl, row, 0)
            band_grid.addWidget(slider, row, 1)
            band_grid.addWidget(readout, row, 2)
            band_grid.addWidget(kill_btn, row, 3)

            slider.sliderPressed.connect(lambda bn=band_name: self._on_iso_slider_pressed(bn))
            slider.valueChanged.connect(lambda _v, bn=band_name: self._on_iso_slider_changed(bn))
            slider.sliderReleased.connect(self._on_iso_slider_released)
            kill_btn.toggled.connect(lambda _c, bn=band_name: self._on_kill_toggled(bn))
            return (slider, readout, kill_btn)

        self._low_slider, self._low_readout, self._low_kill_btn = _make_band_row(
            0, "Low (<246 Hz)", "LOW KILL", "low"
        )
        self._mid_slider, self._mid_readout, self._mid_kill_btn = _make_band_row(
            1, "Mid (246-2.5k)", "MID KILL", "mid"
        )
        self._high_slider, self._high_readout, self._high_kill_btn = _make_band_row(
            2, "High (>2.5k)", "HIGH KILL", "high"
        )

        # Pocket Carve EQ & Gain row
        carve_lbl = QtWidgets.QLabel("Vocal Pocket", iso_card)
        self._carve_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal, iso_card)
        self._carve_slider.setRange(-120, 0)
        self._carve_slider.setSingleStep(5)
        self._carve_slider.setValue(0)
        self._carve_readout = QtWidgets.QLabel("0.0 dB", iso_card)
        self._carve_readout.setObjectName("DbReadout")
        self._carve_readout.setFixedWidth(62)
        self._carve_readout.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        gain_lbl = QtWidgets.QLabel("Clip Gain", iso_card)
        self._gain_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal, iso_card)
        self._gain_slider.setRange(int(MIN_GAIN_DB * 10), int(MAX_GAIN_DB * 10))
        self._gain_slider.setSingleStep(5)
        self._gain_slider.setValue(0)
        self._gain_readout = QtWidgets.QLabel("0.0 dB", iso_card)
        self._gain_readout.setObjectName("DbReadout")
        self._gain_readout.setFixedWidth(62)
        self._gain_readout.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        # Place Pocket Carve + Clip Gain side-by-side cleanly on row 3
        sub_row = QtWidgets.QHBoxLayout()
        sub_row.setSpacing(8)
        sub_row.addWidget(carve_lbl)
        sub_row.addWidget(self._carve_slider, stretch=1)
        sub_row.addWidget(self._carve_readout)
        sub_row.addSpacing(12)
        sub_row.addWidget(gain_lbl)
        sub_row.addWidget(self._gain_slider, stretch=1)
        sub_row.addWidget(self._gain_readout)

        band_grid.setColumnStretch(1, 1)
        i_lay.addLayout(band_grid)
        i_lay.addLayout(sub_row)

        root.addWidget(iso_card, stretch=6)
        self.setWidget(container)

        # Wire transport & extra clip controls
        self._rtz_btn.clicked.connect(self.rtz_requested.emit)
        self._play_btn.clicked.connect(self.play_pause_toggled.emit)
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        self._mono_btn.toggled.connect(self._on_mono_toggled)
        self._master_bpm_spin.valueChanged.connect(self._on_master_bpm_changed)
        self._master_key_combo.currentIndexChanged.connect(self._on_master_key_changed)
        self._device_combo.currentIndexChanged.connect(self._on_audio_device_changed)

        self._carve_slider.sliderPressed.connect(
            lambda: self._on_iso_slider_pressed("pocket_carve")
        )
        self._carve_slider.valueChanged.connect(
            lambda _v: self._on_iso_slider_changed("pocket_carve")
        )
        self._carve_slider.sliderReleased.connect(self._on_iso_slider_released)
        self._hpf_check.toggled.connect(self._on_hpf_toggled)

        self._gain_slider.sliderPressed.connect(self._on_gain_slider_pressed)
        self._gain_slider.valueChanged.connect(self._on_gain_slider_changed)
        self._gain_slider.sliderReleased.connect(self._on_gain_slider_released)
        self._mute_btn.toggled.connect(self._on_mute_toggled)
        self._solo_btn.toggled.connect(self._on_solo_toggled)

        for slider in (
            self._low_slider,
            self._mid_slider,
            self._high_slider,
            self._carve_slider,
            self._gain_slider,
        ):
            slider.installEventFilter(self)

        self.set_selected_clip(None)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if (
            event.type() == QtCore.QEvent.Type.KeyPress
            and isinstance(event, QtGui.QKeyEvent)
            and event.key() == QtCore.Qt.Key.Key_Escape
            and self.has_active_slider_transaction()
        ):
            self.cancel_active_slider_transactions()
            self.slider_edit_cancelled.emit()
            event.accept()
            return True
        return super().eventFilter(watched, event)

    # -- Properties for Testing & Introspection --

    @property
    def play_button(self) -> QtWidgets.QPushButton:
        return self._play_btn

    @property
    def stop_button(self) -> QtWidgets.QPushButton:
        return self._stop_btn

    @property
    def rtz_button(self) -> QtWidgets.QPushButton:
        return self._rtz_btn

    @property
    def mono_check_button(self) -> QtWidgets.QPushButton:
        return self._mono_btn

    @property
    def master_bpm_spin(self) -> QtWidgets.QDoubleSpinBox:
        return self._master_bpm_spin

    @property
    def master_key_combo(self) -> QtWidgets.QComboBox:
        return self._master_key_combo

    @property
    def audio_device_combo(self) -> QtWidgets.QComboBox:
        return self._device_combo

    @property
    def low_slider(self) -> QtWidgets.QSlider:
        return self._low_slider

    @property
    def mid_slider(self) -> QtWidgets.QSlider:
        return self._mid_slider

    @property
    def high_slider(self) -> QtWidgets.QSlider:
        return self._high_slider

    @property
    def low_kill_button(self) -> QtWidgets.QPushButton:
        return self._low_kill_btn

    @property
    def mid_kill_button(self) -> QtWidgets.QPushButton:
        return self._mid_kill_btn

    @property
    def high_kill_button(self) -> QtWidgets.QPushButton:
        return self._high_kill_btn

    @property
    def hpf_checkbox(self) -> QtWidgets.QCheckBox:
        return self._hpf_check

    @property
    def pocket_carve_slider(self) -> QtWidgets.QSlider:
        return self._carve_slider

    @property
    def gain_slider(self) -> QtWidgets.QSlider:
        return self._gain_slider

    @property
    def mute_button(self) -> QtWidgets.QPushButton:
        return self._mute_btn

    @property
    def solo_button(self) -> QtWidgets.QPushButton:
        return self._solo_btn

    def _populate_audio_devices(self, *, no_audio: bool) -> None:
        self._device_combo.clear()
        devices = _safe_list_audio_devices(no_audio=no_audio)
        if not devices:
            self._device_combo.addItem("Headless / No Audio Output", None)
            self._device_combo.setEnabled(False)
            return
        self._device_combo.setEnabled(True)
        default_idx = 0
        for idx, dev in enumerate(devices):
            label = f"{dev.name} [{dev.host_api_name}]"
            self._device_combo.addItem(label, dev.index)
            if dev.is_default_output:
                default_idx = idx
        self._device_combo.setCurrentIndex(default_idx)

    def set_playing(self, playing: bool) -> None:
        self._syncing = True
        try:
            with QtCore.QSignalBlocker(self._play_btn):
                self._play_btn.setChecked(playing)
                self._play_btn.setText("Pause" if playing else "Play")
        finally:
            self._syncing = False

    def sync_master_state(self, manifest: MashupProjectManifest) -> None:
        """Sync master BPM, master key, and Mono Club Check without emitting loops."""
        self._syncing = True
        try:
            with (
                QtCore.QSignalBlocker(self._master_bpm_spin),
                QtCore.QSignalBlocker(self._master_key_combo),
                QtCore.QSignalBlocker(self._mono_btn),
            ):
                self._master_bpm_spin.setValue(manifest.master_bpm)
                self._mono_btn.setChecked(manifest.mono_club_check)
                if manifest.master_key is not None:
                    for idx in range(self._master_key_combo.count()):
                        if self._master_key_combo.itemData(idx) == manifest.master_key:
                            self._master_key_combo.setCurrentIndex(idx)
                            break
        finally:
            self._syncing = False

    def selected_audio_device_index(self) -> int | None:
        data = self._device_combo.currentData()
        return data if isinstance(data, int) and not isinstance(data, bool) else None

    def has_active_slider_transaction(self) -> bool:
        return self._dragging_isolator or self._dragging_gain

    def cancel_active_slider_transactions(self) -> None:
        """Reset active slider drag flags when cancelling via Escape."""
        self._dragging_isolator = False
        self._dragging_gain = False

    def finish_active_slider_transactions(self) -> None:
        """Commit any open slider drag transaction before clip selection switches."""
        if self._dragging_isolator and self._active_clip_id is not None:
            self._dragging_isolator = False
            self.isolator_edit_finished.emit(self._active_clip_id)
        if self._dragging_gain and self._active_clip_id is not None:
            self._dragging_gain = False
            self.mix_edit_finished.emit(self._active_clip_id)

    def set_selected_clip(self, clip: StemClip | None) -> None:
        """Sync all isolator and channel-strip controls to ``clip`` cleanly."""
        next_id = clip.clip_id if clip is not None else None
        if next_id != self._active_clip_id:
            self.finish_active_slider_transactions()

        self._active_clip_id = next_id
        self._syncing = True
        try:
            enabled = clip is not None
            for w in (
                self._low_slider,
                self._mid_slider,
                self._high_slider,
                self._low_kill_btn,
                self._mid_kill_btn,
                self._high_kill_btn,
                self._hpf_check,
                self._carve_slider,
                self._gain_slider,
                self._mute_btn,
                self._solo_btn,
            ):
                w.setEnabled(enabled)

            if clip is None:
                self._clip_header_label.setText("SELECTED CLIP ISOLATOR · None")
                self._current_isolator = IsolatorSettings()
                self._current_gain_db = 0.0
                self._current_muted = False
                self._current_solo = False
            else:
                self._clip_header_label.setText(
                    f"SELECTED CLIP ISOLATOR · {clip.clip_id} ({clip.stem_kind.value.upper()})"
                )
                self._current_isolator = clip.isolator
                self._current_gain_db = clip.gain_db
                self._current_muted = clip.muted
                self._current_solo = clip.solo

            iso = self._current_isolator
            with (
                QtCore.QSignalBlocker(self._low_slider),
                QtCore.QSignalBlocker(self._mid_slider),
                QtCore.QSignalBlocker(self._high_slider),
                QtCore.QSignalBlocker(self._low_kill_btn),
                QtCore.QSignalBlocker(self._mid_kill_btn),
                QtCore.QSignalBlocker(self._high_kill_btn),
                QtCore.QSignalBlocker(self._hpf_check),
                QtCore.QSignalBlocker(self._carve_slider),
                QtCore.QSignalBlocker(self._gain_slider),
                QtCore.QSignalBlocker(self._mute_btn),
                QtCore.QSignalBlocker(self._solo_btn),
            ):
                self._low_slider.setValue(round(iso.low_gain_db * 10.0))
                self._mid_slider.setValue(round(iso.mid_gain_db * 10.0))
                self._high_slider.setValue(round(iso.high_gain_db * 10.0))
                self._low_kill_btn.setChecked(iso.low_kill)
                self._mid_kill_btn.setChecked(iso.mid_kill)
                self._high_kill_btn.setChecked(iso.high_kill)
                self._hpf_check.setChecked(iso.high_pass_enabled)
                self._carve_slider.setValue(round(iso.vocal_pocket_carve_db * 10.0))
                self._gain_slider.setValue(round(self._current_gain_db * 10.0))
                self._mute_btn.setChecked(self._current_muted)
                self._solo_btn.setChecked(self._current_solo)

            self._refresh_readouts()
        finally:
            self._syncing = False

    def _refresh_readouts(self) -> None:
        iso = self._current_isolator
        self._low_readout.setText("KILL" if iso.low_kill else f"{iso.low_gain_db:+.1f} dB")
        self._mid_readout.setText("KILL" if iso.mid_kill else f"{iso.mid_gain_db:+.1f} dB")
        self._high_readout.setText("KILL" if iso.high_kill else f"{iso.high_gain_db:+.1f} dB")
        self._carve_readout.setText(f"{iso.vocal_pocket_carve_db:.1f} dB")
        self._gain_readout.setText(f"{self._current_gain_db:+.1f} dB")

    def _build_isolator_from_widgets(self) -> IsolatorSettings:
        return replace(
            self._current_isolator,
            low_gain_db=round(self._low_slider.value() / 10.0, 1),
            mid_gain_db=round(self._mid_slider.value() / 10.0, 1),
            high_gain_db=round(self._high_slider.value() / 10.0, 1),
            low_kill=self._low_kill_btn.isChecked(),
            mid_kill=self._mid_kill_btn.isChecked(),
            high_kill=self._high_kill_btn.isChecked(),
            high_pass_enabled=self._hpf_check.isChecked(),
            vocal_pocket_carve_db=round(self._carve_slider.value() / 10.0, 1),
        )

    # -- Signal Handlers --

    def _on_mono_toggled(self, checked: bool) -> None:
        if not self._syncing:
            self.mono_club_check_toggled.emit(bool(checked))

    def _on_master_bpm_changed(self, value: float) -> None:
        if not self._syncing:
            self.master_bpm_changed.emit(float(value))

    def _on_master_key_changed(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        ckey = self._master_key_combo.itemData(idx)
        if isinstance(ckey, CamelotKey):
            self.master_key_changed.emit(ckey)

    def _on_audio_device_changed(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        self.audio_device_changed.emit(self._device_combo.itemData(idx))

    def _on_iso_slider_pressed(self, band_name: str) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        if self._dragging_isolator:
            self.isolator_edit_finished.emit(self._active_clip_id)
        self._dragging_isolator = True
        self.isolator_edit_started.emit(
            self._active_clip_id, f"Adjust {band_name} EQ ({self._active_clip_id})"
        )

    def _on_iso_slider_changed(self, _band_name: str) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        next_iso = self._build_isolator_from_widgets()
        self._current_isolator = next_iso
        self._refresh_readouts()
        self.isolator_live_changed.emit(self._active_clip_id, next_iso, not self._dragging_isolator)

    def _on_iso_slider_released(self) -> None:
        if not self._dragging_isolator or self._active_clip_id is None:
            return
        self._dragging_isolator = False
        self.isolator_edit_finished.emit(self._active_clip_id)

    def _on_kill_toggled(self, _band_name: str) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        # Full-Kill preserves underlying slider dB values untouched!
        next_iso = self._build_isolator_from_widgets()
        self._current_isolator = next_iso
        self._refresh_readouts()
        self.isolator_live_changed.emit(self._active_clip_id, next_iso, True)

    def _on_hpf_toggled(self, _checked: bool) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        next_iso = self._build_isolator_from_widgets()
        self._current_isolator = next_iso
        self._refresh_readouts()
        self.isolator_live_changed.emit(self._active_clip_id, next_iso, True)

    def _on_gain_slider_pressed(self) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        if self._dragging_gain:
            self.mix_edit_finished.emit(self._active_clip_id)
        self._dragging_gain = True
        self.mix_edit_started.emit(self._active_clip_id, f"Adjust gain ({self._active_clip_id})")

    def _on_gain_slider_changed(self, value: int) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        self._current_gain_db = round(value / 10.0, 1)
        self._refresh_readouts()
        self.mix_live_changed.emit(
            self._active_clip_id,
            self._current_gain_db,
            None,
            None,
            not self._dragging_gain,
        )

    def _on_gain_slider_released(self) -> None:
        if not self._dragging_gain or self._active_clip_id is None:
            return
        self._dragging_gain = False
        self.mix_edit_finished.emit(self._active_clip_id)

    def _on_mute_toggled(self, checked: bool) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        self._current_muted = bool(checked)
        self.mix_live_changed.emit(self._active_clip_id, None, self._current_muted, None, True)

    def _on_solo_toggled(self, checked: bool) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        self._current_solo = bool(checked)
        self.mix_live_changed.emit(self._active_clip_id, None, None, self._current_solo, True)


# ---------------------------------------------------------------------------
# 4. Track-B Model Manager Dialog (`ModelManagerDialog`)
# ---------------------------------------------------------------------------


class ModelManagerDialog(QtWidgets.QDialog):
    """Track-B SHA-256 Model Manager with mandatory UVR credit & excluded audit view.

    Performs zero network calls on dialog open; all errors surface in an inline status
    banner rather than blocking headless tests with modal alerts.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        *,
        file_picker: Callable[[ModelCatalogEntry], Path | None] | None = None,
        downloader: ModelDownloader | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model Manager — Licensing Track B (SHA-256 Verified)")
        self.resize(940, 620)
        self.setStyleSheet(STUDIO_DARK_QSS)

        self._manager = model_manager
        self._file_picker = file_picker
        self._downloader = downloader
        # Snapshot custom entries registered on the initial manager so tier toggles preserve them
        self._custom_entries: dict[str, ModelCatalogEntry] = {}
        builtin_ids = {entry.model_id for entry in BUILTIN_MODEL_CATALOG}
        for entry in model_manager.list_models(include_unavailable_opt_in=True):
            if entry.model_id not in builtin_ids:
                self._custom_entries[entry.model_id] = entry

        self._catalog_model = ModelCatalogTableModel(self._manager, parent=self)
        self._excluded_model = ExcludedModelsTableModel(parent=self)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Mandatory Visible UVR Attribution Banner (always rendered prominently)
        credit_banner = QtWidgets.QFrame(self)
        credit_banner.setObjectName("UvrCreditBanner")
        cb_lay = QtWidgets.QVBoxLayout(credit_banner)
        cb_lay.setContentsMargins(12, 8, 12, 8)
        cb_lay.setSpacing(3)

        self._uvr_banner_label = QtWidgets.QLabel(
            f"Mandatory Attribution (Track B MIT+Credit): {UVR_MANDATORY_CREDIT} — "
            "UVR-Team MDX-Net (Inst_HQ_1..5, KARA_2) & VR-Arch (DeEcho-DeReverb)",
            credit_banner,
        )
        self._uvr_banner_label.setStyleSheet("font-weight: 700; color: #E0F2FE;")
        self._uvr_banner_label.setWordWrap(True)
        cb_lay.addWidget(self._uvr_banner_label)

        sub_note = QtWidgets.QLabel(
            f"Models Directory: {self._manager.models_dir}  |  "
            "Zero network access until explicitly requested; all checkpoints SHA-256 verified.",
            credit_banner,
        )
        sub_note.setObjectName("MutedLabel")
        sub_note.setWordWrap(True)
        cb_lay.addWidget(sub_note)
        root.addWidget(credit_banner)

        # Opt-in Tier Filters
        opt_row = QtWidgets.QHBoxLayout()
        opt_row.setSpacing(14)
        self._opt_gpl_check = QtWidgets.QCheckBox(
            "Opt-in: GPL-3.0 External Data (Mere Aggregation)", self
        )
        self._opt_gpl_check.setChecked(self._manager.allow_gpl_external_data)
        opt_row.addWidget(self._opt_gpl_check)

        self._opt_unstated_check = QtWidgets.QCheckBox(
            "Opt-in: Unstated MSST Release Assets (Verify Commercial Use)", self
        )
        self._opt_unstated_check.setChecked(self._manager.allow_unstated_verify)
        opt_row.addWidget(self._opt_unstated_check)
        opt_row.addStretch(1)
        root.addLayout(opt_row)

        # Inline Status / Error Banner (non-blocking)
        self._status_banner = QtWidgets.QFrame(self)
        self._status_banner.setObjectName("ModelStatusBanner")
        self._status_banner.setProperty("severity", "info")
        sb_lay = QtWidgets.QHBoxLayout(self._status_banner)
        sb_lay.setContentsMargins(10, 6, 10, 6)
        self._status_label = QtWidgets.QLabel(
            "Ready. Select a Track-B checkpoint to install from a local file or verify SHA-256.",
            self._status_banner,
        )
        self._status_label.setWordWrap(True)
        sb_lay.addWidget(self._status_label)
        root.addWidget(self._status_banner)

        # Tabs: Track-B Catalog & Excluded Non-Commercial Audit
        self._tabs = QtWidgets.QTabWidget(self)

        # Tab 1: Track-B Catalog
        cat_tab = QtWidgets.QWidget(self._tabs)
        cat_lay = QtWidgets.QVBoxLayout(cat_tab)
        cat_lay.setContentsMargins(8, 8, 8, 8)
        cat_lay.setSpacing(8)

        self._catalog_view = QtWidgets.QTableView(cat_tab)
        self._catalog_view.setModel(self._catalog_model)
        self._catalog_view.setAlternatingRowColors(True)
        self._catalog_view.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._catalog_view.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self._catalog_view.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self._catalog_view.verticalHeader().setVisible(False)
        self._catalog_view.verticalHeader().setDefaultSectionSize(26)
        self._catalog_view.horizontalHeader().setStretchLastSection(True)
        for col_i, width in enumerate((230, 125, 165, 72, 145, 105)):
            self._catalog_view.setColumnWidth(col_i, width)
        cat_lay.addWidget(self._catalog_view, stretch=1)

        act_row = QtWidgets.QHBoxLayout()
        act_row.setSpacing(8)
        self._install_file_btn = QtWidgets.QPushButton("Install from Local File...", cat_tab)
        self._install_file_btn.setObjectName("PrimaryButton")
        _no_focus(self._install_file_btn)
        act_row.addWidget(self._install_file_btn)

        self._download_btn = QtWidgets.QPushButton("Download / Install", cat_tab)
        _no_focus(self._download_btn)
        act_row.addWidget(self._download_btn)

        self._verify_btn = QtWidgets.QPushButton("Verify Selected SHA-256", cat_tab)
        _no_focus(self._verify_btn)
        act_row.addWidget(self._verify_btn)

        self._verify_all_btn = QtWidgets.QPushButton("Verify All Installed", cat_tab)
        _no_focus(self._verify_all_btn)
        act_row.addWidget(self._verify_all_btn)
        act_row.addStretch(1)
        cat_lay.addLayout(act_row)

        self._tabs.addTab(cat_tab, "Track-B Model Catalog")

        # Tab 2: Excluded Non-Commercial Audit (Hard-Blocked)
        exc_tab = QtWidgets.QWidget(self._tabs)
        exc_lay = QtWidgets.QVBoxLayout(exc_tab)
        exc_lay.setContentsMargins(8, 8, 8, 8)
        exc_lay.setSpacing(6)

        exc_note = QtWidgets.QLabel(
            "These checkpoints are permanently excluded under Licensing Track B "
            "(research-only or CC-BY-NC weights) and cannot be installed or activated.",
            exc_tab,
        )
        exc_note.setObjectName("MutedLabel")
        exc_note.setWordWrap(True)
        exc_lay.addWidget(exc_note)

        self._excluded_view = QtWidgets.QTableView(exc_tab)
        self._excluded_view.setModel(self._excluded_model)
        self._excluded_view.setAlternatingRowColors(True)
        self._excluded_view.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._excluded_view.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self._excluded_view.verticalHeader().setVisible(False)
        self._excluded_view.verticalHeader().setDefaultSectionSize(26)
        self._excluded_view.horizontalHeader().setStretchLastSection(True)
        for col_i, width in enumerate((185, 95, 120, 95, 195)):
            self._excluded_view.setColumnWidth(col_i, width)
        exc_lay.addWidget(self._excluded_view, stretch=1)

        self._tabs.addTab(exc_tab, "Excluded Non-Commercial Audit (Blocked)")
        root.addWidget(self._tabs, stretch=1)

        # Required Credits & Licensing Notices Box
        notices_lbl = QtWidgets.QLabel(
            "Required In-App Credits & Licensing Compliance Notices:", self
        )
        notices_lbl.setObjectName("SectionTitle")
        root.addWidget(notices_lbl)

        self._notices_text = QtWidgets.QPlainTextEdit(self)
        self._notices_text.setReadOnly(True)
        self._notices_text.setMaximumHeight(112)
        root.addWidget(self._notices_text)

        # Dialog footer
        footer = QtWidgets.QHBoxLayout()
        footer.addStretch(1)
        close_btn = QtWidgets.QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

        # Wire actions
        self._opt_gpl_check.toggled.connect(self._on_opt_in_changed)
        self._opt_unstated_check.toggled.connect(self._on_opt_in_changed)
        self._install_file_btn.clicked.connect(self.install_selected_from_file)
        self._download_btn.clicked.connect(self.download_selected_model)
        self._verify_btn.clicked.connect(self.verify_selected_model)
        self._verify_all_btn.clicked.connect(self.verify_all_installed_models)

        if self._catalog_model.rowCount() > 0:
            self._catalog_view.selectRow(0)
        self._refresh_notices_text()

    # -- Properties --

    @property
    def model_manager(self) -> ModelManager:
        return self._manager

    @property
    def catalog_model(self) -> ModelCatalogTableModel:
        return self._catalog_model

    @property
    def excluded_model(self) -> ExcludedModelsTableModel:
        return self._excluded_model

    @property
    def catalog_view(self) -> QtWidgets.QTableView:
        return self._catalog_view

    @property
    def excluded_view(self) -> QtWidgets.QTableView:
        return self._excluded_view

    @property
    def tabs(self) -> QtWidgets.QTabWidget:
        return self._tabs

    @property
    def uvr_banner_label(self) -> QtWidgets.QLabel:
        return self._uvr_banner_label

    @property
    def status_label(self) -> QtWidgets.QLabel:
        return self._status_label

    @property
    def notices_text(self) -> QtWidgets.QPlainTextEdit:
        return self._notices_text

    @property
    def opt_in_gpl_checkbox(self) -> QtWidgets.QCheckBox:
        return self._opt_gpl_check

    @property
    def opt_in_unstated_checkbox(self) -> QtWidgets.QCheckBox:
        return self._opt_unstated_check

    def _set_status(self, message: str, *, severity: str = "info") -> None:
        self._status_label.setText(message)
        self._status_banner.setProperty("severity", severity)
        style = self._status_banner.style()
        if style is not None:
            style.unpolish(self._status_banner)
            style.polish(self._status_banner)

    def _refresh_notices_text(self) -> None:
        sections = [
            self._manager.format_credits_notice(),
            "",
            f"CPJKU/beat_this Training Data Note: {BEAT_THIS_TRAINING_DATA_NOTE}",
            f"GPL-3.0 External Data Policy: {GPL_EXTERNAL_DATA_NOTICE}",
            f"Unstated MSST Weights Policy: {UNSTATED_COMMERCIAL_VERIFY_NOTICE}",
        ]
        self._notices_text.setPlainText("\n".join(sections))

    def selected_entry(self) -> ModelCatalogEntry | None:
        sel: QtCore.QItemSelectionModel | None = self._catalog_view.selectionModel()
        if sel is None:
            return None
        rows = sel.selectedRows()
        if not rows:
            return None
        return self._catalog_model.entry_at(rows[0].row())

    def _on_opt_in_changed(self) -> None:
        rebuilt = ModelManager(
            models_dir=self._manager.models_dir,
            layout=self._manager.layout,
            allow_gpl_external_data=self._opt_gpl_check.isChecked(),
            allow_unstated_verify=self._opt_unstated_check.isChecked(),
            allow_insecure_schemes=self._manager.allow_insecure_schemes,
            include_builtin_catalog=True,
        )
        # Re-register custom entries permitted under the newly active tier policy
        for entry in self._custom_entries.values():
            with contextlib.suppress(LicenseComplianceError, ContractValidationError):
                rebuilt.register_model(entry, overwrite=True)

        self._manager = rebuilt
        self._catalog_model.set_manager(self._manager)
        self._refresh_notices_text()
        self._set_status(
            f"Updated Track-B policy: {self._catalog_model.rowCount()} permitted model(s) shown.",
            severity="info",
        )

    def _reconcile_status_after_error(
        self,
        entry: ModelCatalogEntry,
        *,
        was_installed_before: bool,
        prev_status: ModelStatusKind,
        verified_existing_disk_file: bool = False,
    ) -> None:
        """Set truthful row status from real disk state after a failed model operation."""
        dest = self._manager.models_dir / entry.filename
        if dest.is_file():
            if dest.stat().st_size == 0 or verified_existing_disk_file:
                self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.CORRUPTED)
            elif prev_status is ModelStatusKind.VERIFIED_OK:
                self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.VERIFIED_OK)
            else:
                self._catalog_model.mark_model_status(
                    entry.model_id, ModelStatusKind.INSTALLED_UNVERIFIED
                )
        elif was_installed_before:
            # Installed checkpoint was quarantined/removed due to corruption
            self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.CORRUPTED)
        else:
            # No checkpoint existed on disk before or after (e.g. missing download URL / bad temp)
            self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.NOT_INSTALLED)

    def install_selected_from_file(self, source_path: Path | None = None) -> bool:
        """Install & SHA-256-verify the selected model from a local checkpoint file."""
        entry = self.selected_entry()
        if entry is None:
            self._set_status(
                "Select a model row before installing from a local file.", severity="error"
            )
            return False

        chosen = source_path
        if chosen is None:
            if self._file_picker is not None:
                chosen = self._file_picker(entry)
            else:
                picked, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self,
                    f"Select local checkpoint for {entry.display_name}",
                    str(self._manager.models_dir),
                    "Model Weights (*.onnx *.ckpt *.pth *.bin *);;All Files (*)",
                )
                chosen = Path(picked) if picked else None

        if chosen is None:
            return False

        dest = self._manager.models_dir / entry.filename
        was_installed = dest.is_file()
        prev_status = self._catalog_model.status_for_model(entry.model_id)

        try:
            installed = self._manager.install_from_file(
                entry.model_id,
                chosen,
                overwrite=True,
                quarantine_corrupted=True,
            )
        except (MashupStudioError, KeyError, OSError) as err:
            self._reconcile_status_after_error(
                entry,
                was_installed_before=was_installed,
                prev_status=prev_status,
            )
            self._set_status(f"Install failed for {entry.model_id}: {err}", severity="error")
            return False

        self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.VERIFIED_OK)
        self._set_status(
            f"Installed and SHA-256 verified {entry.display_name} ({installed.size_bytes:,} B).",
            severity="ok",
        )
        return True

    def download_selected_model(self) -> bool:
        """Download/install the selected model using the configured or default downloader."""
        entry = self.selected_entry()
        if entry is None:
            self._set_status("Select a model row before downloading.", severity="error")
            return False

        dest = self._manager.models_dir / entry.filename
        was_installed = dest.is_file()
        prev_status = self._catalog_model.status_for_model(entry.model_id)

        try:
            installed = self._manager.download_model(
                entry.model_id,
                downloader=self._downloader,
                overwrite=True,
                quarantine_corrupted=True,
            )
        except (MashupStudioError, KeyError, OSError) as err:
            self._reconcile_status_after_error(
                entry,
                was_installed_before=was_installed,
                prev_status=prev_status,
            )
            self._set_status(f"Download failed for {entry.model_id}: {err}", severity="error")
            return False

        self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.VERIFIED_OK)
        self._set_status(
            f"Downloaded and SHA-256 verified {entry.display_name} ({installed.size_bytes:,} B).",
            severity="ok",
        )
        return True

    def verify_selected_model(self) -> bool:
        """Verify the selected installed checkpoint's SHA-256 digest cleanly."""
        entry = self.selected_entry()
        if entry is None:
            self._set_status("Select a model row before verifying.", severity="error")
            return False

        dest = self._manager.models_dir / entry.filename
        was_installed = dest.is_file()
        prev_status = self._catalog_model.status_for_model(entry.model_id)

        try:
            verified_path = self._manager.verify_installed(
                entry.model_id,
                remove_corrupted=False,
                quarantine_corrupted=True,
            )
        except (
            CacheIntegrityError,
            LicenseComplianceError,
            MashupStudioError,
            KeyError,
            OSError,
        ) as err:
            self._reconcile_status_after_error(
                entry,
                was_installed_before=was_installed,
                prev_status=prev_status,
                verified_existing_disk_file=was_installed,
            )
            self._set_status(f"Verification failed for {entry.model_id}: {err}", severity="error")
            return False

        self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.VERIFIED_OK)
        self._set_status(
            f"SHA-256 verified OK for {entry.display_name} ({verified_path.name}).",
            severity="ok",
        )
        return True

    def verify_all_installed_models(self) -> int:
        """Verify all installed permitted checkpoints and update per-row status badges."""
        results = self._manager.verify_all_installed(
            remove_corrupted=False,
            quarantine_corrupted=True,
        )
        self._catalog_model.apply_verification_results(results)
        if not results:
            self._set_status(
                "No permitted models are currently installed on disk.", severity="info"
            )
            return 0
        ok_count = sum(1 for res in results.values() if res.verified)
        bad_count = len(results) - ok_count
        if bad_count > 0:
            self._set_status(
                f"Audit complete: {ok_count} verified OK, {bad_count} corrupted/quarantined.",
                severity="error",
            )
        else:
            self._set_status(
                f"Audit complete: all {ok_count} installed checkpoint(s) SHA-256 verified OK.",
                severity="ok",
            )
        return ok_count


# ---------------------------------------------------------------------------
# 4b. Track-B Offline Mastering & DJ Export Dialog (`ExportMashupDialog`)
# ---------------------------------------------------------------------------

_EXPORT_FORMAT_EXTENSIONS: Final[dict[ExportAudioFormat, str]] = {
    ExportAudioFormat.WAV_24: ".wav",
    ExportAudioFormat.FLAC_24: ".flac",
    ExportAudioFormat.MP3_320_CBR: ".mp3",
    ExportAudioFormat.STEM_MP4: ".stem.mp4",
    ExportAudioFormat.STEM_M4A: ".stem.m4a",
}

_KNOWN_EXPORT_SUFFIXES: Final[tuple[str, ...]] = (
    ".stem.mp4",
    ".stem.m4a",
    ".wav",
    ".flac",
    ".mp3",
    ".mp4",
    ".m4a",
)

_EXPORT_FILE_FILTERS: Final[dict[ExportAudioFormat, str]] = {
    ExportAudioFormat.WAV_24: "24-bit WAV Audio (*.wav);;All Files (*)",
    ExportAudioFormat.FLAC_24: "24-bit FLAC Audio (*.flac);;All Files (*)",
    ExportAudioFormat.MP3_320_CBR: "320 kbps CBR MP3 Audio (*.mp3);;All Files (*)",
    ExportAudioFormat.STEM_MP4: "Native Instruments Stems (*.stem.mp4);;All Files (*)",
    ExportAudioFormat.STEM_M4A: "Native Instruments Stems (*.stem.m4a);;All Files (*)",
}


def _slugify_export_stem(title: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", title.strip()).strip("._-")
    return cleaned if cleaned else "mashup_export"


def _replace_export_extension(path_text: str, fmt: ExportAudioFormat, *, fallback_stem: str) -> str:
    target_ext = _EXPORT_FORMAT_EXTENSIONS[fmt]
    raw = path_text.strip()
    if not raw:
        return str(Path.cwd() / f"{fallback_stem}{target_ext}")

    p = Path(raw)
    name = p.name
    lower_name = name.lower()
    stem = name
    for suffix in _KNOWN_EXPORT_SUFFIXES:
        if lower_name.endswith(suffix):
            stem = name[: -len(suffix)]
            break
    if not stem or stem in (".", ".."):
        stem = fallback_stem
    return str(p.with_name(f"{stem}{target_ext}"))


def _decode_combo_enum[E: Enum](
    combo: QtWidgets.QComboBox,
    enum_cls: type[E],
    field_name: str,
) -> E:
    """Decode QComboBox itemData into ``enum_cls``, raising on unexpected or invalid values."""
    data = combo.currentData()
    if isinstance(data, enum_cls):
        return data
    if isinstance(data, str):
        try:
            return enum_cls(data)
        except ValueError as err:
            raise ContractValidationError(f"Invalid {field_name} combo value: {data!r}.") from err
    raise ContractValidationError(
        f"Unexpected {field_name} combo data: {data!r} (expected {enum_cls.__name__})."
    )


def _to_stereo_export_f32(audio: NDArray[np.float32], *, label: str) -> NDArray[np.float32]:
    """Normalize a 1D or 2D floating-point buffer into contiguous stereo float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        if arr.size == 0:
            raise AudioProcessingError(f"Audio buffer for {label!r} is empty.")
        stereo = np.stack((arr, arr), axis=1)
    elif arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] not in (1, 2):
            raise AudioProcessingError(
                f"Audio buffer for {label!r} must have shape (frames, 1|2), got {arr.shape}."
            )
        stereo = np.repeat(arr, 2, axis=1) if arr.shape[1] == 1 else arr
    else:
        raise AudioProcessingError(
            f"Audio buffer for {label!r} must be 1D or 2D, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(stereo)):
        raise AudioProcessingError(f"Audio buffer for {label!r} contains NaN or infinite samples.")
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _ni_stem_group_for_kind(stem_kind: StemKind) -> StemKind:
    """Map any timeline :class:`StemKind` into one of the 4 Native Instruments stem groups."""
    if stem_kind is StemKind.DRUMS:
        return StemKind.DRUMS
    if stem_kind is StemKind.BASS:
        return StemKind.BASS
    if stem_kind in VOCAL_STEM_KINDS:
        return StemKind.VOCALS
    return StemKind.OTHER


class ExportMashupDialog(QtWidgets.QDialog):
    """Dark-studio dialog for Track-B loudness mastering, DJ audio export, & Rekordbox XML."""

    export_completed = QtCore.Signal(object)  # ExportResult

    def __init__(
        self,
        manifest: MashupProjectManifest,
        *,
        default_output_dir: Path | None = None,
        audio_provider: Callable[
            [MashupProjectManifest],
            NDArray[np.float32]
            | tuple[NDArray[np.float32], Mapping[StemKind, NDArray[np.float32]] | None],
        ]
        | None = None,
        masterer: LoudnessMasterer | None = None,
        stem_muxer: StemContainerMuxer | None = None,
        export_runner: Callable[..., ExportResult] | None = None,
        file_picker: Callable[[Path, ExportAudioFormat], Path | None] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Mashup — Mastering & DJ Ecosystem (Track B)")
        self.resize(680, 650)
        self.setStyleSheet(STUDIO_DARK_QSS)

        self._manifest = manifest
        self._audio_provider = audio_provider
        self._masterer = masterer
        self._stem_muxer = stem_muxer
        self._export_runner = export_runner if export_runner is not None else export_mashup
        self._file_picker = file_picker
        self._last_result: ExportResult | None = None
        self._syncing = False
        self._fallback_stem = _slugify_export_stem(manifest.title)

        base_dir = default_output_dir if default_output_dir is not None else Path.cwd()
        default_path = base_dir / f"{self._fallback_stem}.wav"

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # -- 1. Output & Format Card --
        fmt_card = QtWidgets.QFrame(self)
        fmt_card.setObjectName("SectionCard")
        fmt_lay = QtWidgets.QGridLayout(fmt_card)
        fmt_lay.setContentsMargins(12, 10, 12, 10)
        fmt_lay.setHorizontalSpacing(10)
        fmt_lay.setVerticalSpacing(8)

        fmt_title = QtWidgets.QLabel("OUTPUT & FORMAT", fmt_card)
        fmt_title.setObjectName("SectionTitle")
        fmt_lay.addWidget(fmt_title, 0, 0, 1, 4)

        fmt_lay.addWidget(QtWidgets.QLabel("Output Path:", fmt_card), 1, 0)
        self._output_path_edit = QtWidgets.QLineEdit(str(default_path), fmt_card)
        self._output_path_edit.setPlaceholderText("Select output file destination...")
        fmt_lay.addWidget(self._output_path_edit, 1, 1, 1, 2)

        self._browse_btn = QtWidgets.QPushButton("Browse...", fmt_card)
        _no_focus(self._browse_btn)
        fmt_lay.addWidget(self._browse_btn, 1, 3)

        fmt_lay.addWidget(QtWidgets.QLabel("Audio Format:", fmt_card), 2, 0)
        self._format_combo = QtWidgets.QComboBox(fmt_card)
        self._format_combo.addItem("24-bit WAV (PCM_24 + RIFF/ID3)", ExportAudioFormat.WAV_24)
        self._format_combo.addItem("24-bit FLAC (Lossless + Vorbis)", ExportAudioFormat.FLAC_24)
        self._format_combo.addItem("320 kbps CBR MP3 (LAME + ID3)", ExportAudioFormat.MP3_320_CBR)
        self._format_combo.addItem(
            "Native Instruments Stems (.stem.mp4)", ExportAudioFormat.STEM_MP4
        )
        self._format_combo.addItem(
            "Native Instruments Stems (.stem.m4a)", ExportAudioFormat.STEM_M4A
        )
        fmt_lay.addWidget(self._format_combo, 2, 1, 1, 3)

        fmt_lay.addWidget(QtWidgets.QLabel("Stem Codec:", fmt_card), 3, 0)
        self._stem_codec_combo = QtWidgets.QComboBox(fmt_card)
        self._stem_codec_combo.addItem("ALAC (Lossless)", StemMuxCodec.ALAC)
        self._stem_codec_combo.addItem("AAC (Lossy)", StemMuxCodec.AAC)
        fmt_lay.addWidget(self._stem_codec_combo, 3, 1)

        aac_lbl = QtWidgets.QLabel("AAC Bitrate:", fmt_card)
        fmt_lay.addWidget(aac_lbl, 3, 2)
        self._aac_bitrate_spin = QtWidgets.QSpinBox(fmt_card)
        self._aac_bitrate_spin.setRange(96, 512)
        self._aac_bitrate_spin.setSingleStep(32)
        self._aac_bitrate_spin.setValue(256)
        self._aac_bitrate_spin.setSuffix(" kbps")
        fmt_lay.addWidget(self._aac_bitrate_spin, 3, 3)

        fmt_lay.addWidget(QtWidgets.QLabel("ID3 Tag Version:", fmt_card), 4, 0)
        self._id3_version_combo = QtWidgets.QComboBox(fmt_card)
        self._id3_version_combo.addItem("ID3v2.3 (Legacy Pioneer CDJ / UTF-16)", Id3Version.ID3V2_3)
        self._id3_version_combo.addItem("ID3v2.4 (Modern UTF-8)", Id3Version.ID3V2_4)
        fmt_lay.addWidget(self._id3_version_combo, 4, 1)

        fmt_lay.addWidget(QtWidgets.QLabel("Key Notation:", fmt_card), 4, 2)
        self._key_notation_combo = QtWidgets.QComboBox(fmt_card)
        self._key_notation_combo.addItem("Camelot", KeyTagNotation.CAMELOT)
        self._key_notation_combo.addItem("Standard", KeyTagNotation.STANDARD)
        self._key_notation_combo.addItem("Open Key", KeyTagNotation.OPEN_KEY)
        fmt_lay.addWidget(self._key_notation_combo, 4, 3)
        fmt_lay.setColumnStretch(1, 2)
        fmt_lay.setColumnStretch(3, 1)
        root.addWidget(fmt_card)

        # -- 2. Track Metadata Card --
        meta_card = QtWidgets.QFrame(self)
        meta_card.setObjectName("SectionCard")
        meta_lay = QtWidgets.QGridLayout(meta_card)
        meta_lay.setContentsMargins(12, 10, 12, 10)
        meta_lay.setHorizontalSpacing(10)
        meta_lay.setVerticalSpacing(8)

        meta_title = QtWidgets.QLabel("TRACK METADATA & HARMONIC TAGS", meta_card)
        meta_title.setObjectName("SectionTitle")
        meta_lay.addWidget(meta_title, 0, 0, 1, 4)

        meta_lay.addWidget(QtWidgets.QLabel("Title:", meta_card), 1, 0)
        self._title_edit = QtWidgets.QLineEdit(manifest.title, meta_card)
        meta_lay.addWidget(self._title_edit, 1, 1, 1, 3)

        meta_lay.addWidget(QtWidgets.QLabel("Artist:", meta_card), 2, 0)
        self._artist_edit = QtWidgets.QLineEdit("", meta_card)
        self._artist_edit.setPlaceholderText("e.g. DJ Name (Track A vs Track B)")
        meta_lay.addWidget(self._artist_edit, 2, 1)

        meta_lay.addWidget(QtWidgets.QLabel("Album:", meta_card), 2, 2)
        self._album_edit = QtWidgets.QLineEdit("", meta_card)
        self._album_edit.setPlaceholderText("Optional mashup pack / set")
        meta_lay.addWidget(self._album_edit, 2, 3)

        meta_lay.addWidget(QtWidgets.QLabel("Master BPM:", meta_card), 3, 0)
        self._bpm_spin = QtWidgets.QDoubleSpinBox(meta_card)
        self._bpm_spin.setRange(MIN_BPM, MAX_BPM)
        self._bpm_spin.setDecimals(2)
        self._bpm_spin.setSingleStep(0.5)
        self._bpm_spin.setValue(float(manifest.master_bpm))
        self._bpm_spin.setSuffix(" BPM")
        meta_lay.addWidget(self._bpm_spin, 3, 1)

        meta_lay.addWidget(QtWidgets.QLabel("Harmonic Key:", meta_card), 3, 2)
        self._key_readout_label = QtWidgets.QLabel("", meta_card)
        self._key_readout_label.setObjectName("DbReadout")
        meta_lay.addWidget(self._key_readout_label, 3, 3)

        meta_lay.addWidget(QtWidgets.QLabel("Comment:", meta_card), 4, 0)
        self._comment_edit = QtWidgets.QLineEdit("", meta_card)
        self._comment_edit.setPlaceholderText("Optional club notes or phrase cues summary")
        meta_lay.addWidget(self._comment_edit, 4, 1, 1, 3)
        meta_lay.setColumnStretch(1, 1)
        meta_lay.setColumnStretch(3, 1)
        root.addWidget(meta_card)

        # -- 3. ITU-R BS.1770-4 Loudness Mastering Card --
        master_card = QtWidgets.QFrame(self)
        master_card.setObjectName("SectionCard")
        master_lay = QtWidgets.QGridLayout(master_card)
        master_lay.setContentsMargins(12, 10, 12, 10)
        master_lay.setHorizontalSpacing(10)
        master_lay.setVerticalSpacing(8)

        master_title = QtWidgets.QLabel("ITU-R BS.1770-4 LOUDNESS MASTERING", master_card)
        master_title.setObjectName("SectionTitle")
        master_lay.addWidget(master_title, 0, 0, 1, 4)

        self._mastering_enabled_check = QtWidgets.QCheckBox(
            "Enable Two-Pass Linear Loudness Normalization && Lookahead True-Peak Limiter",
            master_card,
        )
        self._mastering_enabled_check.setChecked(True)
        master_lay.addWidget(self._mastering_enabled_check, 1, 0, 1, 4)

        master_lay.addWidget(QtWidgets.QLabel("Loudness Preset:", master_card), 2, 0)
        self._mastering_preset_combo = QtWidgets.QComboBox(master_card)
        self._mastering_preset_combo.addItem(
            "Streaming -14 LUFS", MasteringPreset.STREAMING_14_LUFS
        )
        self._mastering_preset_combo.addItem("Club DJ -11 LUFS", MasteringPreset.CLUB_DJ_11_LUFS)
        self._mastering_preset_combo.addItem("Loud Club -9 LUFS", MasteringPreset.LOUD_CLUB_9_LUFS)
        self._mastering_preset_combo.addItem("Custom", MasteringPreset.CUSTOM)
        master_lay.addWidget(self._mastering_preset_combo, 2, 1, 1, 3)

        master_lay.addWidget(QtWidgets.QLabel("Target Loudness:", master_card), 3, 0)
        self._target_lufs_spin = QtWidgets.QDoubleSpinBox(master_card)
        self._target_lufs_spin.setRange(-30.0, -3.0)
        self._target_lufs_spin.setDecimals(1)
        self._target_lufs_spin.setSingleStep(0.5)
        self._target_lufs_spin.setValue(DEFAULT_EXPORT_TARGET_LUFS)
        self._target_lufs_spin.setSuffix(" LUFS")
        master_lay.addWidget(self._target_lufs_spin, 3, 1)

        master_lay.addWidget(QtWidgets.QLabel("True-Peak Ceiling:", master_card), 3, 2)
        self._true_peak_spin = QtWidgets.QDoubleSpinBox(master_card)
        self._true_peak_spin.setRange(-6.0, 0.0)
        self._true_peak_spin.setDecimals(1)
        self._true_peak_spin.setSingleStep(0.1)
        self._true_peak_spin.setValue(DEFAULT_TRUE_PEAK_CEILING_DBTP)
        self._true_peak_spin.setSuffix(" dBTP")
        master_lay.addWidget(self._true_peak_spin, 3, 3)
        master_lay.setColumnStretch(1, 1)
        master_lay.setColumnStretch(3, 1)
        root.addWidget(master_card)

        # -- 4. DJ Ecosystem Sidecar Card --
        dj_card = QtWidgets.QFrame(self)
        dj_card.setObjectName("SectionCard")
        dj_lay = QtWidgets.QVBoxLayout(dj_card)
        dj_lay.setContentsMargins(12, 8, 12, 8)
        dj_lay.setSpacing(4)

        dj_title = QtWidgets.QLabel("DJ ECOSYSTEM SIDECAR", dj_card)
        dj_title.setObjectName("SectionTitle")
        dj_lay.addWidget(dj_title)

        self._rekordbox_xml_check = QtWidgets.QCheckBox(
            "Export Rekordbox XML Sidecar (TEMPO beatgrid && phrase hot-cues via pyrekordbox)",
            dj_card,
        )
        self._rekordbox_xml_check.setChecked(False)
        dj_lay.addWidget(self._rekordbox_xml_check)
        root.addWidget(dj_card)

        # -- 5. Status & Telemetry Banner --
        self._status_banner = QtWidgets.QFrame(self)
        self._status_banner.setObjectName("ExportStatusBanner")
        self._status_banner.setProperty("severity", "info")
        sb_lay = QtWidgets.QHBoxLayout(self._status_banner)
        sb_lay.setContentsMargins(10, 7, 10, 7)
        self._status_label = QtWidgets.QLabel(
            f"Ready to export at {manifest.sample_rate_hz:,} Hz (Licensing Track B, zero mutagen).",
            self._status_banner,
        )
        self._status_label.setWordWrap(True)
        sb_lay.addWidget(self._status_label)
        root.addWidget(self._status_banner)

        # -- 6. Footer Buttons --
        footer = QtWidgets.QHBoxLayout()
        footer.addStretch(1)
        self._close_btn = QtWidgets.QPushButton("Close", self)
        _no_focus(self._close_btn)
        footer.addWidget(self._close_btn)

        self._export_btn = QtWidgets.QPushButton("Export Mashup", self)
        self._export_btn.setObjectName("PrimaryButton")
        _no_focus(self._export_btn)
        footer.addWidget(self._export_btn)
        root.addLayout(footer)

        # Wire signals
        self._browse_btn.clicked.connect(self._on_browse_clicked)
        self._format_combo.currentIndexChanged.connect(self._on_format_changed)
        self._stem_codec_combo.currentIndexChanged.connect(self._update_format_dependent_controls)
        self._key_notation_combo.currentIndexChanged.connect(self._refresh_key_readout)
        self._mastering_enabled_check.toggled.connect(self._update_mastering_controls)
        self._mastering_preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        self._target_lufs_spin.valueChanged.connect(self._on_target_lufs_edited)
        self._export_btn.clicked.connect(self.run_export)
        self._close_btn.clicked.connect(self.reject)

        self._refresh_key_readout()
        self._update_format_dependent_controls()
        self._update_mastering_controls()

    # -- Public Properties --

    @property
    def output_path_edit(self) -> QtWidgets.QLineEdit:
        return self._output_path_edit

    @property
    def browse_button(self) -> QtWidgets.QPushButton:
        return self._browse_btn

    @property
    def format_combo(self) -> QtWidgets.QComboBox:
        return self._format_combo

    @property
    def stem_codec_combo(self) -> QtWidgets.QComboBox:
        return self._stem_codec_combo

    @property
    def aac_bitrate_spin(self) -> QtWidgets.QSpinBox:
        return self._aac_bitrate_spin

    @property
    def id3_version_combo(self) -> QtWidgets.QComboBox:
        return self._id3_version_combo

    @property
    def key_notation_combo(self) -> QtWidgets.QComboBox:
        return self._key_notation_combo

    @property
    def title_edit(self) -> QtWidgets.QLineEdit:
        return self._title_edit

    @property
    def artist_edit(self) -> QtWidgets.QLineEdit:
        return self._artist_edit

    @property
    def album_edit(self) -> QtWidgets.QLineEdit:
        return self._album_edit

    @property
    def comment_edit(self) -> QtWidgets.QLineEdit:
        return self._comment_edit

    @property
    def bpm_spin(self) -> QtWidgets.QDoubleSpinBox:
        return self._bpm_spin

    @property
    def key_readout_label(self) -> QtWidgets.QLabel:
        return self._key_readout_label

    @property
    def mastering_enabled_check(self) -> QtWidgets.QCheckBox:
        return self._mastering_enabled_check

    @property
    def mastering_preset_combo(self) -> QtWidgets.QComboBox:
        return self._mastering_preset_combo

    @property
    def target_lufs_spin(self) -> QtWidgets.QDoubleSpinBox:
        return self._target_lufs_spin

    @property
    def true_peak_spin(self) -> QtWidgets.QDoubleSpinBox:
        return self._true_peak_spin

    @property
    def rekordbox_xml_check(self) -> QtWidgets.QCheckBox:
        return self._rekordbox_xml_check

    @property
    def export_button(self) -> QtWidgets.QPushButton:
        return self._export_btn

    @property
    def close_button(self) -> QtWidgets.QPushButton:
        return self._close_btn

    @property
    def status_label(self) -> QtWidgets.QLabel:
        return self._status_label

    @property
    def last_result(self) -> ExportResult | None:
        return self._last_result

    # -- Current Enum Accessors (handle PySide6 QVariant unpacking StrEnum as str) --

    def selected_format(self) -> ExportAudioFormat:
        return _decode_combo_enum(self._format_combo, ExportAudioFormat, "audio_format")

    def selected_stem_codec(self) -> StemMuxCodec:
        return _decode_combo_enum(self._stem_codec_combo, StemMuxCodec, "stem_codec")

    def selected_id3_version(self) -> Id3Version:
        return _decode_combo_enum(self._id3_version_combo, Id3Version, "id3_version")

    def selected_key_notation(self) -> KeyTagNotation:
        return _decode_combo_enum(self._key_notation_combo, KeyTagNotation, "key_notation")

    def selected_mastering_preset(self) -> MasteringPreset:
        return _decode_combo_enum(self._mastering_preset_combo, MasteringPreset, "mastering_preset")

    def set_selected_format(self, fmt: ExportAudioFormat) -> None:
        for idx in range(self._format_combo.count()):
            val = self._format_combo.itemData(idx)
            if val in (fmt, fmt.value):
                self._format_combo.setCurrentIndex(idx)
                return

    def set_selected_id3_version(self, version: Id3Version) -> None:
        for idx in range(self._id3_version_combo.count()):
            val = self._id3_version_combo.itemData(idx)
            if val in (version, version.value):
                self._id3_version_combo.setCurrentIndex(idx)
                return

    def set_selected_mastering_preset(self, preset: MasteringPreset) -> None:
        for idx in range(self._mastering_preset_combo.count()):
            val = self._mastering_preset_combo.itemData(idx)
            if val in (preset, preset.value):
                self._mastering_preset_combo.setCurrentIndex(idx)
                return

    # -- Status Banner & Reactive UI Updates --

    def _set_status(self, message: str, *, severity: str = "info") -> None:
        self._status_label.setText(message)
        self._status_banner.setProperty("severity", severity)
        style = self._status_banner.style()
        if style is not None:
            style.unpolish(self._status_banner)
            style.polish(self._status_banner)

    def _refresh_key_readout(self) -> None:
        ckey = self._manifest.master_key
        if ckey is None:
            self._key_readout_label.setText("Unassigned")
            return
        meta = ExportMetadata(
            title=self._title_edit.text().strip() or self._manifest.title,
            camelot_key=ckey,
            key_notation=self.selected_key_notation(),
        )
        primary = meta.formatted_key() or ckey.code
        self._key_readout_label.setText(f"{primary}  ({ckey.canonical_name} / {ckey.open_key})")

    def _update_format_dependent_controls(self) -> None:
        fmt = self.selected_format()
        is_stem = fmt in (ExportAudioFormat.STEM_MP4, ExportAudioFormat.STEM_M4A)
        uses_id3 = fmt in (ExportAudioFormat.MP3_320_CBR, ExportAudioFormat.WAV_24)
        self._stem_codec_combo.setEnabled(is_stem)
        self._aac_bitrate_spin.setEnabled(
            is_stem and self.selected_stem_codec() is StemMuxCodec.AAC
        )
        self._id3_version_combo.setEnabled(uses_id3)

    def _on_format_changed(self) -> None:
        fmt = self.selected_format()
        updated_path = _replace_export_extension(
            self._output_path_edit.text(),
            fmt,
            fallback_stem=self._fallback_stem,
        )
        self._output_path_edit.setText(updated_path)
        self._update_format_dependent_controls()

    def _update_mastering_controls(self) -> None:
        enabled = self._mastering_enabled_check.isChecked()
        self._mastering_preset_combo.setEnabled(enabled)
        self._target_lufs_spin.setEnabled(enabled)
        self._true_peak_spin.setEnabled(enabled)

    def _on_preset_changed(self) -> None:
        if self._syncing:
            return
        preset = self.selected_mastering_preset()
        target = preset.target_lufs
        if target is not None:
            self._syncing = True
            try:
                self._target_lufs_spin.setValue(float(target))
            finally:
                self._syncing = False

    def _on_target_lufs_edited(self, value: float) -> None:
        if self._syncing:
            return
        preset = self.selected_mastering_preset()
        preset_target = preset.target_lufs
        if preset_target is not None and not math.isclose(value, preset_target, abs_tol=1e-3):
            self._syncing = True
            try:
                self.set_selected_mastering_preset(MasteringPreset.CUSTOM)
            finally:
                self._syncing = False

    def _on_browse_clicked(self) -> None:
        fmt = self.selected_format()
        current_path = Path(self._output_path_edit.text().strip() or f"{self._fallback_stem}.wav")
        if self._file_picker is not None:
            chosen = self._file_picker(current_path, fmt)
        else:
            picked, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Select Mashup Export Destination",
                str(current_path),
                _EXPORT_FILE_FILTERS[fmt],
            )
            chosen = Path(picked) if picked else None

        if chosen is not None:
            normalized = _replace_export_extension(
                str(chosen),
                fmt,
                fallback_stem=self._fallback_stem,
            )
            self._output_path_edit.setText(normalized)

    # -- Request Construction & Export Execution --

    def build_export_request(self) -> ExportRequest:
        """Build a validated frozen :class:`ExportRequest` from current dialog controls."""
        fmt = self.selected_format()
        raw_path = self._output_path_edit.text().strip()
        if not raw_path:
            raise ContractValidationError("Output path must not be empty.")
        output_path = Path(raw_path)

        metadata = ExportMetadata(
            title=self._title_edit.text().strip(),
            artist=self._artist_edit.text().strip(),
            album=self._album_edit.text().strip(),
            bpm=float(self._bpm_spin.value()),
            camelot_key=self._manifest.master_key,
            key_notation=self.selected_key_notation(),
            comment=self._comment_edit.text().strip(),
            id3_version=self.selected_id3_version(),
        )

        mastering: MasteringConfig | None = None
        if self._mastering_enabled_check.isChecked():
            mastering = MasteringConfig(
                target_lufs=float(self._target_lufs_spin.value()),
                true_peak_ceiling_dbtp=float(self._true_peak_spin.value()),
                preset=self.selected_mastering_preset(),
            )

        return ExportRequest(
            output_path=output_path,
            audio_format=fmt,
            metadata=metadata,
            sample_rate_hz=self._manifest.sample_rate_hz,
            mastering=mastering,
            stem_codec=self.selected_stem_codec(),
            aac_bitrate_kbps=int(self._aac_bitrate_spin.value()),
            export_rekordbox_xml=self._rekordbox_xml_check.isChecked(),
        )

    def run_export(self) -> ExportResult | None:
        """Execute export via injected runner/providers and update inline telemetry banner."""
        try:
            request = self.build_export_request()
        except MashupStudioError as err:
            self._set_status(f"Invalid export settings: {err}", severity="error")
            return None

        if self._audio_provider is None:
            self._set_status(
                "No rendered mashup audio buffer attached; supply an audio_provider to export.",
                severity="error",
            )
            return None

        try:
            provided = self._audio_provider(self._manifest)
            if isinstance(provided, tuple) and len(provided) == 2:
                master_audio, stems = provided
            else:
                master_audio = provided
                stems = None

            result = self._export_runner(
                master_audio,
                request,
                manifest=self._manifest,
                stems=stems,
                masterer=self._masterer,
                stem_muxer=self._stem_muxer,
            )
        except (MashupStudioError, OSError, ValueError) as err:
            self._set_status(f"Export failed: {err}", severity="error")
            return None

        self._last_result = result
        parts = [
            f"Exported {result.output_path.name}",
            f"({result.audio_format.value}, {result.duration_seconds:.2f}s @ "
            f"{result.sample_rate_hz:,} Hz)",
        ]
        if result.mastering_report is not None:
            out_m = result.mastering_report.output_measurement
            parts.append(
                f"| Loudness: {out_m.integrated_lufs:.1f} LUFS, TP: {out_m.true_peak_dbtp:.2f} dBTP"
            )
        if result.rekordbox_xml_path is not None:
            parts.append(f"| Rekordbox XML: {result.rekordbox_xml_path.name}")
        self._set_status(" ".join(parts), severity="ok")
        self.export_completed.emit(result)
        return result


# ---------------------------------------------------------------------------
# 5. Timeline Event Filter (DnD + Space Pan vs Play/Pause Arbitration)
# ---------------------------------------------------------------------------


class _TimelineEventFilter(QtCore.QObject):
    """Installs drag-and-drop and Space pan/play arbitration on ``WaveformTimelineWidget``."""

    library_drop_received = QtCore.Signal(object, float)  # (tuple[dict, ...], drop_x_px)
    file_drop_received = QtCore.Signal(object, float)  # (tuple[Path, ...], drop_x_px)
    space_play_pause_triggered = QtCore.Signal()

    def __init__(
        self,
        timeline_widget: WaveformTimelineWidget,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._timeline = timeline_widget
        self._space_down = False
        self._space_panned = False

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if watched is not self._timeline:
            return False
        etype = event.type()

        # 1. Space pan-vs-play/pause arbitration:
        # Let WaveformTimelineWidget receive Key_Space for Space+LeftDrag pan;
        # toggle Play/Pause on release ONLY if no pan occurred!
        if etype == QtCore.QEvent.Type.KeyPress and isinstance(event, QtGui.QKeyEvent):
            if event.key() == QtCore.Qt.Key.Key_Space and not event.isAutoRepeat():
                self._space_down = True
                self._space_panned = False
            return False

        if etype == QtCore.QEvent.Type.MouseButtonPress and self._space_down:
            self._space_panned = True
            return False

        if (
            etype == QtCore.QEvent.Type.MouseMove
            and self._space_down
            and self._timeline.state.interaction_mode is TimelineInteractionMode.PANNING
        ):
            self._space_panned = True
            return False

        if etype == QtCore.QEvent.Type.KeyRelease and isinstance(event, QtGui.QKeyEvent):
            if event.key() == QtCore.Qt.Key.Key_Space and not event.isAutoRepeat():
                was_down = self._space_down
                was_panned = self._space_panned
                self._space_down = False
                self._space_panned = False
                if was_down and not was_panned:
                    self.space_play_pause_triggered.emit()
            return False

        # 2. Drag-and-drop from TrackLibraryDock or OS file manager
        if etype in (QtCore.QEvent.Type.DragEnter, QtCore.QEvent.Type.DragMove):
            if isinstance(event, (QtGui.QDragEnterEvent, QtGui.QDragMoveEvent)):
                mime = event.mimeData()
                if self._can_accept_mime(mime):
                    event.acceptProposedAction()
                    return True
            return False

        if etype == QtCore.QEvent.Type.Drop and isinstance(event, QtGui.QDropEvent):
            mime = event.mimeData()
            drop_x = float(event.position().x())
            if mime.hasFormat(TRACK_MIME_TYPE):
                raw_bytes = bytes(mime.data(TRACK_MIME_TYPE).data())
                items = decode_track_mime_payload(raw_bytes)
                if items:
                    self.library_drop_received.emit(items, drop_x)
                    event.acceptProposedAction()
                    return True
            if mime.hasUrls():
                paths = tuple(
                    Path(u.toLocalFile())
                    for u in mime.urls()
                    if u.isLocalFile() and u.toLocalFile()
                )
                valid_paths = tuple(
                    p
                    for p in paths
                    if p.suffix.lower() in SUPPORTED_AUDIO_DROP_EXTENSIONS
                    or p.suffix.lower() == PROJECT_FILE_EXTENSION
                )
                if valid_paths:
                    self.file_drop_received.emit(valid_paths, drop_x)
                    event.acceptProposedAction()
                    return True
            return False

        return False

    @staticmethod
    def _can_accept_mime(mime: QtCore.QMimeData) -> bool:
        if mime.hasFormat(TRACK_MIME_TYPE):
            return True
        if mime.hasUrls():
            for url in mime.urls():
                if not url.isLocalFile():
                    continue
                suffix = Path(url.toLocalFile()).suffix.lower()
                if suffix in SUPPORTED_AUDIO_DROP_EXTENSIONS or suffix == PROJECT_FILE_EXTENSION:
                    return True
        return False


# ---------------------------------------------------------------------------
# 6. Central Timeline Workspace (`TimelineWorkspaceWidget`)
# ---------------------------------------------------------------------------


class TimelineWorkspaceWidget(QtWidgets.QWidget):
    """Central toolbar + WebGPU :class:`WaveformTimelineWidget` workspace."""

    grid_multiplier_requested = QtCore.Signal(object)  # GridMultiplier
    bpm_preset_requested = QtCore.Signal(object)  # BpmRangePreset
    beatgrid_slip_requested = QtCore.Signal(int)  # delta_frames (or 0 to reset)
    beatgrid_slip_reset_requested = QtCore.Signal()
    lane_mode_requested = QtCore.Signal(object)  # LaneDisplayMode

    def __init__(
        self,
        timeline_widget: WaveformTimelineWidget,
        *,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._timeline = timeline_widget
        self._syncing = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Compact Top Timeline Toolbar (2 tidy rows if narrow, or 1 clean horizontal strip)
        toolbar = QtWidgets.QFrame(self)
        toolbar.setObjectName("TimelineToolbar")
        tb_outer = QtWidgets.QVBoxLayout(toolbar)
        tb_outer.setContentsMargins(8, 5, 8, 5)
        tb_outer.setSpacing(4)

        row1 = QtWidgets.QHBoxLayout()
        row1.setSpacing(6)

        self._playhead_lcd = QtWidgets.QLabel("Bar 001:1 | 00:00.000", toolbar)
        self._playhead_lcd.setObjectName("PlayheadLcd")
        self._playhead_lcd.setMinimumWidth(190)
        row1.addWidget(self._playhead_lcd)

        # Zoom controls
        self._zoom_out_btn = QtWidgets.QPushButton("-", toolbar)
        self._zoom_out_btn.setFixedWidth(28)
        self._zoom_out_btn.setToolTip("Zoom Out (-)")
        _no_focus(self._zoom_out_btn)
        row1.addWidget(self._zoom_out_btn)

        self._zoom_in_btn = QtWidgets.QPushButton("+", toolbar)
        self._zoom_in_btn.setFixedWidth(28)
        self._zoom_in_btn.setToolTip("Zoom In (+)")
        _no_focus(self._zoom_in_btn)
        row1.addWidget(self._zoom_in_btn)

        self._zoom_fit_btn = QtWidgets.QPushButton("Fit", toolbar)
        self._zoom_fit_btn.setToolTip("Zoom to Fit Project")
        _no_focus(self._zoom_fit_btn)
        row1.addWidget(self._zoom_fit_btn)

        # Phrase Snap selector + Alt hint
        snap_lbl = QtWidgets.QLabel("Snap:", toolbar)
        snap_lbl.setObjectName("MutedLabel")
        row1.addWidget(snap_lbl)

        self._snap_combo = QtWidgets.QComboBox(toolbar)
        self._snap_combo.addItem("Off", 0)
        self._snap_combo.addItem("4 Bars", 4)
        self._snap_combo.addItem("8 Bars", 8)
        self._snap_combo.addItem("16 Bars", 16)
        self._snap_combo.setCurrentIndex(2)  # 8 Bars default
        self._snap_combo.setToolTip("Phrase-quantized magnetic snap (Hold Alt to fine-nudge)")
        row1.addWidget(self._snap_combo)

        alt_hint = QtWidgets.QLabel("Alt: fine nudge", toolbar)
        alt_hint.setObjectName("MutedLabel")
        row1.addWidget(alt_hint)

        # Lane display mode selector
        lane_lbl = QtWidgets.QLabel("Lanes:", toolbar)
        lane_lbl.setObjectName("MutedLabel")
        row1.addWidget(lane_lbl)

        self._lane_mode_combo = QtWidgets.QComboBox(toolbar)
        self._lane_mode_combo.addItem("Collapsed", LaneDisplayMode.COLLAPSED)
        self._lane_mode_combo.addItem("4-Stem Stacked", LaneDisplayMode.EXPANDED_STACKED)
        self._lane_mode_combo.addItem("Overlaid", LaneDisplayMode.OVERLAID)
        self._lane_mode_combo.setToolTip("Stem lane display mode for active track")
        row1.addWidget(self._lane_mode_combo)

        row1.addStretch(1)

        # Undo / Redo buttons
        self._undo_btn = QtWidgets.QPushButton("Undo", toolbar)
        self._undo_btn.setToolTip("Undo (Ctrl+Z)")
        self._undo_btn.setEnabled(False)
        _no_focus(self._undo_btn)
        row1.addWidget(self._undo_btn)

        self._redo_btn = QtWidgets.QPushButton("Redo", toolbar)
        self._redo_btn.setToolTip("Redo (Ctrl+Y)")
        self._redo_btn.setEnabled(False)
        _no_focus(self._redo_btn)
        row1.addWidget(self._redo_btn)
        tb_outer.addLayout(row1)

        # Row 2: Beatgrid Multipliers, BPM Range Preset, & Beatgrid Slip Controls
        row2 = QtWidgets.QHBoxLayout()
        row2.setSpacing(6)

        bg_lbl = QtWidgets.QLabel("Beatgrid:", toolbar)
        bg_lbl.setObjectName("MutedLabel")
        row2.addWidget(bg_lbl)

        self._grid_x2_btn = QtWidgets.QPushButton("\u00d72", toolbar)
        self._grid_x2_btn.setFixedWidth(36)
        self._grid_x2_btn.setToolTip("Double beatgrid tempo (x2)")
        _no_focus(self._grid_x2_btn)
        row2.addWidget(self._grid_x2_btn)

        self._grid_half_btn = QtWidgets.QPushButton("\u00f72", toolbar)
        self._grid_half_btn.setFixedWidth(36)
        self._grid_half_btn.setToolTip("Halve beatgrid tempo (/2)")
        _no_focus(self._grid_half_btn)
        row2.addWidget(self._grid_half_btn)

        self._grid_two_thirds_btn = QtWidgets.QPushButton("\u00f73\u00d72", toolbar)
        self._grid_two_thirds_btn.setMinimumWidth(56)
        self._grid_two_thirds_btn.setToolTip("Triplet-to-duple beatgrid multiplier (/3x2)")
        _no_focus(self._grid_two_thirds_btn)
        row2.addWidget(self._grid_two_thirds_btn)

        preset_lbl = QtWidgets.QLabel("Range:", toolbar)
        preset_lbl.setObjectName("MutedLabel")
        row2.addWidget(preset_lbl)

        self._bpm_preset_combo = QtWidgets.QComboBox(toolbar)
        self._bpm_preset_combo.addItem("70-140 BPM", BpmRangePreset.BPM_70_140)
        self._bpm_preset_combo.addItem("90-180 BPM", BpmRangePreset.BPM_90_180)
        row2.addWidget(self._bpm_preset_combo)

        slip_lbl = QtWidgets.QLabel("Slip:", toolbar)
        slip_lbl.setObjectName("MutedLabel")
        row2.addWidget(slip_lbl)

        self._slip_left_btn = QtWidgets.QPushButton("-10 ms", toolbar)
        self._slip_left_btn.setToolTip("Slip beatgrid earlier by 10 ms")
        _no_focus(self._slip_left_btn)
        row2.addWidget(self._slip_left_btn)

        self._slip_right_btn = QtWidgets.QPushButton("+10 ms", toolbar)
        self._slip_right_btn.setToolTip("Slip beatgrid later by 10 ms")
        _no_focus(self._slip_right_btn)
        row2.addWidget(self._slip_right_btn)

        self._slip_reset_btn = QtWidgets.QPushButton("Reset Slip", toolbar)
        self._slip_reset_btn.setToolTip("Reset beatgrid slip offset to 0")
        _no_focus(self._slip_reset_btn)
        row2.addWidget(self._slip_reset_btn)

        row2.addStretch(1)
        self._snap_status_label = QtWidgets.QLabel("Shift: slip · Ctrl+Click: warp", toolbar)
        self._snap_status_label.setObjectName("MutedLabel")
        row2.addWidget(self._snap_status_label)
        tb_outer.addLayout(row2)

        layout.addWidget(toolbar)
        layout.addWidget(self._timeline, stretch=1)

        # Wire controls
        self._zoom_in_btn.clicked.connect(lambda: self._timeline.zoom_in())
        self._zoom_out_btn.clicked.connect(lambda: self._timeline.zoom_out())
        self._zoom_fit_btn.clicked.connect(lambda: self._timeline.zoom_to_fit())
        self._snap_combo.currentIndexChanged.connect(self._on_snap_changed)
        self._lane_mode_combo.currentIndexChanged.connect(self._on_lane_mode_changed)
        self._undo_btn.clicked.connect(lambda: self._timeline.undo())
        self._redo_btn.clicked.connect(lambda: self._timeline.redo())

        self._grid_x2_btn.clicked.connect(
            lambda: self.grid_multiplier_requested.emit(GridMultiplier.DOUBLE)
        )
        self._grid_half_btn.clicked.connect(
            lambda: self.grid_multiplier_requested.emit(GridMultiplier.HALF)
        )
        self._grid_two_thirds_btn.clicked.connect(
            lambda: self.grid_multiplier_requested.emit(GridMultiplier.TWO_THIRDS)
        )
        self._bpm_preset_combo.currentIndexChanged.connect(self._on_bpm_preset_changed)
        self._slip_left_btn.clicked.connect(lambda: self.beatgrid_slip_requested.emit(-10))
        self._slip_right_btn.clicked.connect(lambda: self.beatgrid_slip_requested.emit(10))
        self._slip_reset_btn.clicked.connect(self.beatgrid_slip_reset_requested.emit)

    @property
    def playhead_lcd(self) -> QtWidgets.QLabel:
        return self._playhead_lcd

    @property
    def snap_combo(self) -> QtWidgets.QComboBox:
        return self._snap_combo

    @property
    def lane_mode_combo(self) -> QtWidgets.QComboBox:
        return self._lane_mode_combo

    @property
    def bpm_preset_combo(self) -> QtWidgets.QComboBox:
        return self._bpm_preset_combo

    @property
    def undo_button(self) -> QtWidgets.QPushButton:
        return self._undo_btn

    @property
    def redo_button(self) -> QtWidgets.QPushButton:
        return self._redo_btn

    @property
    def grid_x2_button(self) -> QtWidgets.QPushButton:
        return self._grid_x2_btn

    @property
    def grid_half_button(self) -> QtWidgets.QPushButton:
        return self._grid_half_btn

    @property
    def grid_two_thirds_button(self) -> QtWidgets.QPushButton:
        return self._grid_two_thirds_btn

    def set_playhead_text(self, text: str) -> None:
        self._playhead_lcd.setText(text)

    def set_undo_state(self, can_undo: bool, can_redo: bool) -> None:
        self._undo_btn.setEnabled(bool(can_undo))
        self._redo_btn.setEnabled(bool(can_redo))

    def sync_lane_mode(self, mode: LaneDisplayMode) -> None:
        self._syncing = True
        try:
            with QtCore.QSignalBlocker(self._lane_mode_combo):
                for idx in range(self._lane_mode_combo.count()):
                    if self._lane_mode_combo.itemData(idx) == mode:
                        self._lane_mode_combo.setCurrentIndex(idx)
                        break
        finally:
            self._syncing = False

    def sync_bpm_preset(self, preset: BpmRangePreset) -> None:
        self._syncing = True
        try:
            with QtCore.QSignalBlocker(self._bpm_preset_combo):
                for idx in range(self._bpm_preset_combo.count()):
                    if self._bpm_preset_combo.itemData(idx) == preset:
                        self._bpm_preset_combo.setCurrentIndex(idx)
                        break
        finally:
            self._syncing = False

    def _on_snap_changed(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        bars = int(self._snap_combo.itemData(idx))
        cur = self._timeline.state.snap_config
        if bars <= 0:
            self._timeline.set_snap_config(replace(cur, enabled=False))
        else:
            self._timeline.set_snap_config(replace(cur, enabled=True, phrase_bars=bars))

    def _on_lane_mode_changed(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        raw = self._lane_mode_combo.itemData(idx)
        if isinstance(raw, LaneDisplayMode):
            self.lane_mode_requested.emit(raw)
        elif isinstance(raw, str):
            with contextlib.suppress(ValueError):
                self.lane_mode_requested.emit(LaneDisplayMode(raw))

    def _on_bpm_preset_changed(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        raw = self._bpm_preset_combo.itemData(idx)
        if isinstance(raw, BpmRangePreset):
            self.bpm_preset_requested.emit(raw)
        elif isinstance(raw, str):
            with contextlib.suppress(ValueError):
                self.bpm_preset_requested.emit(BpmRangePreset(raw))


# ---------------------------------------------------------------------------
# 7. Root PySide6 Main Window (`MashupMainWindow`)
# ---------------------------------------------------------------------------


class MashupMainWindow(QtWidgets.QMainWindow):
    """PySide6 dockable Mashup Studio shell integrating timeline, library, harmony, & mixer."""

    def __init__(
        self,
        *,
        manifest: MashupProjectManifest | None = None,
        store: TrackAnalysisStore | None = None,
        model_manager: ModelManager | None = None,
        mixer: MashupMixer | None = None,
        owns_mixer: bool = False,
        mipmap_worker: BackgroundMipmapWorker | None = None,
        owns_mipmap_worker: bool = False,
        directory_provider: DirectoryProvider | None = None,
        project_path: Path | None = None,
        no_audio: bool = False,
        device: wgpu.GPUDevice | None = None,
        adapter: wgpu.GPUAdapter | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        app_inst = QtWidgets.QApplication.instance()
        if isinstance(app_inst, QtWidgets.QApplication):
            apply_studio_dark_palette(app_inst)
        self.setStyleSheet(STUDIO_DARK_QSS)
        self.resize(1440, 900)
        self.setMinimumSize(1024, 640)

        self._disposed = False
        self._fast_path_clip_edit = False
        self._no_audio = bool(no_audio)
        self._directory_provider: DirectoryProvider = (
            PlatformDirectoryProvider() if directory_provider is None else directory_provider
        )
        self._manifest_store = AtomicProjectManifestStore()
        self._project_path: Path | None = project_path
        self._owned_mipmaps: list[MemoryMappedMipmap] = []
        self._clip_audio_buffers: dict[str, NDArray[np.float32]] = {}
        self._track_stem_audio_buffers: dict[tuple[str, StemKind], NDArray[np.float32]] = {}

        # Resource ownership tracking for deterministic teardown
        if store is not None:
            self._store: TrackAnalysisStore | None = store
            self._owns_store = False
        else:
            self._store = TrackAnalysisStore(directory_provider=self._directory_provider)
            self._owns_store = True

        self._model_manager = (
            model_manager
            if model_manager is not None
            else ModelManager(directory_provider=self._directory_provider)
        )
        self._mixer: MashupMixer | None = mixer
        self._owns_mixer = bool(owns_mixer) and (mixer is not None)
        self._mipmap_worker: BackgroundMipmapWorker | None = mipmap_worker
        self._owns_mipmap_worker = bool(owns_mipmap_worker) and (mipmap_worker is not None)
        self._mixer_stream_active = False
        self._selected_audio_device_index: int | None = None
        self._synced_mixer_stretch: dict[str, tuple[tuple[WarpAnchor, ...], PitchShiftSpec]] = {}

        # Non-blocking playback state
        self._is_playing = False
        self._playback_anchor_frame = 0
        self._playback_anchor_mono = time.monotonic()
        self._playhead_timer = QtCore.QTimer(self)
        self._playhead_timer.setInterval(PLAYHEAD_TIMER_INTERVAL_MS)
        self._playhead_timer.timeout.connect(self._on_playhead_tick)

        # Initial manifest (load from project_path if provided and manifest is None)
        initial_manifest = manifest
        if initial_manifest is None and project_path is not None and project_path.is_file():
            initial_manifest = self._manifest_store.load(project_path)
        if initial_manifest is None:
            initial_manifest = create_default_project_manifest()

        # Central WebGPU WaveformTimelineWidget wrapped inside QSplitter
        vp = TimelineViewport(
            sample_rate_hz=initial_manifest.sample_rate_hz,
            viewport_width_px=820.0,
            viewport_height_px=520.0,
        )
        timeline_state = TimelineState(manifest=initial_manifest, viewport=vp)
        self._timeline_widget = WaveformTimelineWidget(
            timeline_state,
            parent=self,
            device=device,
            adapter=adapter,
        )
        self._timeline_widget.setAcceptDrops(True)

        self._timeline_filter = _TimelineEventFilter(self._timeline_widget, parent=self)
        self._timeline_widget.installEventFilter(self._timeline_filter)

        self._timeline_workspace = TimelineWorkspaceWidget(self._timeline_widget, parent=self)
        self._central_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical, self)
        self._central_splitter.addWidget(self._timeline_workspace)
        self._central_splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self._central_splitter)

        # Dockable Studio Panels
        self._library_dock = TrackLibraryDock(
            master_key=initial_manifest.master_key,
            parent=self,
        )
        self._harmonic_dock = HarmonicMatchDock(parent=self)
        self._transport_dock = TransportIsolatorDock(no_audio=self._no_audio, parent=self)
        self._selected_audio_device_index = self._transport_dock.selected_audio_device_index()

        self.setCorner(
            QtCore.Qt.Corner.BottomLeftCorner, QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
        )
        self.setCorner(
            QtCore.Qt.Corner.BottomRightCorner, QtCore.Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self._library_dock)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self._harmonic_dock)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self._transport_dock)
        self.resizeDocks(
            [self._library_dock, self._harmonic_dock],
            [355, 315],
            QtCore.Qt.Orientation.Horizontal,
        )
        self.resizeDocks(
            [self._transport_dock],
            [195],
            QtCore.Qt.Orientation.Vertical,
        )

        # Menus, Main Toolbar, & Status Bar
        self._build_menus_and_toolbar()
        self.statusBar().showMessage("Mashup Studio ready (Licensing Track B).")

        # Wire all internal signals
        self._connect_signals()

        # Populate library from SQLite store (if present) and sync initial UI state
        if self._store is not None and not self._store.is_closed:
            self._library_dock.load_from_store(self._store)

        if initial_manifest.clips:
            first_clip_id = initial_manifest.clips[0].clip_id
            self._timeline_widget.controller.set_selected_clip(first_clip_id)

        self._refresh_all_views(initial_manifest)
        self._update_window_title()

    # -- Public Properties --

    @property
    def timeline_widget(self) -> WaveformTimelineWidget:
        return self._timeline_widget

    @property
    def timeline_workspace(self) -> TimelineWorkspaceWidget:
        return self._timeline_workspace

    @property
    def central_splitter(self) -> QtWidgets.QSplitter:
        return self._central_splitter

    @property
    def library_dock(self) -> TrackLibraryDock:
        return self._library_dock

    @property
    def harmonic_dock(self) -> HarmonicMatchDock:
        return self._harmonic_dock

    @property
    def harmonic_badge(self) -> HarmonicMatchBadgeWidget:
        return self._harmonic_dock.badge_widget

    @property
    def transport_dock(self) -> TransportIsolatorDock:
        return self._transport_dock

    @property
    def manifest(self) -> MashupProjectManifest:
        return self._timeline_widget.manifest

    @property
    def project_path(self) -> Path | None:
        return self._project_path

    @property
    def track_store(self) -> TrackAnalysisStore | None:
        return self._store

    @property
    def model_manager(self) -> ModelManager:
        return self._model_manager

    @property
    def mixer(self) -> MashupMixer | None:
        return self._mixer

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    @property
    def is_disposed(self) -> bool:
        return self._disposed

    @property
    def export_action(self) -> QtGui.QAction:
        return self._act_export

    def register_owned_mipmap(self, mipmap: MemoryMappedMipmap) -> None:
        """Register a ``MemoryMappedMipmap`` to be closed cleanly during :meth:`dispose`."""
        self._owned_mipmaps.append(mipmap)

    def register_clip_audio(self, clip_id: str, audio: NDArray[np.float32]) -> None:
        """Attach a decoded/rendered audio buffer to ``clip_id`` for offline export bounce."""
        self._clip_audio_buffers[clip_id] = _to_stereo_export_f32(audio, label=clip_id)

    def register_track_stem_audio(
        self,
        track_id: str,
        stem_kind: StemKind,
        audio: NDArray[np.float32],
    ) -> None:
        """Attach a stereo float32 audio buffer to ``(track_id, stem_kind)`` for offline export."""
        self._track_stem_audio_buffers[(track_id, stem_kind)] = _to_stereo_export_f32(
            audio, label=f"{track_id}:{stem_kind.value}"
        )

    def load_demo_showcase(self, cache_dir: Path) -> DemoShowcaseWorkspace:
        """Populate this window with the Track-B demo showcase (mipmaps + export audio)."""
        workspace = build_demo_showcase_workspace(cache_dir)
        self.stop_playback()
        self._transport_dock.finish_active_slider_transactions()
        self._project_path = None
        self._clip_audio_buffers.clear()
        self._track_stem_audio_buffers.clear()
        self._timeline_widget.set_manifest(workspace.manifest, reset_undo=True, record_undo=False)
        self._library_dock.set_records(workspace.records)
        for (tid, stem_kind), mm in workspace.mipmaps.items():
            self.register_owned_mipmap(mm)
            self._timeline_widget.bind_track_stem_mipmap(tid, stem_kind, mm)
        for (tid, stem_kind), audio in workspace.audio_buffers.items():
            self.register_track_stem_audio(tid, stem_kind, audio)
        self._timeline_widget.set_track_lane_mode(
            "track-inst", LaneDisplayMode.EXPANDED_STACKED, record_undo=False
        )
        self._timeline_widget.controller.set_selected_clip("clip-vox-lead")
        self._timeline_widget.clip_selected.emit("clip-vox-lead")
        self._timeline_widget.zoom_to_fit()
        self._refresh_all_views(workspace.manifest)
        return workspace

    def _resolve_clip_audio_slice(self, clip: StemClip) -> NDArray[np.float32] | None:
        """Resolve a clip's stereo float32 audio slice from mixer or registered audio buffers."""
        if self._mixer is not None and not self._mixer.is_closed:
            mixer_audio = self._mixer.get_lane_audio_for_export(clip.clip_id)
            if mixer_audio is not None and mixer_audio.shape[0] > 0:
                return mixer_audio

        raw_buf = self._clip_audio_buffers.get(clip.clip_id)
        if raw_buf is None:
            raw_buf = self._track_stem_audio_buffers.get((clip.track_id, clip.stem_kind))
        if raw_buf is None:
            return None

        in_frame = max(0, min(int(clip.source_in_frame), int(raw_buf.shape[0])))
        out_frame = max(in_frame, min(int(clip.source_out_frame), int(raw_buf.shape[0])))
        if out_frame <= in_frame:
            return None
        return np.ascontiguousarray(raw_buf[in_frame:out_frame], dtype=np.float32)

    def render_project_for_export(
        self,
        manifest: MashupProjectManifest | None = None,
    ) -> tuple[NDArray[np.float32], dict[StemKind, NDArray[np.float32]]]:
        """Offline-bounce active timeline clips into stereo master and 4 NI stem groups."""
        active_manifest = self._timeline_widget.manifest if manifest is None else manifest
        if not active_manifest.clips:
            raise AudioProcessingError("No audio clips loaded on the timeline to export.")

        any_solo = any(clip.solo for clip in active_manifest.clips)
        loaded_count = 0
        audible_slices: list[tuple[StemClip, NDArray[np.float32]]] = []

        for clip in active_manifest.clips:
            clip_audio = self._resolve_clip_audio_slice(clip)
            if clip_audio is None:
                continue
            loaded_count += 1
            is_audible = (not clip.muted) and (not any_solo or clip.solo)
            if is_audible:
                audible_slices.append((clip, clip_audio))

        if loaded_count == 0:
            raise AudioProcessingError("No audio clips loaded on the timeline to export.")
        if not audible_slices:
            raise AudioProcessingError(
                "All loaded timeline clips are muted; unmute at least one clip to export."
            )

        total_frames = max(
            int(clip.timeline_offset_frames) + int(buf.shape[0]) for clip, buf in audible_slices
        )
        master_acc = np.zeros((total_frames, 2), dtype=np.float64)
        stem_accs: dict[StemKind, NDArray[np.float64]] = {
            StemKind.DRUMS: np.zeros((total_frames, 2), dtype=np.float64),
            StemKind.BASS: np.zeros((total_frames, 2), dtype=np.float64),
            StemKind.OTHER: np.zeros((total_frames, 2), dtype=np.float64),
            StemKind.VOCALS: np.zeros((total_frames, 2), dtype=np.float64),
        }

        for clip, buf in audible_slices:
            start = max(0, int(clip.timeline_offset_frames))
            end = start + int(buf.shape[0])
            linear_gain = float(10.0 ** (float(clip.gain_db) / 20.0))
            scaled = buf.astype(np.float64) * linear_gain
            master_acc[start:end] += scaled
            stem_accs[_ni_stem_group_for_kind(clip.stem_kind)][start:end] += scaled

        master_f32 = np.ascontiguousarray(master_acc, dtype=np.float32)
        stems_f32: dict[StemKind, NDArray[np.float32]] = {
            group: np.ascontiguousarray(acc, dtype=np.float32) for group, acc in stem_accs.items()
        }
        return master_f32, stems_f32

    def _default_export_audio_provider(
        self,
        manifest: MashupProjectManifest,
    ) -> tuple[NDArray[np.float32], dict[StemKind, NDArray[np.float32]]]:
        return self.render_project_for_export(manifest)

    # -- Menu Bar & Toolbar Construction --

    def _build_menus_and_toolbar(self) -> None:
        menu_bar = self.menuBar()

        # File Menu
        file_menu = menu_bar.addMenu("&File")
        self._act_new = QtGui.QAction("&New Project", self)
        self._act_new.setShortcut(QtGui.QKeySequence.StandardKey.New)
        self._act_new.triggered.connect(lambda: self.new_project())
        file_menu.addAction(self._act_new)

        self._act_open = QtGui.QAction("&Open .mashup...", self)
        self._act_open.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        self._act_open.triggered.connect(lambda: self.open_project_dialog())
        file_menu.addAction(self._act_open)

        self._act_save = QtGui.QAction("&Save", self)
        self._act_save.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        self._act_save.triggered.connect(lambda: self.save_project())
        file_menu.addAction(self._act_save)

        self._act_save_as = QtGui.QAction("Save &As...", self)
        self._act_save_as.setShortcut(QtGui.QKeySequence("Ctrl+Shift+S"))
        self._act_save_as.triggered.connect(lambda: self.save_project_as_dialog())
        file_menu.addAction(self._act_save_as)

        file_menu.addSeparator()
        self._act_export = QtGui.QAction("&Export Mashup...", self)
        self._act_export.setShortcut(QtGui.QKeySequence("Ctrl+E"))
        self._act_export.setToolTip(
            "Export mastered mashup audio, stems, and Rekordbox XML sidecar (Ctrl+E)"
        )
        self._act_export.triggered.connect(lambda: self.open_export_dialog())
        file_menu.addAction(self._act_export)

        file_menu.addSeparator()
        self._act_exit = QtGui.QAction("E&xit", self)
        self._act_exit.setShortcut(QtGui.QKeySequence("Ctrl+Q"))
        self._act_exit.triggered.connect(self.close)
        file_menu.addAction(self._act_exit)

        # Edit Menu
        edit_menu = menu_bar.addMenu("&Edit")
        self._act_undo = QtGui.QAction("&Undo", self)
        self._act_undo.setShortcut(QtGui.QKeySequence.StandardKey.Undo)
        self._act_undo.triggered.connect(self._on_undo_triggered)
        edit_menu.addAction(self._act_undo)

        self._act_redo = QtGui.QAction("&Redo", self)
        self._act_redo.setShortcut(QtGui.QKeySequence.StandardKey.Redo)
        self._act_redo.triggered.connect(self._on_redo_triggered)
        edit_menu.addAction(self._act_redo)

        # View Menu
        view_menu = menu_bar.addMenu("&View")
        view_menu.addAction(self._library_dock.toggleViewAction())
        view_menu.addAction(self._harmonic_dock.toggleViewAction())
        view_menu.addAction(self._transport_dock.toggleViewAction())
        view_menu.addSeparator()

        act_zoom_in = QtGui.QAction("Zoom &In", self)
        act_zoom_in.triggered.connect(lambda: self._timeline_widget.zoom_in())
        view_menu.addAction(act_zoom_in)

        act_zoom_out = QtGui.QAction("Zoom &Out", self)
        act_zoom_out.triggered.connect(lambda: self._timeline_widget.zoom_out())
        view_menu.addAction(act_zoom_out)

        act_zoom_fit = QtGui.QAction("Zoom to &Fit", self)
        act_zoom_fit.triggered.connect(lambda: self._timeline_widget.zoom_to_fit())
        view_menu.addAction(act_zoom_fit)

        # Tools Menu
        tools_menu = menu_bar.addMenu("&Tools")
        self._act_model_manager = QtGui.QAction("&Model Manager...", self)
        self._act_model_manager.triggered.connect(lambda: self.open_model_manager())
        tools_menu.addAction(self._act_model_manager)

        # Top Main Toolbar
        main_tb = self.addToolBar("Studio Tools")
        main_tb.setObjectName("MainStudioToolbar")
        main_tb.setMovable(False)
        main_tb.addAction(self._act_new)
        main_tb.addAction(self._act_open)
        main_tb.addAction(self._act_save)
        main_tb.addSeparator()
        main_tb.addAction(self._act_export)
        main_tb.addSeparator()
        main_tb.addAction(self._act_model_manager)

    # -- Signal Wiring --

    def _connect_signals(self) -> None:
        tw = self._timeline_widget
        tw.manifest_changed.connect(self._on_timeline_manifest_changed)
        tw.clip_selected.connect(self._on_clip_selected)
        tw.isolator_changed.connect(self._on_timeline_isolator_changed)
        tw.lane_mode_changed.connect(self._on_timeline_lane_mode_changed)
        tw.playhead_scrubbed.connect(self._on_playhead_scrubbed)
        tw.undo_state_changed.connect(self._on_undo_state_changed)

        # Timeline drop + Space pan/play arbitration
        self._timeline_filter.library_drop_received.connect(self._on_library_tracks_dropped)
        self._timeline_filter.file_drop_received.connect(self._on_os_files_dropped)
        self._timeline_filter.space_play_pause_triggered.connect(self.toggle_play_pause)

        # Timeline workspace toolbar
        ws = self._timeline_workspace
        ws.grid_multiplier_requested.connect(self.apply_beatgrid_multiplier)
        ws.bpm_preset_requested.connect(self.apply_bpm_range_preset)
        ws.beatgrid_slip_requested.connect(self.nudge_beatgrid_slip_ms)
        ws.beatgrid_slip_reset_requested.connect(self.reset_beatgrid_slip)
        ws.lane_mode_requested.connect(self.set_active_lane_mode)

        # Library dock
        self._library_dock.track_add_requested.connect(self._on_library_track_add)

        # Harmonic match dock
        hb = self._harmonic_dock.badge_widget
        hb.semitone_edited.connect(self.apply_clip_pitch_shift)
        hb.apply_compatible_requested.connect(
            lambda cid, st: self.apply_clip_pitch_shift(cid, st, None, "Apply Compatible Match")
        )
        hb.apply_exact_requested.connect(
            lambda cid, st: self.apply_clip_pitch_shift(cid, st, None, "Apply Exact Match")
        )
        hb.apply_split_requested.connect(self.apply_split_transposition)

        # Transport & Isolator dock
        td = self._transport_dock
        td.play_pause_toggled.connect(self.toggle_play_pause)
        td.stop_requested.connect(self.stop_playback)
        td.rtz_requested.connect(self.return_to_zero)
        td.master_bpm_changed.connect(self.set_master_bpm)
        td.master_key_changed.connect(self.set_master_key)
        td.mono_club_check_toggled.connect(self.set_mono_club_check)
        td.audio_device_changed.connect(self._on_audio_device_selected)

        td.isolator_edit_started.connect(self._on_slider_txn_started)
        td.isolator_live_changed.connect(self._on_isolator_live_changed)
        td.isolator_edit_finished.connect(self._on_slider_txn_finished)

        td.mix_edit_started.connect(self._on_slider_txn_started)
        td.mix_live_changed.connect(self._on_mix_live_changed)
        td.mix_edit_finished.connect(self._on_slider_txn_finished)
        td.slider_edit_cancelled.connect(self._on_slider_txn_cancelled)

    # -- Manifest Transaction Helper --

    def _commit_manifest_edit(self, new_manifest: MashupProjectManifest, description: str) -> None:
        """Apply an immutable manifest update as one labeled undoable edit."""
        if new_manifest == self._timeline_widget.manifest:
            return
        self._transport_dock.finish_active_slider_transactions()
        ctrl = self._timeline_widget.controller
        if ctrl.undo_stack.in_transaction:
            self._timeline_widget.commit_edit_transaction()
        self._timeline_widget.begin_edit_transaction(description)
        self._timeline_widget.set_manifest(new_manifest, reset_undo=False, record_undo=False)
        self._timeline_widget.commit_edit_transaction()

    def _update_window_title(self) -> None:
        m = self._timeline_widget.manifest
        suffix = f" — {self._project_path.name}" if self._project_path is not None else ""
        self.setWindowTitle(f"Mashup Studio — {m.title}{suffix}")

    def _active_track_id(self) -> str | None:
        state = self._timeline_widget.state
        if state.selected_clip_id is not None:
            clip = state.clip_by_id(state.selected_clip_id)
            if clip is not None:
                return clip.track_id
        ref = state.reference_track()
        return ref.track_id if ref is not None else None

    def _refresh_playhead_readout(self) -> None:
        state = self._timeline_widget.state
        ref_track = state.reference_track()
        grid = ref_track.beat_grid if ref_track is not None else None
        text = format_playhead_readout(
            state.playhead_frame,
            sample_rate_hz=state.manifest.sample_rate_hz,
            master_bpm=state.manifest.master_bpm,
            beat_grid=grid,
        )
        self._timeline_workspace.set_playhead_text(text)

    def _refresh_all_views(self, manifest: MashupProjectManifest) -> None:
        state = self._timeline_widget.state
        selected_clip = (
            state.clip_by_id(state.selected_clip_id) if state.selected_clip_id is not None else None
        )
        self._transport_dock.sync_master_state(manifest)
        self._transport_dock.set_selected_clip(selected_clip)
        self._library_dock.set_master_key(manifest.master_key)

        badge_state = HarmonicMatchViewModel.compute_for_manifest(
            manifest,
            selected_clip.clip_id if selected_clip is not None else None,
        )
        self._harmonic_dock.badge_widget.set_badge_state(badge_state)

        active_tid = self._active_track_id()
        if active_tid is not None:
            mode = state.lane_modes.get(active_tid, LaneDisplayMode.COLLAPSED)
            self._timeline_workspace.sync_lane_mode(mode)
            track = state.track_by_id(active_tid)
            if track is not None and track.beat_grid is not None:
                self._timeline_workspace.sync_bpm_preset(track.beat_grid.range_preset)

        self._refresh_playhead_readout()
        self._sync_mixer_from_manifest(manifest)
        self._update_window_title()

    def _sync_mixer_from_manifest(self, manifest: MashupProjectManifest) -> None:
        """Synchronize Mono Club Check, lane DSP, and diff-gated stretch to ``MashupMixer``."""
        mixer = self._mixer
        if mixer is None or mixer.is_closed:
            return
        with contextlib.suppress(MashupStudioError):
            mixer.set_mono_club_check(manifest.mono_club_check)

        active_ids: set[str] = set()
        for clip in manifest.clips:
            active_ids.add(clip.clip_id)
            try:
                mixer.update_lane_dsp(
                    clip.clip_id,
                    gain_db=clip.gain_db,
                    muted=clip.muted,
                    solo=clip.solo,
                    isolator=clip.isolator,
                )
            except KeyError:
                continue
            except MashupStudioError:
                continue

            stretch_sig = (clip.time_map, clip.pitch_shift)
            prev_sig = self._synced_mixer_stretch.get(clip.clip_id)
            if prev_sig is None:
                self._synced_mixer_stretch[clip.clip_id] = stretch_sig
            elif prev_sig != stretch_sig:
                with contextlib.suppress(KeyError, MashupStudioError):
                    mixer.update_lane_stretch(
                        clip.clip_id,
                        time_map=clip.time_map,
                        pitch_shift=clip.pitch_shift,
                    )
                    self._synced_mixer_stretch[clip.clip_id] = stretch_sig

        # Prune stale stretch tracking entries for removed clips
        for stale_id in list(self._synced_mixer_stretch):
            if stale_id not in active_ids:
                del self._synced_mixer_stretch[stale_id]

    # -- Timeline Signal Slots --

    def _on_timeline_manifest_changed(self, manifest: object) -> None:
        if (
            self._disposed
            or self._fast_path_clip_edit
            or not isinstance(manifest, MashupProjectManifest)
        ):
            return
        self._refresh_all_views(manifest)

    def _on_clip_selected(self, clip_id: object) -> None:
        if self._disposed:
            return
        cid = clip_id if isinstance(clip_id, str) else None
        self._transport_dock.finish_active_slider_transactions()
        clip = self._timeline_widget.state.clip_by_id(cid) if cid is not None else None
        self._transport_dock.set_selected_clip(clip)
        badge_state = HarmonicMatchViewModel.compute_for_manifest(
            self._timeline_widget.manifest,
            cid,
        )
        self._harmonic_dock.badge_widget.set_badge_state(badge_state)
        if clip is not None:
            mode = self._timeline_widget.state.lane_modes.get(
                clip.track_id, LaneDisplayMode.COLLAPSED
            )
            self._timeline_workspace.sync_lane_mode(mode)
            track = self._timeline_widget.state.track_by_id(clip.track_id)
            if track is not None and track.beat_grid is not None:
                self._timeline_workspace.sync_bpm_preset(track.beat_grid.range_preset)

    def _on_timeline_isolator_changed(self, clip_id: str, _isolator: object) -> None:
        if self._disposed or self._fast_path_clip_edit:
            return
        state = self._timeline_widget.state
        clip = state.clip_by_id(clip_id)
        if clip is not None and self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(KeyError, MashupStudioError):
                self._mixer.update_lane_dsp(clip_id, isolator=clip.isolator)
        if clip_id == state.selected_clip_id:
            self._transport_dock.set_selected_clip(clip)

    def _on_timeline_lane_mode_changed(self, track_id: str, mode_str: str) -> None:
        if self._disposed:
            return
        if track_id == self._active_track_id():
            with contextlib.suppress(ValueError):
                self._timeline_workspace.sync_lane_mode(LaneDisplayMode(mode_str))

    def _on_playhead_scrubbed(self, frame: int) -> None:
        if self._disposed:
            return
        clamped = max(0, int(frame))
        self._playback_anchor_frame = clamped
        self._playback_anchor_mono = time.monotonic()
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(MashupStudioError):
                self._mixer.seek(clamped)
        self._refresh_playhead_readout()

    def _on_undo_state_changed(self, can_undo: bool, can_redo: bool) -> None:
        self._timeline_workspace.set_undo_state(can_undo, can_redo)
        self._act_undo.setEnabled(bool(can_undo))
        self._act_redo.setEnabled(bool(can_redo))

    def _on_undo_triggered(self) -> None:
        self._transport_dock.finish_active_slider_transactions()
        self._timeline_widget.undo()

    def _on_redo_triggered(self) -> None:
        self._transport_dock.finish_active_slider_transactions()
        self._timeline_widget.redo()

    # -- Slider Transaction Coalescing & Isolator / Mix Editing --

    def _on_slider_txn_started(self, _clip_id: str, description: str) -> None:
        if self._disposed:
            return
        ctrl = self._timeline_widget.controller
        if ctrl.undo_stack.in_transaction:
            self._timeline_widget.commit_edit_transaction()
        self._timeline_widget.begin_edit_transaction(description)

    def _on_slider_txn_finished(self, _clip_id: str) -> None:
        if self._disposed:
            return
        if self._timeline_widget.controller.undo_stack.in_transaction:
            self._timeline_widget.commit_edit_transaction()

    def _on_slider_txn_cancelled(self) -> None:
        if self._disposed:
            return
        self._transport_dock.cancel_active_slider_transactions()
        if self._timeline_widget.controller.undo_stack.in_transaction:
            self._timeline_widget.cancel_edit_transaction()

    def _on_isolator_live_changed(
        self,
        clip_id: str,
        isolator: object,
        record_undo: bool,
    ) -> None:
        if self._disposed or not isinstance(isolator, IsolatorSettings):
            return
        self._fast_path_clip_edit = True
        try:
            with contextlib.suppress(ContractValidationError):
                self._timeline_widget.set_clip_isolator(
                    clip_id,
                    isolator,
                    record_undo=bool(record_undo),
                )
        finally:
            self._fast_path_clip_edit = False
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(KeyError, MashupStudioError):
                self._mixer.update_lane_dsp(clip_id, isolator=isolator)

    def _on_mix_live_changed(
        self,
        clip_id: str,
        gain_db: object,
        muted: object,
        solo: object,
        record_undo: bool,
    ) -> None:
        if self._disposed:
            return
        g_val = float(gain_db) if isinstance(gain_db, (int, float)) else None
        m_val = bool(muted) if isinstance(muted, bool) else None
        s_val = bool(solo) if isinstance(solo, bool) else None
        self._fast_path_clip_edit = True
        try:
            with contextlib.suppress(ContractValidationError):
                self._timeline_widget.set_clip_mix_state(
                    clip_id,
                    gain_db=g_val,
                    muted=m_val,
                    solo=s_val,
                    record_undo=bool(record_undo),
                )
        finally:
            self._fast_path_clip_edit = False
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(KeyError, MashupStudioError):
                self._mixer.update_lane_dsp(
                    clip_id,
                    gain_db=g_val,
                    muted=m_val,
                    solo=s_val,
                )

    # -- Transport Controls & Non-Blocking Playhead Sync --

    def toggle_play_pause(self) -> None:
        """Toggle master transport playback cleanly (safe with or without PortAudio)."""
        if self._disposed:
            return
        if self._is_playing:
            self.pause_playback()
        else:
            self.start_playback()

    def start_playback(self) -> None:
        if self._disposed or self._is_playing:
            return
        self._is_playing = True
        self._playback_anchor_frame = self._timeline_widget.state.playhead_frame
        self._playback_anchor_mono = time.monotonic()
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(MashupStudioError):
                self._mixer.seek(self._playback_anchor_frame)
                self._mixer.play()
            if (
                not self._no_audio
                and self._selected_audio_device_index is not None
                and not self._mixer_stream_active
            ):
                try:
                    self._mixer.start_feeder()
                    self._mixer.start_audio_stream(device_index=self._selected_audio_device_index)
                    self._mixer_stream_active = True
                except AudioProcessingError as err:
                    with contextlib.suppress(Exception):
                        self._mixer.stop_feeder()
                    self._mixer_stream_active = False
                    self.statusBar().showMessage(
                        f"Audio output unavailable ({err}); running visual preview.", 4000
                    )
        self._transport_dock.set_playing(True)
        self._playhead_timer.start()

    def pause_playback(self) -> None:
        if self._disposed or not self._is_playing:
            return
        self._on_playhead_tick()
        self._is_playing = False
        self._playhead_timer.stop()
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(MashupStudioError):
                self._mixer.pause()
        self._transport_dock.set_playing(False)

    def stop_playback(self) -> None:
        if self._disposed:
            return
        self._is_playing = False
        self._playhead_timer.stop()
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(MashupStudioError):
                self._mixer.pause()
                self._mixer.seek(0)
            if self._mixer_stream_active:
                with contextlib.suppress(Exception):
                    self._mixer.stop_audio_stream()
                with contextlib.suppress(Exception):
                    self._mixer.stop_feeder()
        self._mixer_stream_active = False
        self._playback_anchor_frame = 0
        self._playback_anchor_mono = time.monotonic()
        self._timeline_widget.set_playhead_frame(0)
        self._transport_dock.set_playing(False)
        self._refresh_playhead_readout()

    def return_to_zero(self) -> None:
        self.set_playhead_frame(0)

    def set_playhead_frame(self, frame: int) -> None:
        """Set playhead frame across timeline, mixer, and LCD readout cleanly."""
        if self._disposed:
            return
        clamped = max(0, int(frame))
        self._playback_anchor_frame = clamped
        self._playback_anchor_mono = time.monotonic()
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(MashupStudioError):
                self._mixer.seek(clamped)
        self._timeline_widget.set_playhead_frame(clamped)
        self._refresh_playhead_readout()

    def _on_playhead_tick(self) -> None:
        if self._disposed or not self._is_playing:
            return
        sr = self._timeline_widget.manifest.sample_rate_hz
        if self._mixer is not None and not self._mixer.is_closed and self._mixer_stream_active:
            next_frame = int(self._mixer.stats.playhead_frame)
        else:
            elapsed = max(0.0, time.monotonic() - self._playback_anchor_mono)
            next_frame = self._playback_anchor_frame + round(elapsed * float(sr))
        self._timeline_widget.set_playhead_frame(next_frame)
        self._refresh_playhead_readout()

    def _on_audio_device_selected(self, device_index: object) -> None:
        self._selected_audio_device_index = (
            device_index
            if isinstance(device_index, int) and not isinstance(device_index, bool)
            else None
        )

    # -- Master BPM, Master Key, Mono Club Check, & Harmonic Match Actions --

    def set_master_bpm(self, bpm: float) -> None:
        if self._disposed:
            return
        manifest = self._timeline_widget.manifest
        if math.isclose(manifest.master_bpm, bpm, abs_tol=1e-4):
            return
        try:
            updated = replace(manifest, master_bpm=float(bpm))
        except ContractValidationError as err:
            self.statusBar().showMessage(f"Invalid master BPM: {err}", 4000)
            return
        self._commit_manifest_edit(updated, f"Set master BPM ({bpm:.1f})")

    def set_master_key(self, key: CamelotKey) -> None:
        if self._disposed:
            return
        manifest = self._timeline_widget.manifest
        if manifest.master_key == key:
            return
        updated = replace(manifest, master_key=key)
        self._commit_manifest_edit(updated, f"Set master key ({key.code})")

    def set_mono_club_check(self, enabled: bool) -> None:
        if self._disposed:
            return
        manifest = self._timeline_widget.manifest
        if manifest.mono_club_check == bool(enabled):
            return
        updated = replace(manifest, mono_club_check=bool(enabled))
        self._commit_manifest_edit(updated, f"Mono Club Check {'ON' if enabled else 'OFF'}")

    def apply_clip_pitch_shift(
        self,
        clip_id: str,
        semitones: int,
        formant_preserve: bool | None = None,
        description: str = "Transpose clip",
    ) -> bool:
        """Apply pitch transposition + A440 micro-tuning compensation as one undo step."""
        if self._disposed:
            return False
        try:
            updated = HarmonicMatchViewModel.build_clip_pitch_manifest(
                self._timeline_widget.manifest,
                clip_id,
                semitones,
                formant_preserve=formant_preserve,
                apply_micro_tuning=True,
            )
        except ContractValidationError as err:
            self.statusBar().showMessage(f"Transposition error: {err}", 4000)
            return False
        self._commit_manifest_edit(updated, f"{description} ({semitones:+d} st)")
        self.statusBar().showMessage(f"Applied {semitones:+d} st transposition to {clip_id}.", 3000)
        return True

    def apply_split_transposition(self, selected_clip_id: str | None = None) -> bool:
        """Atomically apply Split-Transposition to vocal + companion clips & master key."""
        if self._disposed:
            return False
        cid = (
            selected_clip_id
            if selected_clip_id is not None
            else self._timeline_widget.state.selected_clip_id
        )
        try:
            updated, plan = HarmonicMatchViewModel.build_split_transposition_manifest(
                self._timeline_widget.manifest,
                cid,
                apply_micro_tuning=True,
            )
        except ContractValidationError as err:
            self.statusBar().showMessage(f"Split-Transposition unavailable: {err}", 4000)
            return False

        self._commit_manifest_edit(
            updated,
            f"Split-Transposition (Voc {plan.vocal_semitone_shift:+d} / "
            f"Inst {plan.instrumental_semitone_shift:+d} -> {plan.vocal_landed_key.code})",
        )
        self.statusBar().showMessage(
            f"Split-Transposition locked at {plan.vocal_landed_key.code} "
            f"(Vocal {plan.vocal_semitone_shift:+d} st, "
            f"Instrumental {plan.instrumental_semitone_shift:+d} st).",
            5000,
        )
        return True

    # -- Beatgrid & Lane Display Mode Actions --

    def set_active_lane_mode(self, mode: LaneDisplayMode) -> None:
        if self._disposed:
            return
        active_tid = self._active_track_id()
        if active_tid is not None:
            self._timeline_widget.set_track_lane_mode(active_tid, mode, record_undo=True)
            return
        for track in self._timeline_widget.manifest.tracks:
            self._timeline_widget.set_track_lane_mode(track.track_id, mode, record_undo=True)

    def apply_beatgrid_multiplier(self, multiplier: GridMultiplier) -> bool:
        """Apply ``x2``, ``/2``, or ``/3x2`` to the active track's BeatGrid (undoable)."""
        if self._disposed:
            return False
        tid = self._active_track_id()
        if tid is None:
            self.statusBar().showMessage("No track available for beatgrid multiplier.", 3000)
            return False
        manifest = self._timeline_widget.manifest
        track = self._timeline_widget.state.track_by_id(tid)
        if track is None or track.beat_grid is None:
            self.statusBar().showMessage(f"Track {tid!r} has no BeatGrid.", 3000)
            return False
        try:
            new_grid = apply_grid_multiplier(track.beat_grid, multiplier)
        except ContractValidationError as err:
            self.statusBar().showMessage(f"Beatgrid multiplier rejected: {err}", 4000)
            return False

        updated_track = replace(track, beat_grid=new_grid)
        new_tracks = tuple(updated_track if t.track_id == tid else t for t in manifest.tracks)
        updated_manifest = replace(manifest, tracks=new_tracks)
        self._commit_manifest_edit(updated_manifest, f"Beatgrid {multiplier.value} ({tid})")
        self.statusBar().showMessage(
            f"Beatgrid {multiplier.value} applied to {tid}: {new_grid.nominal_bpm:.1f} BPM.",
            3000,
        )
        return True

    def apply_bpm_range_preset(self, preset: BpmRangePreset) -> bool:
        """Fold the active track's BeatGrid into ``70-140`` or ``90-180`` BPM (undoable)."""
        if self._disposed:
            return False
        tid = self._active_track_id()
        if tid is None:
            return False
        manifest = self._timeline_widget.manifest
        track = self._timeline_widget.state.track_by_id(tid)
        if track is None or track.beat_grid is None:
            self.statusBar().showMessage(f"Track {tid!r} has no BeatGrid to fold.", 3000)
            return False
        try:
            new_grid = fold_beat_grid_to_preset(track.beat_grid, preset)
        except ContractValidationError as err:
            self.statusBar().showMessage(f"BPM preset error: {err}", 4000)
            return False

        updated_track = replace(track, beat_grid=new_grid)
        new_tracks = tuple(updated_track if t.track_id == tid else t for t in manifest.tracks)
        updated_manifest = replace(manifest, tracks=new_tracks)
        self._commit_manifest_edit(updated_manifest, f"Fold BPM {preset.value} ({tid})")
        self.statusBar().showMessage(
            f"Folded {tid} beatgrid to {preset.value}: {new_grid.nominal_bpm:.1f} BPM.", 3000
        )
        return True

    def nudge_beatgrid_slip_ms(self, delta_ms: int) -> bool:
        if self._disposed:
            return False
        self._transport_dock.finish_active_slider_transactions()
        tid = self._active_track_id()
        if tid is None:
            return False
        track = self._timeline_widget.state.track_by_id(tid)
        if track is None or track.beat_grid is None:
            self.statusBar().showMessage("Active track has no BeatGrid to slip.", 3000)
            return False
        delta_frames = round((float(delta_ms) / 1000.0) * float(track.beat_grid.sample_rate_hz))
        grid = self._timeline_widget.controller.slip_beatgrid(tid, delta_frames, record_undo=True)
        self._timeline_widget.beatgrid_slipped.emit(tid, grid.slip_offset_frames)
        self._timeline_widget.manifest_changed.emit(self._timeline_widget.manifest)
        self._timeline_widget.undo_state_changed.emit(
            self._timeline_widget.controller.undo_stack.can_undo,
            self._timeline_widget.controller.undo_stack.can_redo,
        )
        self._timeline_widget.request_draw()
        self.statusBar().showMessage(
            f"Slipped {tid} beatgrid to {grid.slip_offset_frames:+d} frames.", 3000
        )
        return True

    def reset_beatgrid_slip(self) -> bool:
        if self._disposed:
            return False
        self._transport_dock.finish_active_slider_transactions()
        tid = self._active_track_id()
        if tid is None:
            return False
        track = self._timeline_widget.state.track_by_id(tid)
        if track is None or track.beat_grid is None:
            return False
        if track.beat_grid.slip_offset_frames == 0:
            return False
        grid = self._timeline_widget.controller.set_beatgrid_slip(tid, 0, record_undo=True)
        self._timeline_widget.beatgrid_slipped.emit(tid, grid.slip_offset_frames)
        self._timeline_widget.manifest_changed.emit(self._timeline_widget.manifest)
        self._timeline_widget.undo_state_changed.emit(
            self._timeline_widget.controller.undo_stack.can_undo,
            self._timeline_widget.controller.undo_stack.can_redo,
        )
        self._timeline_widget.request_draw()
        self.statusBar().showMessage(f"Reset {tid} beatgrid slip to 0.", 3000)
        return True

    # -- Adding Tracks & Drag-and-Drop onto Timeline --

    def add_track_to_timeline(
        self,
        track: SourceTrackRef,
        *,
        stem_kind: StemKind = StemKind.FULL_MIX,
        timeline_offset_frames: int | None = None,
    ) -> StemClip:
        """Add ``track`` (reusing existing track_id if already present) and create a clip."""
        manifest = self._timeline_widget.manifest
        existing_track = next(
            (
                t
                for t in manifest.tracks
                if t.audio_sha256 == track.audio_sha256 or t.track_id == track.track_id
            ),
            None,
        )
        if existing_track is not None:
            target_track = existing_track
            next_tracks = manifest.tracks
        else:
            # Ensure unique track_id if another track somehow collides
            existing_tids = {t.track_id for t in manifest.tracks}
            resolved_tid = track.track_id
            suffix = 2
            while resolved_tid in existing_tids:
                resolved_tid = f"{track.track_id}-{suffix}"
                suffix += 1
            target_track = (
                track if resolved_tid == track.track_id else replace(track, track_id=resolved_tid)
            )
            next_tracks = (*manifest.tracks, target_track)

        offset = (
            self._timeline_widget.state.playhead_frame
            if timeline_offset_frames is None
            else max(0, int(timeline_offset_frames))
        )
        clip = create_clip_for_track(
            target_track,
            stem_kind=stem_kind,
            timeline_offset_frames=offset,
            existing_clip_ids={c.clip_id for c in manifest.clips},
        )
        updated_manifest = replace(
            manifest,
            tracks=next_tracks,
            clips=(*manifest.clips, clip),
        )
        self._commit_manifest_edit(
            updated_manifest,
            f"Add {target_track.original_filename} ({stem_kind.value})",
        )
        self._timeline_widget.controller.set_selected_clip(clip.clip_id)
        self._timeline_widget.clip_selected.emit(clip.clip_id)
        self._timeline_widget.request_draw()
        self.statusBar().showMessage(
            f"Added {target_track.original_filename} as {stem_kind.value} at frame {offset:,}.",
            3500,
        )
        return clip

    def _snap_drop_x_to_frame(self, drop_x_px: float) -> int:
        state = self._timeline_widget.state
        raw_frame = max(0, round(state.viewport.x_to_frame(drop_x_px)))
        ref = state.reference_track()
        if ref is None or ref.beat_grid is None:
            return raw_frame
        ref_offset = state.reference_clip_offset_frames(ref.track_id)
        snapped, _guide = snap_timeline_frame(
            raw_frame,
            ref.beat_grid,
            ref.phrases,
            state.viewport,
            state.snap_config,
            ref_clip_offset_frames=ref_offset,
            fine_nudge=False,
        )
        return snapped

    def _on_library_track_add(self, track: object, stem_kind: object) -> None:
        if isinstance(track, SourceTrackRef) and isinstance(stem_kind, StemKind):
            self.add_track_to_timeline(track, stem_kind=stem_kind)

    def _on_library_tracks_dropped(self, items: object, drop_x_px: float) -> None:
        if self._disposed or not isinstance(items, (tuple, list)):
            return
        drop_frame = self._snap_drop_x_to_frame(drop_x_px)
        for item in items:
            if not isinstance(item, dict):
                continue
            sha = item.get("audio_sha256")
            if not isinstance(sha, str):
                continue
            track = self._library_dock.model.track_by_sha256(sha)
            if track is None and self._store is not None and not self._store.is_closed:
                with contextlib.suppress(MashupStudioError):
                    track = self._store.get_track(sha)
            if track is not None:
                self.add_track_to_timeline(
                    track,
                    stem_kind=StemKind.FULL_MIX,
                    timeline_offset_frames=drop_frame,
                )

    def _on_os_files_dropped(self, paths: object, drop_x_px: float) -> None:
        if self._disposed or not isinstance(paths, (tuple, list)):
            return
        drop_frame = self._snap_drop_x_to_frame(drop_x_px)
        for raw_path in paths:
            if not isinstance(raw_path, Path) or not raw_path.is_file():
                continue
            if raw_path.suffix.lower() == PROJECT_FILE_EXTENSION:
                self.open_project(raw_path)
                return
            if raw_path.suffix.lower() in SUPPORTED_AUDIO_DROP_EXTENSIONS:
                self.import_audio_file_to_timeline(raw_path, timeline_offset_frames=drop_frame)

    def import_audio_file_to_timeline(
        self,
        audio_path: Path,
        *,
        stem_kind: StemKind = StemKind.FULL_MIX,
        timeline_offset_frames: int | None = None,
    ) -> StemClip | None:
        """Decode an OS audio file sample-exactly, persist in library store, and add to timeline."""
        if self._disposed:
            return None
        target_sr = self._timeline_widget.manifest.sample_rate_hz
        try:
            decoded = decode_audio_file(audio_path, target_sample_rate_hz=target_sr)
        except MashupStudioError as err:
            self.statusBar().showMessage(f"Audio import failed: {err}", 5000)
            return None

        track = SourceTrackRef(
            track_id=f"track-{decoded.source_sha256[:8]}",
            audio_sha256=decoded.source_sha256,
            original_filename=audio_path.name,
            duration_frames=decoded.total_frames,
            sample_rate_hz=decoded.sample_rate_hz,
            channels=min(2, decoded.channels),
        )
        if self._store is not None and not self._store.is_closed:
            with contextlib.suppress(MashupStudioError):
                rec = self._store.upsert_track(track)
                self._library_dock.model.upsert_record(rec)
                self._library_dock.update_count_label()
        else:
            self._library_dock.model.upsert_record(track)
            self._library_dock.update_count_label()

        clip = self.add_track_to_timeline(
            track,
            stem_kind=stem_kind,
            timeline_offset_frames=timeline_offset_frames,
        )
        self.register_track_stem_audio(clip.track_id, clip.stem_kind, decoded.audio)
        self.register_clip_audio(clip.clip_id, decoded.audio)
        return clip

    # -- .mashup Project File Operations --

    def new_project(self, *, title: str = "Untitled Mashup") -> MashupProjectManifest:
        """Reset workspace to a clean Track-B empty project."""
        self.stop_playback()
        self._transport_dock.finish_active_slider_transactions()
        manifest = create_default_project_manifest(title=title)
        self._project_path = None
        self._clip_audio_buffers.clear()
        self._track_stem_audio_buffers.clear()
        self._timeline_widget.controller.set_selected_clip(None)
        self._timeline_widget.set_manifest(manifest, reset_undo=True, record_undo=False)
        self._update_window_title()
        self.statusBar().showMessage("Created new mashup project.", 3000)
        return manifest

    def open_project(self, path: Path) -> bool:
        """Load a non-destructive ``.mashup`` manifest with safe error handling."""
        try:
            loaded = self._manifest_store.load(path)
        except ManifestSerializationError as err:
            self.statusBar().showMessage(f"Failed to open {path.name}: {err}", 6000)
            return False

        self.stop_playback()
        self._transport_dock.finish_active_slider_transactions()
        self._project_path = path
        self._clip_audio_buffers.clear()
        self._track_stem_audio_buffers.clear()
        self._timeline_widget.controller.set_selected_clip(None)
        self._timeline_widget.set_manifest(loaded, reset_undo=True, record_undo=False)
        if loaded.clips:
            first_cid = loaded.clips[0].clip_id
            self._timeline_widget.controller.set_selected_clip(first_cid)
            self._timeline_widget.clip_selected.emit(first_cid)
        self._timeline_widget.zoom_to_fit()
        self._update_window_title()
        self.statusBar().showMessage(f"Opened project: {path.name}", 4000)
        return True

    def open_project_dialog(self) -> bool:
        picked, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Mashup Project",
            str(self._project_path.parent) if self._project_path else "",
            "Mashup Studio Projects (*.mashup);;JSON Files (*.json);;All Files (*)",
        )
        if not picked:
            return False
        return self.open_project(Path(picked))

    def save_project(self, path: Path | None = None) -> bool:
        """Atomically save the active project manifest to ``path`` or current project path."""
        target = path if path is not None else self._project_path
        if target is None:
            return self.save_project_as_dialog()
        try:
            self._manifest_store.save(self._timeline_widget.manifest, target)
        except ManifestSerializationError as err:
            self.statusBar().showMessage(f"Failed to save {target.name}: {err}", 6000)
            return False
        self._project_path = target
        self._update_window_title()
        self.statusBar().showMessage(f"Saved project: {target.name}", 4000)
        return True

    def save_project_as_dialog(self) -> bool:
        picked, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Mashup Project As",
            str(self._project_path) if self._project_path else "session.mashup",
            "Mashup Studio Projects (*.mashup);;All Files (*)",
        )
        if not picked:
            return False
        target = Path(picked)
        if not target.suffix:
            target = target.with_suffix(PROJECT_FILE_EXTENSION)
        return self.save_project(target)

    # -- Export Dialog --

    def create_export_dialog(
        self,
        *,
        default_output_dir: Path | None = None,
        audio_provider: Callable[
            [MashupProjectManifest],
            NDArray[np.float32]
            | tuple[NDArray[np.float32], Mapping[StemKind, NDArray[np.float32]] | None],
        ]
        | None = None,
        masterer: LoudnessMasterer | None = None,
        stem_muxer: StemContainerMuxer | None = None,
        export_runner: Callable[..., ExportResult] | None = None,
        file_picker: Callable[[Path, ExportAudioFormat], Path | None] | None = None,
    ) -> ExportMashupDialog:
        """Construct an :class:`ExportMashupDialog` pre-populated from the active manifest."""
        resolved_dir = (
            default_output_dir
            if default_output_dir is not None
            else (self._project_path.parent if self._project_path is not None else None)
        )
        resolved_provider = (
            audio_provider if audio_provider is not None else self._default_export_audio_provider
        )
        return ExportMashupDialog(
            self._timeline_widget.manifest,
            default_output_dir=resolved_dir,
            audio_provider=resolved_provider,
            masterer=masterer,
            stem_muxer=stem_muxer,
            export_runner=export_runner,
            file_picker=file_picker,
            parent=self,
        )

    def open_export_dialog(
        self,
        *,
        default_output_dir: Path | None = None,
        audio_provider: Callable[
            [MashupProjectManifest],
            NDArray[np.float32]
            | tuple[NDArray[np.float32], Mapping[StemKind, NDArray[np.float32]] | None],
        ]
        | None = None,
        masterer: LoudnessMasterer | None = None,
        stem_muxer: StemContainerMuxer | None = None,
        export_runner: Callable[..., ExportResult] | None = None,
        file_picker: Callable[[Path, ExportAudioFormat], Path | None] | None = None,
    ) -> int:
        """Open the modal :class:`ExportMashupDialog` and clean up with ``deleteLater()``."""
        dlg = self.create_export_dialog(
            default_output_dir=default_output_dir,
            audio_provider=audio_provider,
            masterer=masterer,
            stem_muxer=stem_muxer,
            export_runner=export_runner,
            file_picker=file_picker,
        )
        try:
            code = int(dlg.exec())
            if dlg.last_result is not None:
                self.statusBar().showMessage(
                    f"Exported {dlg.last_result.output_path.name} "
                    f"({dlg.last_result.audio_format.value}).",
                    5000,
                )
            return code
        finally:
            dlg.deleteLater()

    # -- Model Manager Dialog --

    def create_model_manager_dialog(
        self,
        *,
        file_picker: Callable[[ModelCatalogEntry], Path | None] | None = None,
        downloader: ModelDownloader | None = None,
    ) -> ModelManagerDialog:
        """Construct a :class:`ModelManagerDialog` backed by this window's ``ModelManager``."""
        return ModelManagerDialog(
            self._model_manager,
            file_picker=file_picker,
            downloader=downloader,
            parent=self,
        )

    def open_model_manager(self) -> int:
        dlg = self.create_model_manager_dialog()
        result = dlg.exec()
        self._model_manager = dlg.model_manager
        return int(result)

    # -- Keyboard Handling & Bullet-Proof Resource Teardown --

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if not self._disposed:
            if event.key() == QtCore.Qt.Key.Key_Escape and (
                self._transport_dock.has_active_slider_transaction()
                or self._timeline_widget.controller.undo_stack.in_transaction
            ):
                self._on_slider_txn_cancelled()
                event.accept()
                return
            if event.key() == QtCore.Qt.Key.Key_Space and not event.isAutoRepeat():
                focused = QtWidgets.QApplication.focusWidget()
                if focused is not self._timeline_widget and not _is_text_or_value_input(focused):
                    self.toggle_play_pause()
                    event.accept()
                    return
        super().keyPressEvent(event)

    def dispose(self) -> None:
        """Idempotently release timers, workers, mixer, GPU timeline, mipmaps, and SQLite store."""
        if self._disposed:
            return
        self._disposed = True
        self._is_playing = False

        # 1. Stop timers first so no ticks fire into tearing-down subsystems
        self._playhead_timer.stop()

        # 2. Close (or cancel) background mipmap worker pool before clearing/closing mipmaps
        if self._mipmap_worker is not None:
            if self._owns_mipmap_worker:
                with contextlib.suppress(Exception):
                    self._mipmap_worker.close(cancel_active=True)
            else:
                with contextlib.suppress(Exception):
                    self._mipmap_worker.cancel_all()

        # 3. Stop/close real-time audio mixer
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(Exception):
                self._mixer.pause()
            if self._mixer_stream_active:
                with contextlib.suppress(Exception):
                    self._mixer.stop_audio_stream()
                with contextlib.suppress(Exception):
                    self._mixer.stop_feeder()
            if self._owns_mixer:
                with contextlib.suppress(Exception):
                    self._mixer.close()
        self._mixer_stream_active = False

        # 4. Detach mipmaps & dispose WebGPU timeline before unmapping .msmp handles
        with contextlib.suppress(Exception):
            self._timeline_widget.clear_mipmaps()
        with contextlib.suppress(Exception):
            self._timeline_widget.dispose()

        # 5. Close owned MemoryMappedMipmap file handles and drop cached export buffers
        for mm in self._owned_mipmaps:
            with contextlib.suppress(Exception):
                mm.close()
        self._owned_mipmaps.clear()
        self._clip_audio_buffers.clear()
        self._track_stem_audio_buffers.clear()

        # 6. Close owned SQLite TrackAnalysisStore
        if self._owns_store and self._store is not None:
            with contextlib.suppress(Exception):
                self._store.close()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.dispose()
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Offscreen Full-Window Composited Screenshot Helper
# ---------------------------------------------------------------------------


def capture_window_screenshot(window: MashupMainWindow, output_path: Path) -> Path:
    """Grab ``window`` and composite live offscreen WebGPU RGB waveforms into PNG."""
    app = QtWidgets.QApplication.instance()
    if isinstance(app, QtWidgets.QApplication):
        app.processEvents()
        app.processEvents()

    pixmap = window.grab()
    tw = window.timeline_widget
    tw_w = max(1, tw.width())
    tw_h = max(1, tw.height())
    dpr = max(1.0, float(pixmap.devicePixelRatio()))

    rgba = tw.render_offscreen_rgba(width=tw_w, height=tw_h, pixel_ratio=dpr)
    rgba_contig = np.ascontiguousarray(rgba, dtype=np.uint8)
    img_h, img_w, _ = rgba_contig.shape
    raw_bytes = rgba_contig.tobytes()
    qimg = QtGui.QImage(
        raw_bytes,
        img_w,
        img_h,
        img_w * 4,
        QtGui.QImage.Format.Format_RGBA8888,
    ).copy()
    qimg.setDevicePixelRatio(dpr)

    top_left = tw.mapTo(window, QtCore.QPoint(0, 0))
    painter = QtGui.QPainter(pixmap)
    try:
        painter.drawImage(top_left, qimg)
    finally:
        painter.end()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved = pixmap.save(str(output_path), "PNG")
    if not saved:
        raise MashupStudioError(f"Failed to save window screenshot PNG to {output_path}.")
    return output_path


__all__ = [
    "ALL_CAMELOT_KEYS",
    "PLAYHEAD_TIMER_INTERVAL_MS",
    "PROJECT_FILE_EXTENSION",
    "STUDIO_DARK_QSS",
    "SUPPORTED_AUDIO_DROP_EXTENSIONS",
    "AtomicProjectManifestStore",
    "DemoShowcaseWorkspace",
    "ExportMashupDialog",
    "HarmonicMatchBadgeWidget",
    "HarmonicMatchDock",
    "MashupMainWindow",
    "ModelManagerDialog",
    "TimelineWorkspaceWidget",
    "TrackLibraryDock",
    "TransportIsolatorDock",
    "apply_studio_dark_palette",
    "build_demo_showcase_workspace",
    "capture_window_screenshot",
    "create_clip_for_track",
    "create_default_project_manifest",
    "create_demo_showcase_workspace",
    "format_playhead_readout",
]
