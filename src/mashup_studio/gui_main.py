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
import sqlite3
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import shiboken6
import soundfile
from PySide6 import QtCore, QtGui, QtWidgets
from scipy import signal as sp_signal

from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.contracts import (
    DEFAULT_CONCERT_PITCH_HZ,
    DEFAULT_EXPORT_TARGET_LUFS,
    DEFAULT_SAMPLE_RATE_HZ,
    DEFAULT_TRUE_PEAK_CEILING_DBTP,
    DEFAULT_VOCAL_HPF_HZ,
    LUFS_GATE_FLOOR,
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
    CueKind,
    CueMarker,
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
    StemCacheKey,
    StemClip,
    StemContainerMuxer,
    StemKind,
    StemMuxCodec,
    StemSeparationParams,
    TempoAutomationPoint,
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
    ModelCatalogColumn,
    ModelCatalogTableModel,
    ModelStatusKind,
    TrackLibraryColumn,
    TrackLibraryFilterProxyModel,
    TrackLibraryTableModel,
    decode_track_mime_payload,
)
from mashup_studio.gui_widgets import (
    BipolarDbSlider,
    CamelotBadgeDelegate,
    CamelotWheelWidget,
    CommandPaletteItem,
    IsolatorCurveWidget,
    StereoLevelMeterWidget,
    StudioComboBox,
    StudioCommandPaletteDialog,
    StudioToastOverlay,
    TapTempoTracker,
    TimelineMinimapBar,
)
from mashup_studio.mastering import PyloudnormMasterer
from mashup_studio.mipmap import (
    BackgroundMipmapWorker,
    BesselRgbMipmapBuilder,
    MemoryMappedMipmap,
    MipmapCacheKey,
    MipmapCacheStore,
)
from mashup_studio.mir_harmony import HpcpKeyDetector
from mashup_studio.mir_rhythm import (
    BeatThisBackend,
    BeatThisTracker,
    GridMultiplier,
    _downmix_multichannel_to_stereo,
    apply_grid_multiplier,
    decode_audio_file,
    fold_beat_grid_to_preset,
)
from mashup_studio.mixer import (
    VOCAL_SIDECHAIN_KINDS,
    AudioDeviceInfo,
    MashupMixer,
    list_audio_devices,
    write_stem_memmap,
)
from mashup_studio.model_manager import (
    BEAT_THIS_TRAINING_DATA_NOTE,
    BUILTIN_MODEL_CATALOG,
    GPL_EXTERNAL_DATA_NOTICE,
    RECOMMENDED_PACK_MODEL_IDS,
    UNSTATED_COMMERCIAL_VERIFY_NOTICE,
    UVR_MANDATORY_CREDIT,
    ModelCatalogEntry,
    ModelDownloader,
    ModelManager,
    ModelTask,
    compute_streaming_sha256,
)
from mashup_studio.phrase_align import (
    AllInOnePhraseSegmenter,
    _extract_single_stem_100fps_spec,
    _predict_dsp_phrases,
    snap_phrases_to_downbeats,
)
from mashup_studio.sep_worker import (
    DiskStemCacheStore,
    JobState,
    OverlapMode,
    SeparationCancelledError,
    SeparationJob,
    SubprocessStemSeparator,
)
from mashup_studio.stem_post import (
    apply_wiener_bleed_gate,
    subtract_vocal_phase_exact,
)
from mashup_studio.storage import TrackAnalysisRecord, TrackAnalysisStore
from mashup_studio.stretch import SignalsmithStretcher, build_constant_tempo_time_map
from mashup_studio.timeline_state import (
    FOUR_STEM_ORDER,
    ClipTimeMap,
    LaneDisplayMode,
    TimelineInteractionMode,
    TimelineState,
    TimelineViewport,
    master_beat_to_timeline_frame,
    snap_timeline_frame,
    timeline_frames_to_master_beats,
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
    {".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3", ".m4a", ".aac", ".mp4"}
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
    background-color: #0B0D12;
    color: #E8EEF8;
    font-family: "Inter", "Segoe UI", "DejaVu Sans", sans-serif;
    font-size: 12px;
}
QMenuBar {
    background-color: #0E1118;
    color: #CBD5E1;
    border-bottom: 1px solid #1E2433;
    padding: 3px 8px;
}
QMenuBar::item {
    padding: 4px 10px;
    border-radius: 5px;
    background: transparent;
}
QMenuBar::item:selected {
    background-color: #1D2538;
    color: #F8FAFC;
}
QMenu {
    background-color: #141925;
    color: #E8EEF8;
    border: 1px solid #2A344B;
    border-radius: 6px;
    padding: 4px;
}
QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #21304D;
    color: #FFFFFF;
}
QMenu::separator {
    height: 1px;
    background: #242D42;
    margin: 4px 8px;
}
QToolBar {
    background-color: #10141D;
    border-bottom: 1px solid #1F2637;
    spacing: 2px;
    padding: 4px 4px;
}
QToolBar::separator {
    width: 1px;
    background: #232B3E;
    margin: 4px 1px;
}
QToolButton {
    background-color: #171D2B;
    color: #E2E8F0;
    border: 1px solid #273147;
    border-radius: 6px;
    padding: 3px 4px;
    font-size: 11px;
    font-weight: 600;
}
QToolButton:hover {
    background-color: #212A3E;
    border-color: #415278;
    color: #FFFFFF;
}
QToolButton:pressed {
    background-color: #121722;
}
QToolButton#qt_toolbar_ext_button {
    background-color: #1B2232;
    border: 1px solid #33415E;
    border-radius: 5px;
    padding: 2px 4px;
    min-width: 18px;
}
QToolButton#ExportToolButton {
    background-color: #164E63;
    border-color: #0EA5E9;
    color: #F0F9FF;
}
QToolButton#ExportToolButton:hover {
    background-color: #0E7490;
    border-color: #38BDF8;
    color: #FFFFFF;
}
QToolButton#StemsToolButton {
    background-color: #2E1A47;
    border-color: #8B5CF6;
    color: #EDE9FE;
}
QToolButton#StemsToolButton:hover {
    background-color: #3B215C;
    border-color: #A78BFA;
    color: #FFFFFF;
}
QToolButton#CommandPaletteButton {
    background-color: #0E1422;
    border: 1px solid #2A3854;
    color: #93C5FD;
    padding: 3px 6px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    font-weight: 700;
}
QToolButton#CommandPaletteButton:hover {
    background-color: #162238;
    border-color: #38BDF8;
    color: #F8FAFC;
}
QFrame#StudioToastCard {
    background-color: rgba(15, 21, 34, 245);
    border: 1px solid #2C3A57;
    border-left: 3px solid #38BDF8;
    border-radius: 8px;
}
QFrame#StudioToastCard[severity="ok"] {
    border-left-color: #34D399;
}
QFrame#StudioToastCard[severity="warn"] {
    border-left-color: #FBBF24;
}
QFrame#StudioToastCard[severity="error"] {
    border-left-color: #F87171;
}
QLabel#ToastMessage {
    color: #F1F5F9;
    font-size: 11px;
    font-weight: 600;
}
QLabel#KeycapPill {
    background-color: #0A0E17;
    color: #7DD3FC;
    border: 1px solid #2A3752;
    border-bottom: 2px solid #1E293E;
    border-radius: 5px;
    padding: 3px 8px;
    min-height: 18px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 10px;
    font-weight: 700;
}
QLabel#PhrasePill {
    background-color: #141C2B;
    color: #7DD3FC;
    border: 1px solid #283A57;
    border-radius: 5px;
    padding: 2px 7px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.4px;
}
QLabel#TuningChip {
    background-color: #132333;
    color: #38BDF8;
    border: 1px solid #1D4E6B;
    border-radius: 4px;
    padding: 1px 5px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 9px;
    font-weight: 800;
}
QLabel#TuningChip[detuned="true"] {
    background-color: #0D2D21;
    color: #34D399;
    border-color: #10B981;
}
QLabel#WorkflowStepPill {
    background-color: #131B2C;
    color: #93C5FD;
    border: 1px solid #243350;
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 10px;
    font-weight: 700;
}
QLabel#ReadinessPill {
    background-color: #0D281F;
    color: #6EE7B7;
    border: 1px solid #10B981;
    border-radius: 9px;
    padding: 2px 9px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 10px;
    font-weight: 700;
}
QLabel#ReadinessPill[muted="true"] {
    background-color: #171E2C;
    color: #94A3B8;
    border-color: #2C374F;
}
QPushButton#ReadyPackButton {
    background-color: #0D2D21;
    border-color: #10B981;
    color: #A7F3D0;
}
QPushButton#ReadyPackButton:hover {
    background-color: #11402F;
    border-color: #34D399;
    color: #FFFFFF;
}
QPushButton#TelemetryButton {
    background-color: #131926;
    color: #94A3B8;
    border: 1px solid #222B3F;
    border-radius: 4px;
    padding: 1px 7px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 10px;
    font-weight: 600;
}
QPushButton#TelemetryButton:hover {
    background-color: #1D283E;
    border-color: #38BDF8;
    color: #F8FAFC;
}
QPushButton#TelemetryButton[ready="true"] {
    background-color: #0E2B22;
    color: #6EE7B7;
    border-color: #10B981;
}
QLabel#ExportSummaryBar {
    background-color: #111827;
    color: #BAE6FD;
    border: 1px solid #1E3A5F;
    border-radius: 5px;
    padding: 3px 8px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 10px;
    font-weight: 600;
}
QLabel#TelemetryPill {
    background-color: #131926;
    color: #94A3B8;
    border: 1px solid #222B3F;
    border-radius: 4px;
    padding: 1px 6px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 10px;
    font-weight: 600;
}
QLabel#TelemetryPill[active="true"] {
    background-color: #0E2B22;
    color: #34D399;
    border-color: #10B981;
}
QPushButton#LoopButton:checked {
    background-color: #0D3529;
    border-color: #10B981;
    color: #6EE7B7;
}
QPushButton#PresetChip {
    background-color: #151C2B;
    color: #94A3B8;
    border: 1px solid #27324A;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 700;
}
QPushButton#PresetChip:hover {
    background-color: #1F2A40;
    border-color: #38BDF8;
    color: #F8FAFC;
}
QPushButton#PresetChip:checked {
    background-color: #12324B;
    border-color: #38BDF8;
    color: #E0F2FE;
}
QFrame#BrandBadge {
    background-color: #131926;
    border: 1px solid #253048;
    border-radius: 7px;
}
QLabel#BrandTitle {
    color: #F8FAFC;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.5px;
}
QLabel#TrackBPill {
    background-color: #0F293A;
    color: #38BDF8;
    border: 1px solid #1D4E6B;
    border-radius: 9px;
    padding: 1px 5px;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.3px;
}
QCheckBox {
    color: #DCE4F0;
    spacing: 7px;
}
QCheckBox:hover {
    color: #FFFFFF;
}
QCheckBox:disabled {
    color: #64748B;
}
QDockWidget {
    color: #E8EEF8;
    font-weight: 700;
    titlebar-close-icon: none;
}
QDockWidget::title {
    background-color: #121620;
    border-bottom: 1px solid #1E2536;
    padding: 7px 11px;
    text-align: left;
    color: #CBD5E1;
    font-size: 11px;
    letter-spacing: 0.5px;
}
QWidget#DockContent, QFrame#PanelCard {
    background-color: #10131B;
}
QScrollArea#DockScrollArea {
    background-color: #10131B;
    border: none;
}
QScrollArea#DockScrollArea > QWidget > QWidget {
    background-color: #10131B;
}
QScrollArea#DialogBodyScroll {
    background-color: #0B0D12;
    border: none;
}
QScrollArea#DialogBodyScroll > QWidget > QWidget {
    background-color: #0B0D12;
}
QFrame#SectionCard {
    background-color: #151A25;
    border: 1px solid #232B3E;
    border-radius: 8px;
}
QFrame#DialogHeaderBanner {
    background-color: #131926;
    border: 1px solid #24304A;
    border-radius: 8px;
}
QLabel#DialogHeaderTitle {
    color: #F8FAFC;
    font-size: 14px;
    font-weight: 700;
}
QFrame#TimelineToolbar {
    background-color: #121620;
    border-bottom: 1px solid #1F2637;
}
QFrame#TimelineToolbar QPushButton {
    padding: 3px 6px;
    font-size: 11px;
}
QFrame#TimelineToolbar QComboBox {
    padding: 2px 20px 2px 6px;
    font-size: 11px;
}
QLabel {
    color: #DCE4F0;
}
QLabel#MutedLabel {
    color: #8B9BB4;
    font-size: 11px;
}
QLabel#SectionTitle {
    color: #7DD3FC;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.9px;
}
QLabel#CountPill {
    background-color: #182032;
    color: #93C5FD;
    border: 1px solid #283550;
    border-radius: 9px;
    padding: 1px 8px;
    font-size: 10px;
    font-weight: 700;
}
QLabel#PlayheadLcd {
    background-color: #080A0F;
    color: #38BDF8;
    border: 1px solid #22304A;
    border-radius: 6px;
    padding: 2px 3px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 10px;
    font-weight: 700;
}
QLabel#DbReadout {
    color: #CBD5E1;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    font-weight: 600;
}
QLabel#DbReadout[killed="true"] {
    color: #F87171;
    font-weight: 800;
}
QLabel#KeyPill {
    background-color: #1B2335;
    color: #F1F5F9;
    border: 1px solid #303D59;
    border-radius: 6px;
    padding: 3px 6px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    font-weight: 700;
}
QLabel#KeyPill[role="target"] {
    background-color: #0F2A3A;
    color: #7DD3FC;
    border-color: #0284C7;
}
QLabel#KeyPill[role="applied_ok"] {
    background-color: #0D2D21;
    color: #6EE7B7;
    border-color: #10B981;
}
QLabel#KeyPill[role="applied_warn"] {
    background-color: #33220B;
    color: #FCD34D;
    border-color: #D97706;
}
QLabel#KeyPill[role="applied_split"] {
    background-color: #38141D;
    color: #FCA5A5;
    border-color: #E11D48;
}
QLabel#KeyPill[role="neutral"] {
    background-color: #171D2B;
    color: #94A3B8;
    border-color: #2B364F;
}
QWidget#HarmonicBadgeRoot QPushButton {
    padding: 4px 6px;
}
QLabel#ExportKeyPill {
    background-color: #0F293B;
    color: #7DD3FC;
    border: 1px solid #1E547A;
    border-radius: 6px;
    padding: 4px 10px;
    font-family: "JetBrains Mono", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    font-weight: 700;
}
QFrame#HarmonicBadgeBanner[tier="optimal"] {
    background-color: #0B2A1E;
    border: 1px solid #10B981;
    border-left: 4px solid #34D399;
    border-radius: 8px;
}
QFrame#HarmonicBadgeBanner[tier="caution"] {
    background-color: #31210A;
    border: 1px solid #D97706;
    border-left: 4px solid #FBBF24;
    border-radius: 8px;
}
QFrame#HarmonicBadgeBanner[tier="split"] {
    background-color: #361119;
    border: 1px solid #DC2626;
    border-left: 4px solid #F87171;
    border-radius: 8px;
}
QFrame#HarmonicBadgeBanner[tier="unassigned"] {
    background-color: #161B27;
    border: 1px solid #2E384E;
    border-left: 4px solid #64748B;
    border-radius: 8px;
}
QLabel#HarmonicBadgeTitle {
    font-size: 12px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: 0.2px;
}
QLabel#HarmonicBadgeSummary {
    font-size: 11px;
    color: #DCE4F0;
}
QLabel#FormantLockBadge {
    background-color: #78350F;
    color: #FEF3C7;
    border: 1px solid #F59E0B;
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.4px;
}
QFrame#UvrCreditBanner {
    background-color: #10263A;
    border: 1px solid #0EA5E9;
    border-left: 4px solid #38BDF8;
    border-radius: 8px;
}
QFrame#ModelStatusBanner[severity="info"],
QFrame#ExportStatusBanner[severity="info"],
QFrame#StemStatusBanner[severity="info"] {
    background-color: #122133;
    border: 1px solid #0284C7;
    border-radius: 6px;
}
QFrame#ModelStatusBanner[severity="ok"],
QFrame#ExportStatusBanner[severity="ok"],
QFrame#StemStatusBanner[severity="ok"] {
    background-color: #0B2A1E;
    border: 1px solid #10B981;
    border-radius: 6px;
}
QFrame#ModelStatusBanner[severity="error"],
QFrame#ExportStatusBanner[severity="error"],
QFrame#StemStatusBanner[severity="error"] {
    background-color: #361119;
    border: 1px solid #EF4444;
    border-radius: 6px;
}
QFrame#WarnNoticeCard {
    background-color: #2A1D0A;
    border: 1px solid #D97706;
    border-left: 4px solid #F59E0B;
    border-radius: 8px;
}
QFrame#EmptyStateCard {
    background-color: rgba(18, 24, 38, 242);
    border: 1px solid #2A3B5E;
    border-top: 2px solid #38BDF8;
    border-radius: 12px;
}
QLabel#EmptyStateTitle {
    color: #F8FAFC;
    font-size: 16px;
    font-weight: 800;
    letter-spacing: 0.3px;
}
QLabel#EmptyStateSubtitle {
    color: #94A3B8;
    font-size: 12px;
}
QLabel#EmptyStateHint {
    color: #64748B;
    font-size: 11px;
}
QFrame#EmptyStateCard QPushButton {
    padding: 6px 10px;
    font-size: 11px;
}
QPushButton {
    background-color: #1B2232;
    color: #E6EDF7;
    border: 1px solid #2D3852;
    border-radius: 6px;
    padding: 5px 11px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #253048;
    border-color: #475A82;
    color: #FFFFFF;
}
QPushButton:pressed {
    background-color: #141A26;
}
QPushButton:disabled {
    background-color: #131722;
    color: #55637A;
    border-color: #1F2536;
}
QPushButton#PrimaryButton {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}
QPushButton#PrimaryButton:hover {
    background-color: #1D4ED8;
    border-color: #60A5FA;
}
QPushButton#PrimaryButton:disabled {
    background-color: #17233B;
    border-color: #233252;
    color: #64748B;
}
QPushButton#SplitHighlightButton {
    background-color: #7F1D1D;
    border-color: #EF4444;
    color: #FEF2F2;
}
QPushButton#SplitHighlightButton:hover {
    background-color: #991B1B;
    border-color: #F87171;
    color: #FFFFFF;
}
QPushButton#MiniActionButton {
    background-color: #171D2A;
    border-color: #2A344B;
    color: #94A3B8;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#MiniActionButton:hover {
    background-color: #222B3F;
    border-color: #435478;
    color: #F8FAFC;
}
QPushButton#PlayButton {
    background-color: #152822;
    border-color: #1F513F;
    color: #A7F3D0;
}
QPushButton#PlayButton:hover {
    background-color: #1A382E;
    border-color: #10B981;
    color: #FFFFFF;
}
QPushButton#PlayButton:checked {
    background-color: #059669;
    border-color: #34D399;
    color: #FFFFFF;
}
QPushButton#KillButton {
    background-color: #24161C;
    border-color: #5A2733;
    color: #FCA5A5;
    padding: 3px 8px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.4px;
}
QPushButton#KillButton:hover {
    background-color: #351C24;
    border-color: #B91C1C;
    color: #FEE2E2;
}
QPushButton#KillButton:checked {
    background-color: #DC2626;
    border-color: #F87171;
    color: #FFFFFF;
}
QPushButton#MuteButton {
    font-weight: 800;
    padding: 3px 0px;
}
QPushButton#MuteButton:checked {
    background-color: #D97706;
    border-color: #FBBF24;
    color: #FFFFFF;
}
QPushButton#SoloButton {
    font-weight: 800;
    padding: 3px 0px;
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
    background-color: #0B0E14;
    color: #F1F5F9;
    border: 1px solid #263047;
    border-radius: 6px;
    padding: 4px 8px;
    selection-background-color: #2563EB;
    selection-color: #FFFFFF;
}
QComboBox {
    combobox-popup: 0;
    padding-right: 24px;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border: none;
    background: transparent;
}
QComboBox::down-arrow {
    image: none;
    width: 0px;
    height: 0px;
}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {
    border-color: #3B4B6E;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {
    border-color: #38BDF8;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    background-color: #10141E;
    color: #55637A;
    border-color: #1E2536;
}
QComboBox QAbstractItemView {
    background-color: #121724;
    color: #F1F5F9;
    border: 1px solid #334466;
    border-radius: 6px;
    padding: 3px;
    selection-background-color: #1E3A5F;
    selection-color: #FFFFFF;
    outline: none;
}
QComboBox QAbstractItemView::item {
    min-height: 24px;
    padding: 3px 10px;
    border-radius: 4px;
}
QComboBox QAbstractItemView::item:hover {
    background-color: #1B2740;
    color: #F8FAFC;
}
QComboBox QAbstractItemView::item:selected {
    background-color: #1E3A5F;
    color: #FFFFFF;
}
QTableView {
    background-color: #0B0E14;
    alternate-background-color: #101520;
    color: #E2E8F0;
    gridline-color: #1B2233;
    border: 1px solid #232B3E;
    border-radius: 6px;
    selection-background-color: #1D3B66;
    selection-color: #FFFFFF;
    outline: none;
}
QTableView::item {
    padding: 2px 3px;
}
QTableView::item:hover {
    background-color: #182235;
}
QHeaderView::section {
    background-color: #141925;
    color: #94A3B8;
    border: none;
    border-right: 1px solid #21293C;
    border-bottom: 1px solid #253048;
    padding: 5px 4px;
    font-weight: 700;
    font-size: 11px;
}
QHeaderView::section:hover {
    background-color: #1B2233;
    color: #E2E8F0;
}
QScrollBar:vertical {
    background: #111622;
    width: 10px;
    margin: 0px;
    border-left: 1px solid #1D263A;
    border-radius: 0px;
}
QScrollBar::handle:vertical {
    background: #4E638B;
    border: 1px solid #637CAE;
    min-height: 30px;
    margin: 2px 1px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #6B85B8;
    border-color: #84A0D6;
}
QScrollBar::handle:vertical:pressed {
    background: #38BDF8;
    border-color: #7DD3FC;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
}
QScrollBar:horizontal {
    background: #111622;
    height: 10px;
    margin: 0px;
    border-top: 1px solid #1D263A;
    border-radius: 0px;
}
QScrollBar::handle:horizontal {
    background: #4E638B;
    border: 1px solid #637CAE;
    min-width: 30px;
    margin: 1px 2px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal:hover {
    background: #6B85B8;
    border-color: #84A0D6;
}
QScrollBar::handle:horizontal:pressed {
    background: #38BDF8;
    border-color: #7DD3FC;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none;
    width: 0px;
}
QProgressBar {
    background-color: #0B0E14;
    border: 1px solid #26324B;
    border-radius: 5px;
    color: #E2E8F0;
    text-align: center;
    font-size: 10px;
    font-weight: 700;
    min-height: 14px;
    max-height: 16px;
}
QProgressBar::chunk {
    background-color: #0EA5E9;
    border-radius: 4px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #1E2536;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
    background: #E2E8F0;
    border: 2px solid #38BDF8;
}
QSlider::handle:horizontal:hover {
    background: #FFFFFF;
    border-color: #7DD3FC;
}
QSlider::handle:horizontal:disabled {
    background: #475569;
    border-color: #334155;
}
QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 3px;
}
QSlider#LowSlider::sub-page:horizontal {
    background: #EF4444;
    border-radius: 3px;
}
QSlider#LowSlider::handle:horizontal {
    border-color: #F87171;
}
QSlider#MidSlider::sub-page:horizontal {
    background: #22C55E;
    border-radius: 3px;
}
QSlider#MidSlider::handle:horizontal {
    border-color: #4ADE80;
}
QSlider#HighSlider::sub-page:horizontal {
    background: #38BDF8;
    border-radius: 3px;
}
QSlider#HighSlider::handle:horizontal {
    border-color: #7DD3FC;
}
QSlider#CarveSlider::sub-page:horizontal {
    background: #A78BFA;
    border-radius: 3px;
}
QSlider#CarveSlider::handle:horizontal {
    border-color: #C4B5FD;
}
QSlider#GainSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 3px;
}
QTabWidget::pane {
    border: 1px solid #232B3E;
    border-radius: 6px;
    background-color: #111520;
    top: -1px;
}
QTabBar::tab {
    background-color: #151A26;
    color: #8B9BB4;
    border: 1px solid #232B3E;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 16px;
    margin-right: 3px;
    font-weight: 600;
}
QTabBar::tab:hover {
    color: #E2E8F0;
    background-color: #1C2333;
}
QTabBar::tab:selected {
    background-color: #1E283D;
    color: #F8FAFC;
    border-bottom: 2px solid #38BDF8;
}
QStatusBar {
    background-color: #0E1118;
    color: #8B9BB4;
    border-top: 1px solid #1E2536;
    padding: 2px 8px;
}
QSplitter::handle {
    background-color: #1E2536;
}
QSplitter::handle:hover {
    background-color: #38BDF8;
}
QMainWindow::separator {
    background-color: #1E2536;
    width: 3px;
    height: 3px;
}
QMainWindow::separator:hover {
    background-color: #38BDF8;
}
QToolTip {
    background-color: #161D2C;
    color: #F8FAFC;
    border: 1px solid #38BDF8;
    border-radius: 5px;
    padding: 5px 8px;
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
        bar1_index = next((b.bar_index for b in beats if b.is_downbeat), 0)
        if local < beats[0].sample_frame:
            bar_num = 0 if bar1_index > 0 else 1
            beat_num = 1
        elif local >= beats[-1].sample_frame:
            last = beats[-1]
            frames_per_beat = max(1.0, (60.0 / beat_grid.nominal_bpm) * float(sample_rate_hz))
            extra_beats = int((local - last.sample_frame) / frames_per_beat)
            rel_bar = last.bar_index - bar1_index
            total_b = (rel_bar * beat_grid.beats_per_bar) + (last.beat_in_bar - 1) + extra_beats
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
            bar_num = (bm.bar_index - bar1_index) + 1
            beat_num = bm.beat_in_bar
    else:
        beats_per_bar = 4
        frames_per_beat = max(1.0, (60.0 / master_bpm) * float(sample_rate_hz))
        total_beats = int(safe_frame / frames_per_beat)
        bar_num = (total_beats // beats_per_bar) + 1
        beat_num = (total_beats % beats_per_bar) + 1

    return f"Bar {bar_num:03d}:{beat_num} | {mins:02d}:{secs:02d}.{millis:03d}"


def _format_lufs_display(lufs: float) -> str:
    return "-∞ LUFS" if not math.isfinite(lufs) else f"{lufs:.1f} LUFS"


def _compute_import_gain_db(integrated_lufs: float, reference_lufs: float) -> float:
    """Compute bounded clip trim dB matching ``integrated_lufs`` to ``reference_lufs``."""
    if not math.isfinite(integrated_lufs) or integrated_lufs <= LUFS_GATE_FLOOR:
        return 0.0
    raw = round(float(reference_lufs) - float(integrated_lufs), 2)
    return max(MIN_GAIN_DB, min(MAX_GAIN_DB, raw))


def create_clip_for_track(
    track: SourceTrackRef,
    *,
    stem_kind: StemKind = StemKind.FULL_MIX,
    timeline_offset_frames: int = 0,
    existing_clip_ids: Collection[str] = frozenset(),
    clip_id: str | None = None,
    isolator: IsolatorSettings | None = None,
    gain_db: float = 0.0,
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

    clamped_gain = max(MIN_GAIN_DB, min(MAX_GAIN_DB, float(gain_db)))
    return StemClip(
        clip_id=resolved_clip_id,
        track_id=track.track_id,
        stem_kind=stem_kind,
        source_in_frame=0,
        source_out_frame=track.duration_frames,
        timeline_offset_frames=max(0, int(timeline_offset_frames)),
        gain_db=clamped_gain,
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


class StudioProxyStyle(QtWidgets.QProxyStyle):
    """High-contrast modern dark Qt proxy style for crisp checkboxes and spin/combo chevrons."""

    def drawPrimitive(
        self,
        element: QtWidgets.QStyle.PrimitiveElement,
        option: QtWidgets.QStyleOption,
        painter: QtGui.QPainter,
        widget: QtWidgets.QWidget | None = None,
    ) -> None:
        state = option.state
        enabled = bool(state & QtWidgets.QStyle.StateFlag.State_Enabled)
        hovered = bool(state & QtWidgets.QStyle.StateFlag.State_MouseOver)

        if element == QtWidgets.QStyle.PrimitiveElement.PE_IndicatorCheckBox:
            checked = bool(state & QtWidgets.QStyle.StateFlag.State_On)
            painter.save()
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            rect = QtCore.QRectF(option.rect).adjusted(1.5, 1.5, -1.5, -1.5)
            side = min(rect.width(), rect.height())
            box = QtCore.QRectF(
                rect.center().x() - side * 0.5,
                rect.center().y() - side * 0.5,
                side,
                side,
            )

            if checked:
                fill = QtGui.QColor("#2563EB" if enabled else "#334155")
                border = QtGui.QColor("#60A5FA" if enabled else "#475569")
            else:
                fill = QtGui.QColor("#0B0E14" if enabled else "#111520")
                border = QtGui.QColor(
                    "#38BDF8" if (enabled and hovered) else ("#586987" if enabled else "#2B3448")
                )

            painter.setPen(QtGui.QPen(border, 1.4))
            painter.setBrush(fill)
            painter.drawRoundedRect(box, 3.5, 3.5)

            if checked:
                check_pen = QtGui.QPen(
                    QtGui.QColor("#FFFFFF" if enabled else "#CBD5E1"),
                    1.9,
                    QtCore.Qt.PenStyle.SolidLine,
                    QtCore.Qt.PenCapStyle.RoundCap,
                    QtCore.Qt.PenJoinStyle.RoundJoin,
                )
                painter.setPen(check_pen)
                path = QtGui.QPainterPath()
                path.moveTo(box.left() + box.width() * 0.24, box.top() + box.height() * 0.53)
                path.lineTo(box.left() + box.width() * 0.43, box.top() + box.height() * 0.72)
                path.lineTo(box.left() + box.width() * 0.77, box.top() + box.height() * 0.30)
                painter.drawPath(path)

            painter.restore()
            return

        if element in (
            QtWidgets.QStyle.PrimitiveElement.PE_IndicatorSpinUp,
            QtWidgets.QStyle.PrimitiveElement.PE_IndicatorSpinDown,
            QtWidgets.QStyle.PrimitiveElement.PE_IndicatorArrowDown,
            QtWidgets.QStyle.PrimitiveElement.PE_IndicatorArrowUp,
        ):
            painter.save()
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            arrow_color = QtGui.QColor(
                "#FFFFFF" if (enabled and hovered) else ("#CBD5E1" if enabled else "#475569")
            )
            pen = QtGui.QPen(
                arrow_color,
                1.6,
                QtCore.Qt.PenStyle.SolidLine,
                QtCore.Qt.PenCapStyle.RoundCap,
                QtCore.Qt.PenJoinStyle.RoundJoin,
            )
            painter.setPen(pen)
            cx = float(option.rect.center().x())
            cy = float(option.rect.center().y())
            half_w = 3.2
            half_h = 1.9
            is_up = element in (
                QtWidgets.QStyle.PrimitiveElement.PE_IndicatorSpinUp,
                QtWidgets.QStyle.PrimitiveElement.PE_IndicatorArrowUp,
            )
            path = QtGui.QPainterPath()
            if is_up:
                path.moveTo(cx - half_w, cy + half_h)
                path.lineTo(cx, cy - half_h)
                path.lineTo(cx + half_w, cy + half_h)
            else:
                path.moveTo(cx - half_w, cy - half_h)
                path.lineTo(cx, cy + half_h)
                path.lineTo(cx + half_w, cy - half_h)
            painter.drawPath(path)
            painter.restore()
            return

        super().drawPrimitive(element, option, painter, widget)


def _make_studio_icon(name: str, *, color: str = "#CBD5E1", size: int = 16) -> QtGui.QIcon:
    """Paint crisp 2x HiDPI programmatic vector icons with zero external asset files."""
    scale = 2
    pm = QtGui.QPixmap(size * scale, size * scale)
    pm.setDevicePixelRatio(float(scale))
    pm.fill(QtCore.Qt.GlobalColor.transparent)

    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    fg = QtGui.QColor(color)
    pen = QtGui.QPen(
        fg,
        1.6,
        QtCore.Qt.PenStyle.SolidLine,
        QtCore.Qt.PenCapStyle.RoundCap,
        QtCore.Qt.PenJoinStyle.RoundJoin,
    )
    p.setPen(pen)
    p.setBrush(QtCore.Qt.BrushStyle.NoBrush)

    s = float(size)
    if name == "brand":
        # 3-band RGB waveform emblem (Crimson low, Emerald mid, Electric Cyan high)
        bars = (
            (2.0, 5.5, 2.6, 5.0, "#EF4444"),
            (5.8, 2.5, 2.6, 11.0, "#22C55E"),
            (9.6, 4.0, 2.6, 8.0, "#38BDF8"),
            (13.2, 6.2, 2.0, 3.6, "#A78BFA"),
        )
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        for bx, by, bw, bh, bcol in bars:
            p.setBrush(QtGui.QColor(bcol))
            p.drawRoundedRect(QtCore.QRectF(bx, by, bw, bh), 1.2, 1.2)
    elif name == "new":
        p.drawRoundedRect(QtCore.QRectF(3.0, 2.0, 10.0, 12.0), 1.5, 1.5)
        p.drawLine(QtCore.QPointF(8.0, 5.5), QtCore.QPointF(8.0, 10.5))
        p.drawLine(QtCore.QPointF(5.5, 8.0), QtCore.QPointF(10.5, 8.0))
    elif name == "open":
        path = QtGui.QPainterPath()
        path.moveTo(2.0, 4.5)
        path.lineTo(6.2, 4.5)
        path.lineTo(7.8, 6.2)
        path.lineTo(14.0, 6.2)
        path.lineTo(14.0, 12.8)
        path.lineTo(2.0, 12.8)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "import":
        p.drawLine(QtCore.QPointF(8.0, 2.5), QtCore.QPointF(8.0, 10.0))
        p.drawLine(QtCore.QPointF(5.0, 7.2), QtCore.QPointF(8.0, 10.2))
        p.drawLine(QtCore.QPointF(11.0, 7.2), QtCore.QPointF(8.0, 10.2))
        p.drawLine(QtCore.QPointF(3.0, 13.0), QtCore.QPointF(13.0, 13.0))
    elif name == "save":
        p.drawRoundedRect(QtCore.QRectF(2.5, 2.5, 11.0, 11.0), 1.5, 1.5)
        p.drawRect(QtCore.QRectF(5.0, 2.5, 6.0, 4.2))
        p.drawRect(QtCore.QRectF(4.8, 9.2, 6.4, 4.3))
    elif name == "export":
        p.drawLine(QtCore.QPointF(8.0, 10.2), QtCore.QPointF(8.0, 2.6))
        p.drawLine(QtCore.QPointF(5.0, 5.5), QtCore.QPointF(8.0, 2.5))
        p.drawLine(QtCore.QPointF(11.0, 5.5), QtCore.QPointF(8.0, 2.5))
        p.drawLine(QtCore.QPointF(3.0, 10.5), QtCore.QPointF(3.0, 13.2))
        p.drawLine(QtCore.QPointF(3.0, 13.2), QtCore.QPointF(13.0, 13.2))
        p.drawLine(QtCore.QPointF(13.0, 13.2), QtCore.QPointF(13.0, 10.5))
    elif name == "models":
        p.drawRoundedRect(QtCore.QRectF(2.5, 2.5, 4.5, 4.5), 1.0, 1.0)
        p.drawRoundedRect(QtCore.QRectF(9.0, 2.5, 4.5, 4.5), 1.0, 1.0)
        p.drawRoundedRect(QtCore.QRectF(2.5, 9.0, 4.5, 4.5), 1.0, 1.0)
        p.drawRoundedRect(QtCore.QRectF(9.0, 9.0, 4.5, 4.5), 1.0, 1.0)
    elif name == "demo":
        p.setBrush(fg)
        poly = QtGui.QPolygonF(
            [
                QtCore.QPointF(4.2, 3.0),
                QtCore.QPointF(12.8, 8.0),
                QtCore.QPointF(4.2, 13.0),
            ]
        )
        p.drawPolygon(poly)
    elif name == "play":
        p.setBrush(fg)
        poly = QtGui.QPolygonF(
            [
                QtCore.QPointF(4.5, 3.0),
                QtCore.QPointF(13.0, 8.0),
                QtCore.QPointF(4.5, 13.0),
            ]
        )
        p.drawPolygon(poly)
    elif name == "pause":
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(fg)
        p.drawRoundedRect(QtCore.QRectF(3.8, 3.0, 3.0, 10.0), 1.0, 1.0)
        p.drawRoundedRect(QtCore.QRectF(9.2, 3.0, 3.0, 10.0), 1.0, 1.0)
    elif name == "stop":
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(fg)
        p.drawRoundedRect(QtCore.QRectF(3.5, 3.5, 9.0, 9.0), 1.5, 1.5)
    elif name == "rtz":
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(fg)
        p.drawRoundedRect(QtCore.QRectF(2.8, 3.2, 2.2, 9.6), 0.8, 0.8)
        poly = QtGui.QPolygonF(
            [
                QtCore.QPointF(12.8, 3.2),
                QtCore.QPointF(6.2, 8.0),
                QtCore.QPointF(12.8, 12.8),
            ]
        )
        p.drawPolygon(poly)
    elif name == "mono":
        p.drawEllipse(QtCore.QRectF(2.2, 4.2, 7.2, 7.2))
        p.drawEllipse(QtCore.QRectF(6.6, 4.2, 7.2, 7.2))
    elif name == "undo":
        path = QtGui.QPainterPath()
        path.moveTo(5.8, 4.2)
        path.lineTo(2.8, 7.0)
        path.lineTo(5.8, 9.8)
        p.drawPath(path)
        arc = QtGui.QPainterPath()
        arc.moveTo(3.2, 7.0)
        arc.lineTo(9.8, 7.0)
        arc.quadTo(13.2, 7.0, 13.2, 10.2)
        arc.quadTo(13.2, 13.0, 9.5, 13.0)
        arc.lineTo(6.2, 13.0)
        p.drawPath(arc)
    elif name == "redo":
        path = QtGui.QPainterPath()
        path.moveTo(10.2, 4.2)
        path.lineTo(13.2, 7.0)
        path.lineTo(10.2, 9.8)
        p.drawPath(path)
        arc = QtGui.QPainterPath()
        arc.moveTo(12.8, 7.0)
        arc.lineTo(6.2, 7.0)
        arc.quadTo(2.8, 7.0, 2.8, 10.2)
        arc.quadTo(2.8, 13.0, 6.5, 13.0)
        arc.lineTo(9.8, 13.0)
        p.drawPath(arc)
    elif name == "reset":
        p.drawArc(QtCore.QRectF(3.0, 3.0, 10.0, 10.0), 40 * 16, 290 * 16)
        p.drawLine(QtCore.QPointF(10.5, 2.8), QtCore.QPointF(13.0, 4.2))
        p.drawLine(QtCore.QPointF(10.5, 6.0), QtCore.QPointF(13.0, 4.2))
    elif name == "duplicate":
        p.drawRoundedRect(QtCore.QRectF(2.5, 5.0, 7.5, 8.5), 1.2, 1.2)
        p.drawRoundedRect(QtCore.QRectF(6.0, 2.5, 7.5, 8.5), 1.2, 1.2)
    elif name == "trash":
        p.drawLine(QtCore.QPointF(3.0, 4.5), QtCore.QPointF(13.0, 4.5))
        p.drawLine(QtCore.QPointF(6.2, 2.5), QtCore.QPointF(9.8, 2.5))
        p.drawRoundedRect(QtCore.QRectF(4.2, 4.5, 7.6, 9.0), 1.2, 1.2)
    elif name == "stems":
        k = s / 16.0
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        stem_rows = (
            (2.2, 2.4, 11.6, 2.0, "#F87171"),
            (2.2, 5.6, 9.2, 2.0, "#FB923C"),
            (2.2, 8.8, 11.6, 2.0, "#38BDF8"),
            (2.2, 12.0, 8.4, 2.0, "#C084FC"),
        )
        for bx, by, bw, bh, bcol in stem_rows:
            p.setBrush(QtGui.QColor(bcol))
            p.drawRoundedRect(QtCore.QRectF(bx * k, by * k, bw * k, bh * k), 0.9 * k, 0.9 * k)
    elif name == "help":
        p.drawEllipse(QtCore.QRectF(2.0, 2.0, s - 4.0, s - 4.0))
        font = QtGui.QFont("DejaVu Sans", 9)
        font.setBold(True)
        p.setFont(font)
        p.drawText(QtCore.QRectF(0.0, 0.0, s, s), QtCore.Qt.AlignmentFlag.AlignCenter, "?")

    p.end()
    return QtGui.QIcon(pm)


def _format_camelot_pill(key: CamelotKey) -> str:
    """Format a compact Camelot key pill preserving minor ``m`` suffix (e.g. ``8A Am``)."""
    minor_suffix = "m" if key.ring is CamelotRing.A else ""
    return f"{key.code} {key.canonical_tonic}{minor_suffix}"


class _ElidingLabel(QtWidgets.QLabel):
    """Single-line label that elides gracefully with ``…`` instead of hard-clipping text."""

    def __init__(self, text: str = "", parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._full_text = text
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )

    def setText(self, text: str) -> None:
        self._full_text = text
        super().setText(text)
        self._refresh_tooltip()
        self.update()

    def text(self) -> str:
        return self._full_text

    def _refresh_tooltip(self) -> None:
        avail = max(0, self.contentsRect().width())
        metrics = self.fontMetrics()
        if avail > 0 and metrics.horizontalAdvance(self._full_text) > avail:
            self.setToolTip(self._full_text)
        elif self.toolTip() == self._full_text:
            self.setToolTip("")

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._refresh_tooltip()

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        rect = self.contentsRect()
        elided = self.fontMetrics().elidedText(
            self._full_text,
            QtCore.Qt.TextElideMode.ElideRight,
            max(0, rect.width()),
        )
        self.style().drawItemText(
            painter,
            rect,
            int(self.alignment() | QtCore.Qt.AlignmentFlag.AlignVCenter),
            self.palette(),
            self.isEnabled(),
            elided,
            self.foregroundRole(),
        )
        painter.end()


class _MainThreadRelay(QtCore.QObject):
    """GUI-thread relay delivering background worker results safely onto the Qt main thread."""

    _deliver_ok = QtCore.Signal(object)
    _deliver_err = QtCore.Signal(object)
    _deliver_done = QtCore.Signal()
    completed = QtCore.Signal()

    def __init__(
        self,
        on_ok: Callable[[object], None],
        on_err: Callable[[object], None],
        on_done: Callable[[], None],
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_ok = on_ok
        self._on_err = on_err
        self._on_done = on_done
        self._deliver_ok.connect(self.handle_ok, QtCore.Qt.ConnectionType.QueuedConnection)
        self._deliver_err.connect(self.handle_err, QtCore.Qt.ConnectionType.QueuedConnection)
        self._deliver_done.connect(self.handle_done, QtCore.Qt.ConnectionType.QueuedConnection)

    @QtCore.Slot(object)
    def handle_ok(self, payload: object) -> None:
        self._on_ok(payload)

    @QtCore.Slot(object)
    def handle_err(self, err: object) -> None:
        self._on_err(err)

    @QtCore.Slot()
    def handle_done(self) -> None:
        self._on_done()
        self.completed.emit()


@dataclass(slots=True)
class _ActiveBackgroundHandle:
    """Tracks a daemon worker thread & GUI-thread relay cleanly without QThread SIGABRT risks."""

    thread: threading.Thread
    relay: _MainThreadRelay
    finished_on_gui: bool = False

    @property
    def is_running(self) -> bool:
        return (not self.finished_on_gui) or self.thread.is_alive()

    def join_briefly(self, timeout_s: float = 0.2) -> None:
        if self.thread.is_alive():
            self.thread.join(timeout=max(0.0, float(timeout_s)))


_ACTIVE_BACKGROUND_HANDLES: list[_ActiveBackgroundHandle] = []


def _launch_background_task(
    fn: Callable[[], object],
    *,
    on_ok: Callable[[object], None],
    on_err: Callable[[object], None],
    on_done: Callable[[], None],
    name: str = "mashup-bg-worker",
) -> _ActiveBackgroundHandle:
    """Execute ``fn`` on a daemon worker thread and marshal callbacks onto the Qt GUI thread.

    Uses Python ``threading.Thread(daemon=True)`` + a ``QApplication``-parented
    ``QueuedConnection`` relay so closing/deleting a transient dialog or window while a slow
    download, export, import, or separation is still running can never trigger Qt's fatal
    ``QThread: Destroyed while thread is still running`` abort.
    """
    app = QtWidgets.QApplication.instance()
    handle_box: list[_ActiveBackgroundHandle] = []

    def _finish_cleanup() -> None:
        if handle_box:
            handle_box[0].finished_on_gui = True
        try:
            on_done()
        finally:
            if handle_box:
                with contextlib.suppress(ValueError):
                    _ACTIVE_BACKGROUND_HANDLES.remove(handle_box[0])
            relay.deleteLater()

    relay = _MainThreadRelay(on_ok, on_err, _finish_cleanup, parent=app)

    def _run() -> None:
        try:
            result = fn()
        except Exception as err:
            if QtCore.QCoreApplication.instance() is not None:
                with contextlib.suppress(RuntimeError):
                    relay._deliver_err.emit(err)
        else:
            if QtCore.QCoreApplication.instance() is not None:
                with contextlib.suppress(RuntimeError):
                    relay._deliver_ok.emit(result)
        finally:
            if QtCore.QCoreApplication.instance() is not None:
                with contextlib.suppress(RuntimeError):
                    relay._deliver_done.emit()

    thread = threading.Thread(target=_run, name=name, daemon=True)
    handle = _ActiveBackgroundHandle(thread=thread, relay=relay)
    handle_box.append(handle)
    _ACTIVE_BACKGROUND_HANDLES.append(handle)
    thread.start()
    return handle


# Exact Vocal Pocket Carve EQ constants matching native C++ _rt_audio.cpp VocalPocketCarveEQ
_POCKET_LOW_HZ: Final[float] = 316.22776601683796  # sqrt(250 * 400) Hz boxiness band
_POCKET_LOW_Q: Final[float] = 1.8
_POCKET_HIGH_HZ: Final[float] = 1732.0508075688772  # sqrt(1000 * 3000) Hz presence band
_POCKET_HIGH_Q: Final[float] = 0.87


def _is_identity_isolator(iso: IsolatorSettings) -> bool:
    return (
        not iso.low_kill
        and not iso.mid_kill
        and not iso.high_kill
        and not iso.high_pass_enabled
        and math.isclose(iso.low_gain_db, 0.0, abs_tol=1e-4)
        and math.isclose(iso.mid_gain_db, 0.0, abs_tol=1e-4)
        and math.isclose(iso.high_gain_db, 0.0, abs_tol=1e-4)
        and math.isclose(iso.vocal_pocket_carve_db, 0.0, abs_tol=1e-4)
    )


def _rbj_peaking_sos(
    sample_rate_hz: int,
    center_hz: float,
    q: float,
    gain_db: float,
) -> NDArray[np.float64]:
    """Compute exact RBJ peaking EQ SOS matching ``StereoBiquad::set_peaking_fast`` in C++."""
    fc = min(float(center_hz), float(sample_rate_hz) * 0.45)
    w0 = 2.0 * math.pi * fc / float(sample_rate_hz)
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * float(q))
    amp = 1.0 if abs(gain_db) < 1e-12 else float(10.0 ** (gain_db / 40.0))
    alpha_mul_a = alpha * amp
    alpha_div_a = alpha / amp
    inv_a0 = 1.0 / (1.0 + alpha_div_a)

    b0 = (1.0 + alpha_mul_a) * inv_a0
    b1 = (-2.0 * cos_w0) * inv_a0
    b2 = (1.0 - alpha_mul_a) * inv_a0
    a1 = b1
    a2 = (1.0 - alpha_div_a) * inv_a0
    return np.asarray([[b0, b1, b2, 1.0, a1, a2]], dtype=np.float64)


def _rebase_clip_time_map_for_slice(clip: StemClip, slice_frames: int) -> tuple[WarpAnchor, ...]:
    """Return clip-relative ``WarpAnchor``s bounded to ``[0, slice_frames]``.

    Per ``ClipTimeMap`` and ``mixer._TimeMapEvaluator``, ``StemClip.time_map`` anchors are
    already clip-relative (``source_frame`` is relative to ``clip.source_in_frame`` and
    ``target_frame`` is relative to ``clip.timeline_offset_frames``). Never subtract
    ``clip.source_in_frame`` again; only clamp/interpolate if ``slice_frames`` is shorter
    than the final anchor's ``source_frame``.
    """
    if not clip.time_map or slice_frames <= 0:
        return ()
    tmap = ClipTimeMap.from_clip(clip)
    if tmap.is_identity:
        return ()
    if clip.time_map[-1].source_frame <= slice_frames:
        return clip.time_map

    # Clip shorter than last anchor: retain in-bounds anchors and linearly interpolate endpoint
    bounded: list[WarpAnchor] = []
    for anchor in clip.time_map:
        if anchor.source_frame <= slice_frames:
            bounded.append(anchor)
        else:
            break
    if not bounded or bounded[-1].source_frame < slice_frames:
        end_tgt = max(
            (bounded[-1].target_frame + 1) if bounded else 1,
            round(tmap.clip_source_to_target(float(slice_frames))),
        )
        bounded.append(WarpAnchor(source_frame=int(slice_frames), target_frame=int(end_tgt)))
    return tuple(bounded)


_VOCAL_SIDECHAIN_THRESHOLD_LINEAR: Final[float] = 0.015848931924611134  # -36 dBFS
_VOCAL_SIDECHAIN_FULL_LINEAR: Final[float] = 0.06309573444801933  # -24 dBFS


def _qobject_alive(obj: QtCore.QObject | None) -> bool:
    """Return True iff the underlying C++ QObject has not been deleted by Qt."""
    return obj is not None and bool(shiboken6.isValid(obj))


def _db_to_linear_gain(db: float) -> float:
    """Convert dB gain to linear multiplier matching C++ _rt_audio.cpp (-95.9 dB hard kill)."""
    return 0.0 if db <= -95.9 else float(10.0 ** (db / 20.0))


def _resample_track_metadata_to_sample_rate(
    track: SourceTrackRef,
    target_sr: int,
    *,
    actual_duration_frames: int | None = None,
) -> SourceTrackRef:
    """Rescale track duration, BeatGrid, and PhraseSegments to match ``target_sr``."""
    if track.sample_rate_hz == target_sr and (
        actual_duration_frames is None or actual_duration_frames == track.duration_frames
    ):
        return track
    scale = float(target_sr) / float(track.sample_rate_hz)
    new_duration = (
        max(1, int(actual_duration_frames))
        if actual_duration_frames is not None
        else max(1, round(float(track.duration_frames) * scale))
    )

    new_grid: BeatGrid | None = None
    if track.beat_grid is not None:
        bg = track.beat_grid
        rescaled_beats: list[BeatMarker] = []
        prev_frame = -1
        for bm in bg.beats:
            raw_nf = round(float(bm.sample_frame) * scale)
            if raw_nf >= new_duration:
                break
            nf = max(0, raw_nf)
            if nf <= prev_frame:
                nf = prev_frame + 1
            if nf >= new_duration:
                break
            rescaled_beats.append(
                replace(
                    bm,
                    sample_frame=nf,
                    time_seconds=float(nf) / float(target_sr),
                )
            )
            prev_frame = nf
        first_db_marker = next((b.sample_frame for b in rescaled_beats if b.is_downbeat), None)
        new_first_db = (
            first_db_marker
            if first_db_marker is not None
            else max(0, min(new_duration - 1, round(float(bg.first_downbeat_frame) * scale)))
        )
        new_slip = round(float(bg.slip_offset_frames) * scale)
        new_grid = replace(
            bg,
            sample_rate_hz=target_sr,
            total_frames=new_duration,
            beats=tuple(rescaled_beats),
            first_downbeat_frame=new_first_db,
            slip_offset_frames=new_slip,
        )

    new_phrases: list[PhraseSegment] = []
    prev_end_f = 0
    prev_end_s = 0.0
    for ph in track.phrases:
        raw_sf = round(float(ph.start_frame) * scale)
        if raw_sf >= new_duration:
            continue
        sf = max(prev_end_f, max(0, raw_sf))
        if sf >= new_duration:
            continue
        ef = min(new_duration, round(float(ph.end_frame) * scale))
        if ef <= sf:
            ef = min(new_duration, sf + 1)
        if ef <= sf:
            continue
        ss = max(prev_end_s, float(sf) / float(target_sr))
        es = max(ss + 1e-6, float(ef) / float(target_sr))
        new_phrases.append(
            replace(
                ph,
                start_frame=sf,
                end_frame=ef,
                start_seconds=ss,
                end_seconds=es,
            )
        )
        prev_end_f = ef
        prev_end_s = es

    return replace(
        track,
        sample_rate_hz=target_sr,
        duration_frames=new_duration,
        beat_grid=new_grid,
        phrases=tuple(new_phrases),
    )


def _clamp_clips_to_track_duration(
    clips: tuple[StemClip, ...],
    track_id: str,
    max_frames: int,
) -> tuple[StemClip, ...]:
    """Clamp all clips on ``track_id`` whose ``source_out_frame`` exceeds ``max_frames``."""
    actual_n = max(1, int(max_frames))
    changed = False
    clamped: list[StemClip] = []
    for clip in clips:
        if clip.track_id == track_id and clip.source_out_frame > actual_n:
            new_in = min(clip.source_in_frame, max(0, actual_n - 1))
            new_span = actual_n - new_in
            keep_tmap = (
                bool(clip.time_map)
                and new_in == clip.source_in_frame
                and all(anchor.source_frame <= new_span for anchor in clip.time_map)
            )
            clamped.append(
                replace(
                    clip,
                    source_in_frame=new_in,
                    source_out_frame=actual_n,
                    time_map=clip.time_map if keep_tmap else (),
                )
            )
            changed = True
        else:
            clamped.append(clip)
    return tuple(clamped) if changed else clips


def _segment_four_stem_phrases_off_thread(
    track: SourceTrackRef,
    stems: Mapping[StemKind, NDArray[np.float32]],
) -> tuple[PhraseSegment, ...]:
    """Run 4-stem ``AllInOnePhraseSegmenter`` (worker-safe, zero GUI state mutation)."""
    has_four_or_split = all(
        k in stems for k in (StemKind.DRUMS, StemKind.BASS, StemKind.OTHER)
    ) and (StemKind.VOCALS in stems or StemKind.LEAD_VOCALS in stems)
    if (
        track.beat_grid is None
        or not has_four_or_split
        or track.duration_frames < track.sample_rate_hz * 4
    ):
        return ()
    with (
        contextlib.suppress(MashupStudioError, OSError, ValueError),
        tempfile.TemporaryDirectory(prefix="mashup_4stem_phrase_") as tmp_dir_s,
    ):
        tmp_dir_p = Path(tmp_dir_s)
        stem_paths: dict[StemKind, Path] = {}
        for skind in FOUR_STEM_ORDER:
            if skind is StemKind.VOCALS and StemKind.VOCALS not in stems:
                lead_arr = _to_stereo_export_f32(
                    stems[StemKind.LEAD_VOCALS], label=StemKind.LEAD_VOCALS.value
                )
                if StemKind.BACKING_VOCALS in stems:
                    back_arr = _to_stereo_export_f32(
                        stems[StemKind.BACKING_VOCALS],
                        label=StemKind.BACKING_VOCALS.value,
                    )
                    n_voc = min(int(lead_arr.shape[0]), int(back_arr.shape[0]))
                    arr = np.ascontiguousarray(
                        lead_arr[:n_voc].astype(np.float64) + back_arr[:n_voc].astype(np.float64),
                        dtype=np.float32,
                    )
                else:
                    arr = lead_arr
            else:
                arr = _to_stereo_export_f32(stems[skind], label=skind.value)
            out_f32 = tmp_dir_p / f"{skind.value}.f32"
            write_stem_memmap(out_f32, arr)
            stem_paths[skind] = out_f32
        return AllInOnePhraseSegmenter().segment_phrases(stem_paths, track.beat_grid)
    return ()


def _compute_vocal_presence_envelope(
    vocal_stereo: NDArray[np.float64] | NDArray[np.float32],
    sample_rate_hz: int,
) -> NDArray[np.float64]:
    """Compute per-sample vocal presence [0, 1] matching C++ _rt_audio.cpp (5ms/80ms)."""
    n_frames = int(vocal_stereo.shape[0])
    if n_frames <= 0:
        return np.zeros((0,), dtype=np.float64)
    arr = np.asarray(vocal_stereo, dtype=np.float64)
    inst = np.sqrt(0.5 * (arr[:, 0] * arr[:, 0] + arr[:, 1] * arr[:, 1]))
    if float(np.max(inst)) <= _VOCAL_SIDECHAIN_THRESHOLD_LINEAR * 0.25:
        return np.zeros((n_frames,), dtype=np.float64)

    # 16-sample mean-level IIR (0.33 ms at 48 kHz, matching C++ kPocketUpdateStride = 16)
    stride = 16
    att_block = 1.0 - math.exp(-float(stride) / (0.005 * float(sample_rate_hz)))
    rel_block = 1.0 - math.exp(-float(stride) / (0.080 * float(sample_rate_hz)))
    n_blocks = math.ceil(n_frames / stride)
    pad_len = n_blocks * stride - n_frames
    padded = np.pad(inst, (0, pad_len), mode="constant") if pad_len > 0 else inst
    block_levels = np.mean(padded.reshape(n_blocks, stride), axis=1)

    env_blocks = np.empty(n_blocks, dtype=np.float64)
    state = 0.0
    for idx in range(n_blocks):
        lvl = float(block_levels[idx])
        coeff = att_block if lvl > state else rel_block
        state += coeff * (lvl - state)
        env_blocks[idx] = state

    inv_span = 1.0 / max(1e-9, _VOCAL_SIDECHAIN_FULL_LINEAR - _VOCAL_SIDECHAIN_THRESHOLD_LINEAR)
    pres_blocks = np.clip(
        (env_blocks - _VOCAL_SIDECHAIN_THRESHOLD_LINEAR) * inv_span,
        0.0,
        1.0,
    )
    return np.repeat(pres_blocks, stride)[:n_frames]


def _timeline_frames_to_master_beats(
    start_frame: int,
    n_frames: int,
    *,
    sample_rate_hz: int,
    master_bpm: float,
    tempo_automation: Sequence[TempoAutomationPoint] = (),
) -> NDArray[np.float64]:
    """Map timeline frames [start_frame, start_frame + n_frames) to master beat coordinates."""
    if n_frames <= 0:
        return np.zeros((0,), dtype=np.float64)
    sr = float(sample_rate_hz)
    if not tempo_automation:
        frames = np.arange(start_frame, start_frame + n_frames, dtype=np.float64)
        return frames * (float(master_bpm) / (60.0 * sr))

    # Build piecewise-constant BPM segments in timeline seconds -> beat lookup
    seg_secs: list[float] = [0.0]
    seg_beats: list[float] = [0.0]
    seg_bpms: list[float] = []
    cur_beat = 0.0
    cur_sec = 0.0
    cur_bpm = float(master_bpm)
    for pt in tempo_automation:
        pt_beat = float(pt.position_beats)
        if pt_beat <= 0.0:
            cur_bpm = float(pt.bpm)
            continue
        dt = (pt_beat - cur_beat) * (60.0 / cur_bpm)
        seg_bpms.append(cur_bpm)
        cur_sec += dt
        cur_beat = pt_beat
        seg_secs.append(cur_sec)
        seg_beats.append(cur_beat)
        cur_bpm = float(pt.bpm)
    seg_bpms.append(cur_bpm)

    times = np.arange(start_frame, start_frame + n_frames, dtype=np.float64) / sr
    sec_arr = np.asarray(seg_secs, dtype=np.float64)
    beat_arr = np.asarray(seg_beats, dtype=np.float64)
    bpm_arr = np.asarray(seg_bpms, dtype=np.float64)
    idx = np.clip(np.searchsorted(sec_arr, times, side="right") - 1, 0, len(seg_bpms) - 1)
    return beat_arr[idx] + (times - sec_arr[idx]) * (bpm_arr[idx] / 60.0)


def _master_beat_to_timeline_frame(
    beat: float,
    *,
    sample_rate_hz: int,
    master_bpm: float,
    tempo_automation: Sequence[TempoAutomationPoint] = (),
) -> float:
    """Integrate master tempo automation to convert a master beat into a timeline sample frame."""
    return master_beat_to_timeline_frame(
        beat,
        sample_rate_hz=sample_rate_hz,
        master_bpm=master_bpm,
        tempo_automation=tempo_automation,
    )


def _build_tempo_automation_time_map(
    slice_frames: int,
    *,
    clip: StemClip,
    source_bpm: float,
    sample_rate_hz: int,
    master_bpm: float,
    tempo_automation: Sequence[TempoAutomationPoint],
) -> tuple[WarpAnchor, ...]:
    """Build monotonic clip-relative WarpAnchors conforming a clip to ``tempo_automation``."""
    if slice_frames <= 0 or not tempo_automation:
        return ()
    sr = float(sample_rate_hz)
    start_beat = float(
        _timeline_frames_to_master_beats(
            clip.timeline_offset_frames,
            1,
            sample_rate_hz=sample_rate_hz,
            master_bpm=master_bpm,
            tempo_automation=tempo_automation,
        )[0]
    )
    clip_beats = float(slice_frames) * (float(source_bpm) / (60.0 * sr))
    end_beat = start_beat + clip_beats

    knot_beats: list[float] = [start_beat]
    for pt in tempo_automation:
        if start_beat + 1e-6 < pt.position_beats < end_beat - 1e-6:
            knot_beats.append(float(pt.position_beats))
    knot_beats.append(end_beat)

    origin_timeline = _master_beat_to_timeline_frame(
        start_beat,
        sample_rate_hz=sample_rate_hz,
        master_bpm=master_bpm,
        tempo_automation=tempo_automation,
    )
    anchors: list[WarpAnchor] = [WarpAnchor(source_frame=0, target_frame=0)]
    for b in knot_beats[1:]:
        rel_src = max(
            anchors[-1].source_frame + 1,
            min(slice_frames, round((b - start_beat) * (60.0 / float(source_bpm)) * sr)),
        )
        t_abs = _master_beat_to_timeline_frame(
            b,
            sample_rate_hz=sample_rate_hz,
            master_bpm=master_bpm,
            tempo_automation=tempo_automation,
        )
        rel_tgt = max(anchors[-1].target_frame + 1, round(t_abs - origin_timeline))
        if rel_src <= slice_frames:
            anchors.append(WarpAnchor(source_frame=int(rel_src), target_frame=int(rel_tgt)))
    if anchors[-1].source_frame < slice_frames:
        last_rate = (
            (anchors[-1].target_frame - anchors[-2].target_frame)
            / max(1, anchors[-1].source_frame - anchors[-2].source_frame)
            if len(anchors) >= 2
            else 1.0
        )
        extra_src = slice_frames - anchors[-1].source_frame
        end_tgt = max(
            anchors[-1].target_frame + 1, anchors[-1].target_frame + round(extra_src * last_rate)
        )
        anchors.append(WarpAnchor(source_frame=int(slice_frames), target_frame=int(end_tgt)))
    return tuple(anchors)


def _compose_time_map_with_tempo_automation(
    slice_frames: int,
    *,
    clip: StemClip,
    base_map: tuple[WarpAnchor, ...],
    source_bpm: float,
    sample_rate_hz: int,
    master_bpm: float,
    tempo_automation: Sequence[TempoAutomationPoint],
) -> tuple[WarpAnchor, ...]:
    """Compose ``clip.time_map`` and ``tempo_automation`` into one monotonic WarpAnchor map."""
    if slice_frames <= 0 or not tempo_automation:
        return base_map
    if not base_map:
        return _build_tempo_automation_time_map(
            slice_frames,
            clip=clip,
            source_bpm=source_bpm,
            sample_rate_hz=sample_rate_hz,
            master_bpm=master_bpm,
            tempo_automation=tempo_automation,
        )

    sr = float(sample_rate_hz)
    # Build ClipTimeMap over [0, slice_frames] mapping source frame s -> constant-master frame u
    slice_clip = replace(
        clip,
        source_in_frame=0,
        source_out_frame=int(slice_frames),
        timeline_offset_frames=0,
        time_map=base_map,
    )
    tmap = ClipTimeMap.from_clip(slice_clip)
    start_beat = float(
        _timeline_frames_to_master_beats(
            clip.timeline_offset_frames,
            1,
            sample_rate_hz=sample_rate_hz,
            master_bpm=master_bpm,
            tempo_automation=tempo_automation,
        )[0]
    )
    origin_timeline = _master_beat_to_timeline_frame(
        start_beat,
        sample_rate_hz=sample_rate_hz,
        master_bpm=master_bpm,
        tempo_automation=tempo_automation,
    )
    beats_per_frame_master = float(master_bpm) / (60.0 * sr)
    frames_per_beat_master = (60.0 * sr) / float(master_bpm)

    src_origin = int(tmap.source_origin)
    u_start = tmap.clip_source_to_target(float(src_origin))
    u_end = tmap.clip_source_to_target(float(slice_frames))
    beat_start = start_beat + u_start * beats_per_frame_master
    beat_end = start_beat + u_end * beats_per_frame_master

    src_knots: set[int] = {src_origin, int(slice_frames)}
    for anchor in base_map:
        if src_origin <= anchor.source_frame <= slice_frames:
            src_knots.add(int(anchor.source_frame))
    for pt in tempo_automation:
        if beat_start + 1e-6 < pt.position_beats < beat_end - 1e-6:
            u_k = (float(pt.position_beats) - start_beat) * frames_per_beat_master
            s_k = round(tmap.clip_target_to_source(u_k))
            if src_origin < s_k < slice_frames:
                src_knots.add(int(s_k))

    anchors: list[WarpAnchor] = []
    for s in sorted(src_knots):
        u = tmap.clip_source_to_target(float(s))
        b = start_beat + u * beats_per_frame_master
        t_abs = _master_beat_to_timeline_frame(
            b,
            sample_rate_hz=sample_rate_hz,
            master_bpm=master_bpm,
            tempo_automation=tempo_automation,
        )
        rel_tgt = max(0, round(t_abs - origin_timeline))
        if anchors:
            if s <= anchors[-1].source_frame:
                continue
            rel_tgt = max(anchors[-1].target_frame + 1, rel_tgt)
        anchors.append(WarpAnchor(source_frame=int(s), target_frame=int(rel_tgt)))
    return tuple(anchors)


def _apply_offline_clip_dsp(
    audio: NDArray[np.float32],
    clip: StemClip,
    sample_rate_hz: int,
    *,
    already_stretched: bool = False,
    vocal_sidechain_audio: NDArray[np.float64] | NDArray[np.float32] | None = None,
    master_bpm: float = 128.0,
    tempo_automation: Sequence[TempoAutomationPoint] = (),
    source_bpm: float | None = None,
) -> NDArray[np.float32]:
    """Apply offline stretch, 24 dB/oct HPF, LR4 isolator, automation, & pocket carve."""
    out = np.ascontiguousarray(audio, dtype=np.float32)

    has_non_identity_warp = bool(clip.time_map) and (not ClipTimeMap.from_clip(clip).is_identity)
    effective_map: tuple[WarpAnchor, ...] = ()
    if not already_stretched and out.shape[0] > 0:
        base_map = (
            _rebase_clip_time_map_for_slice(clip, int(out.shape[0]))
            if has_non_identity_warp
            else ()
        )
        if tempo_automation:
            effective_map = _compose_time_map_with_tempo_automation(
                int(out.shape[0]),
                clip=clip,
                base_map=base_map,
                source_bpm=float(source_bpm if source_bpm is not None else master_bpm),
                sample_rate_hz=sample_rate_hz,
                master_bpm=master_bpm,
                tempo_automation=tempo_automation,
            )
        else:
            effective_map = base_map

    needs_stretch = (not already_stretched) and (
        bool(effective_map)
        or clip.pitch_shift.semitone_interval != 0
        or abs(clip.pitch_shift.micro_tuning_cents) > 1e-4
    )
    if needs_stretch and out.shape[0] > 0:
        stretcher = SignalsmithStretcher()
        out = stretcher.process_offline(
            out,
            sample_rate_hz,
            time_map=effective_map,
            pitch_shift=clip.pitch_shift,
        )

    iso = clip.isolator
    has_iso_env = bool(clip.isolator_envelope)
    has_gain_env = bool(clip.gain_envelope)
    if (_is_identity_isolator(iso) and not has_iso_env and not has_gain_env) or out.shape[0] == 0:
        return out

    work = out.astype(np.float64, copy=True)
    n_frames = int(work.shape[0])
    nyq = 0.5 * float(sample_rate_hz)

    beats_curve: NDArray[np.float64] | None = None
    if has_iso_env or has_gain_env:
        beats_curve = _timeline_frames_to_master_beats(
            clip.timeline_offset_frames,
            n_frames,
            sample_rate_hz=sample_rate_hz,
            master_bpm=master_bpm,
            tempo_automation=tempo_automation,
        )

    # 1. Optional Vocal High-Pass Filter (4th-order Butterworth, 24 dB/oct, matching _rt_audio.cpp)
    if iso.high_pass_enabled:
        wn_hpf = max(1e-4, min(0.95, iso.high_pass_hz / nyq))
        sos_hpf = sp_signal.butter(4, wn_hpf, btype="highpass", output="sos")
        work = sp_signal.sosfilt(sos_hpf, work, axis=0)

    # 2. 3-Band Full-Kill Phase-Coherent LR4 DJ Isolator (+ isolator_envelope automation)
    has_band_eq = (
        has_iso_env
        or iso.low_kill
        or iso.mid_kill
        or iso.high_kill
        or not math.isclose(iso.low_gain_db, 0.0, abs_tol=1e-4)
        or not math.isclose(iso.mid_gain_db, 0.0, abs_tol=1e-4)
        or not math.isclose(iso.high_gain_db, 0.0, abs_tol=1e-4)
    )
    if has_band_eq:
        wn_lo = max(1e-4, min(0.45, iso.low_crossover_hz / nyq))
        wn_hi = max(wn_lo + 0.01, min(0.95, iso.high_crossover_hz / nyq))
        # LR4 = cascaded 2nd-order Butterworth sections; low branch passes through
        # matched high-crossover allpass (LP2^2 + HP2^2) so Low+Mid+High sums 0.00 dB flat.
        sos_lp1 = sp_signal.butter(2, wn_lo, btype="lowpass", output="sos")
        sos_hp1 = sp_signal.butter(2, wn_lo, btype="highpass", output="sos")
        sos_lp2 = sp_signal.butter(2, wn_hi, btype="lowpass", output="sos")
        sos_hp2 = sp_signal.butter(2, wn_hi, btype="highpass", output="sos")

        low_raw = sp_signal.sosfilt(sos_lp1, sp_signal.sosfilt(sos_lp1, work, axis=0), axis=0)
        low_band = sp_signal.sosfilt(
            sos_lp2, sp_signal.sosfilt(sos_lp2, low_raw, axis=0), axis=0
        ) + sp_signal.sosfilt(sos_hp2, sp_signal.sosfilt(sos_hp2, low_raw, axis=0), axis=0)
        hi_pre = sp_signal.sosfilt(sos_hp1, sp_signal.sosfilt(sos_hp1, work, axis=0), axis=0)
        mid_band = sp_signal.sosfilt(sos_lp2, sp_signal.sosfilt(sos_lp2, hi_pre, axis=0), axis=0)
        high_band = sp_signal.sosfilt(sos_hp2, sp_signal.sosfilt(sos_hp2, hi_pre, axis=0), axis=0)

        if has_iso_env and beats_curve is not None:
            env_pts = clip.isolator_envelope
            xp = np.asarray([p.position_beats for p in env_pts], dtype=np.float64)
            lo_db = np.interp(
                beats_curve, xp, np.asarray([p.low_gain_db for p in env_pts], dtype=np.float64)
            )
            mi_db = np.interp(
                beats_curve, xp, np.asarray([p.mid_gain_db for p in env_pts], dtype=np.float64)
            )
            hi_db = np.interp(
                beats_curve, xp, np.asarray([p.high_gain_db for p in env_pts], dtype=np.float64)
            )
            lo_eff = np.clip(lo_db + iso.low_gain_db, MIN_GAIN_DB, MAX_GAIN_DB)
            mi_eff = np.clip(mi_db + iso.mid_gain_db, MIN_GAIN_DB, MAX_GAIN_DB)
            hi_eff = np.clip(hi_db + iso.high_gain_db, MIN_GAIN_DB, MAX_GAIN_DB)
            g_lo_arr = (
                np.zeros((n_frames, 1), dtype=np.float64)
                if iso.low_kill
                else np.where(lo_eff <= -95.9, 0.0, np.power(10.0, lo_eff / 20.0))[:, np.newaxis]
            )
            g_mi_arr = (
                np.zeros((n_frames, 1), dtype=np.float64)
                if iso.mid_kill
                else np.where(mi_eff <= -95.9, 0.0, np.power(10.0, mi_eff / 20.0))[:, np.newaxis]
            )
            g_hi_arr = (
                np.zeros((n_frames, 1), dtype=np.float64)
                if iso.high_kill
                else np.where(hi_eff <= -95.9, 0.0, np.power(10.0, hi_eff / 20.0))[:, np.newaxis]
            )
            work = (low_band * g_lo_arr) + (mid_band * g_mi_arr) + (high_band * g_hi_arr)
        else:
            g_lo = 0.0 if iso.low_kill else _db_to_linear_gain(iso.low_gain_db)
            g_mi = 0.0 if iso.mid_kill else _db_to_linear_gain(iso.mid_gain_db)
            g_hi = 0.0 if iso.high_kill else _db_to_linear_gain(iso.high_gain_db)
            work = (low_band * g_lo) + (mid_band * g_mi) + (high_band * g_hi)

    # 3. 2-Band Dynamic RBJ Peaking Vocal Pocket Carve (keyed to vocal sidechain bus when given)
    if iso.vocal_pocket_carve_db < -0.05 and clip.stem_kind not in VOCAL_SIDECHAIN_KINDS:
        if vocal_sidechain_audio is not None:
            sc_len = int(vocal_sidechain_audio.shape[0])
            if sc_len < n_frames:
                sc_padded = np.zeros((n_frames, 2), dtype=np.float64)
                if sc_len > 0:
                    sc_padded[:sc_len] = vocal_sidechain_audio[:sc_len]
                sc_buf = sc_padded
            else:
                sc_buf = np.asarray(vocal_sidechain_audio[:n_frames], dtype=np.float64)
            presence = _compute_vocal_presence_envelope(sc_buf, sample_rate_hz)
            if float(np.max(presence)) > 1e-6:
                stride = 16
                zi = np.zeros((2, 2, work.shape[1]), dtype=np.float64)
                carved = np.empty_like(work)
                b_start = 0
                while b_start < n_frames:
                    first_end = min(n_frames, b_start + stride)
                    eff_db = float(iso.vocal_pocket_carve_db) * float(
                        np.mean(presence[b_start:first_end])
                    )
                    b_end = first_end
                    while b_end < n_frames:
                        nxt_end = min(n_frames, b_end + stride)
                        nxt_db = float(iso.vocal_pocket_carve_db) * float(
                            np.mean(presence[b_end:nxt_end])
                        )
                        if abs(nxt_db - eff_db) >= 0.01:
                            break
                        b_end = nxt_end
                    sos_blk = np.vstack(
                        [
                            _rbj_peaking_sos(sample_rate_hz, _POCKET_LOW_HZ, _POCKET_LOW_Q, eff_db),
                            _rbj_peaking_sos(
                                sample_rate_hz, _POCKET_HIGH_HZ, _POCKET_HIGH_Q, eff_db
                            ),
                        ]
                    )
                    blk_out, zi = sp_signal.sosfilt(sos_blk, work[b_start:b_end], axis=0, zi=zi)
                    carved[b_start:b_end] = blk_out
                    b_start = b_end
                work = carved
        else:
            sos_pocket = np.vstack(
                [
                    _rbj_peaking_sos(
                        sample_rate_hz, _POCKET_LOW_HZ, _POCKET_LOW_Q, iso.vocal_pocket_carve_db
                    ),
                    _rbj_peaking_sos(
                        sample_rate_hz, _POCKET_HIGH_HZ, _POCKET_HIGH_Q, iso.vocal_pocket_carve_db
                    ),
                ]
            )
            work = sp_signal.sosfilt(sos_pocket, work, axis=0)

    # 4. Per-clip gain_envelope automation (piecewise-linear dB in master beats)
    if has_gain_env and beats_curve is not None:
        g_pts = clip.gain_envelope
        xp = np.asarray([p.position_beats for p in g_pts], dtype=np.float64)
        yp = np.asarray([p.gain_db for p in g_pts], dtype=np.float64)
        env_db = np.interp(beats_curve, xp, yp)
        env_lin = np.where(env_db <= -95.9, 0.0, np.power(10.0, env_db / 20.0))
        work *= env_lin[:, np.newaxis]

    return np.ascontiguousarray(work, dtype=np.float32)


def apply_studio_dark_palette(app: QtWidgets.QApplication) -> None:
    """Apply StudioProxyStyle(Fusion) + high-contrast obsidian dark QPalette."""
    if not isinstance(app.style(), StudioProxyStyle):
        app.setStyle(StudioProxyStyle("Fusion"))
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#0B0D12"))
    pal.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor("#E8EEF8"))
    pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor("#0B0E14"))
    pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor("#101520"))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor("#161D2C"))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor("#F8FAFC"))
    pal.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor("#F1F5F9"))
    pal.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor("#1B2232"))
    pal.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor("#E6EDF7"))
    pal.setColor(QtGui.QPalette.ColorRole.BrightText, QtGui.QColor("#FFFFFF"))
    pal.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor("#2563EB"))
    pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor("#FFFFFF"))
    pal.setColor(QtGui.QPalette.ColorRole.PlaceholderText, QtGui.QColor("#64748B"))
    pal.setColor(QtGui.QPalette.ColorRole.Mid, QtGui.QColor("#2C374F"))
    pal.setColor(QtGui.QPalette.ColorRole.Light, QtGui.QColor("#475569"))
    pal.setColor(
        QtGui.QPalette.ColorGroup.Disabled,
        QtGui.QPalette.ColorRole.Text,
        QtGui.QColor("#55637A"),
    )
    pal.setColor(
        QtGui.QPalette.ColorGroup.Disabled,
        QtGui.QPalette.ColorRole.ButtonText,
        QtGui.QColor("#55637A"),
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

    demo_cues = (
        CueMarker(
            cue_id="cue-demo-vox",
            label="Vocal In",
            position_beats=16.0,
            kind=CueKind.VOCAL_IN,
            color_hex="#38BDF8",
        ),
        CueMarker(
            cue_id="cue-demo-chorus",
            label="Chorus",
            position_beats=32.0,
            kind=CueKind.HOT_CUE,
            color_hex="#F59E0B",
        ),
        CueMarker(
            cue_id="cue-demo-drop",
            label="Drop",
            position_beats=48.0,
            kind=CueKind.CHORUS_DROP,
            color_hex="#F43F5E",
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
        cue_markers=demo_cues,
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
    import_audio_requested = QtCore.Signal()
    master_key_selected = QtCore.Signal(object)  # CamelotKey

    def __init__(
        self,
        *,
        master_key: CamelotKey | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__("Track Library", parent)
        self.setObjectName("TrackLibraryDock")
        self.setMinimumWidth(264)
        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
            | QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
        )

        self._master_bpm: float = 128.0
        self._model = TrackLibraryTableModel(master_key=master_key, parent=self)
        self._proxy = TrackLibraryFilterProxyModel(parent=self)
        self._proxy.setSourceModel(self._model)
        self._proxy.set_master_key(master_key)
        self._camelot_delegate = CamelotBadgeDelegate(self)
        self._camelot_delegate.set_master_key(master_key)

        container = QtWidgets.QWidget(self)
        container.setObjectName("DockContent")
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(6, 7, 6, 7)
        layout.setSpacing(6)

        # Search input
        self._search_edit = QtWidgets.QLineEdit(container)
        self._search_edit.setPlaceholderText("Search track, Camelot (8A), Open Key (1m), BPM...")
        self._search_edit.setClearButtonEnabled(True)
        layout.addWidget(self._search_edit)

        # BPM range + half/double toggle row
        bpm_row = QtWidgets.QHBoxLayout()
        bpm_row.setSpacing(4)
        bpm_lbl = QtWidgets.QLabel("BPM:", container)
        bpm_lbl.setObjectName("MutedLabel")
        bpm_row.addWidget(bpm_lbl)

        self._min_bpm_spin = QtWidgets.QDoubleSpinBox(container)
        self._min_bpm_spin.setRange(MIN_BPM - 1.0, MAX_BPM)
        self._min_bpm_spin.setDecimals(0)
        self._min_bpm_spin.setValue(MIN_BPM - 1.0)
        self._min_bpm_spin.setSpecialValueText("Min")
        self._min_bpm_spin.setFixedWidth(56)
        bpm_row.addWidget(self._min_bpm_spin)

        dash_lbl = QtWidgets.QLabel("\u2013", container)
        dash_lbl.setObjectName("MutedLabel")
        bpm_row.addWidget(dash_lbl)

        self._max_bpm_spin = QtWidgets.QDoubleSpinBox(container)
        self._max_bpm_spin.setRange(MIN_BPM, MAX_BPM)
        self._max_bpm_spin.setDecimals(0)
        self._max_bpm_spin.setValue(MAX_BPM)
        self._max_bpm_spin.setFixedWidth(56)
        bpm_row.addWidget(self._max_bpm_spin)

        self._half_double_check = QtWidgets.QCheckBox("0.5x / 2x", container)
        self._half_double_check.setToolTip("Include half-time (0.5x) and double-time (2x) matches")
        bpm_row.addWidget(self._half_double_check)
        bpm_row.addStretch(1)
        layout.addLayout(bpm_row)

        # Harmonic compatibility filter + quick ±8% BPM match + clear + visible count pill
        key_row = QtWidgets.QHBoxLayout()
        key_row.setSpacing(4)
        self._compat_check = QtWidgets.QCheckBox("Compatible Key Only", container)
        key_row.addWidget(self._compat_check)

        self._bpm_window_btn = QtWidgets.QPushButton("\u00b18%", container)
        self._bpm_window_btn.setObjectName("PresetChip")
        self._bpm_window_btn.setCheckable(True)
        self._bpm_window_btn.setToolTip(
            "Filter tracks within \u00b18% of the project Master BPM (includes 0.5x/2x)"
        )
        _no_focus(self._bpm_window_btn)
        key_row.addWidget(self._bpm_window_btn)

        self._clear_filters_btn = QtWidgets.QPushButton("Clear", container)
        self._clear_filters_btn.setObjectName("PresetChip")
        self._clear_filters_btn.setToolTip("Clear all library search, BPM, and key filters")
        self._clear_filters_btn.setVisible(False)
        _no_focus(self._clear_filters_btn)
        key_row.addWidget(self._clear_filters_btn)

        key_row.addStretch(1)
        self._count_label = QtWidgets.QLabel("0 / 0", container)
        self._count_label.setObjectName("CountPill")
        key_row.addWidget(self._count_label)
        layout.addLayout(key_row)

        # True Qt Model/View virtualized QTableView (zero QTableWidget, zero setIndexWidget)
        self._table_view = QtWidgets.QTableView(container)
        self._table_view.setModel(self._proxy)
        self._table_view.setSortingEnabled(True)
        self._table_view.setAlternatingRowColors(True)
        self._table_view.setShowGrid(False)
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
        self._table_view.setItemDelegateForColumn(
            int(TrackLibraryColumn.CAMELOT), self._camelot_delegate
        )
        self._table_view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self._table_view.customContextMenuRequested.connect(self._on_table_context_menu)

        v_header = self._table_view.verticalHeader()
        v_header.setVisible(False)
        v_header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Fixed)
        v_header.setDefaultSectionSize(28)

        h_header = self._table_view.horizontalHeader()
        h_header.setStretchLastSection(False)
        h_header.setMinimumSectionSize(42)
        h_header.setDefaultAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        h_header.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        h_header.customContextMenuRequested.connect(self._on_header_context_menu)

        # Primary 4 DJ columns fit cleanly with zero horizontal overflow at 1024px..1440px+;
        # Track stretches fluidly while metric columns hold widths with room for sort arrows.
        h_header.setSectionResizeMode(
            int(TrackLibraryColumn.TITLE), QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        primary_widths: dict[TrackLibraryColumn, int] = {
            TrackLibraryColumn.BPM: 50,
            TrackLibraryColumn.CAMELOT: 62,
            TrackLibraryColumn.OPEN_KEY: 72,
        }
        for col_enum, width in primary_widths.items():
            h_header.setSectionResizeMode(
                int(col_enum), QtWidgets.QHeaderView.ResizeMode.Interactive
            )
            self._table_view.setColumnWidth(int(col_enum), width)

        secondary_widths: dict[TrackLibraryColumn, int] = {
            TrackLibraryColumn.KEY: 80,
            TrackLibraryColumn.TUNING: 88,
            TrackLibraryColumn.DURATION: 60,
            TrackLibraryColumn.LUFS: 56,
            TrackLibraryColumn.PHRASES: 56,
        }
        for col_enum, width in secondary_widths.items():
            h_header.setSectionResizeMode(
                int(col_enum), QtWidgets.QHeaderView.ResizeMode.Interactive
            )
            self._table_view.setColumnWidth(int(col_enum), width)
            self._table_view.setColumnHidden(int(col_enum), True)

        self._table_view.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        layout.addWidget(self._table_view, stretch=1)

        # Action footer
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(5)
        self._import_btn = QtWidgets.QPushButton("Import...", container)
        self._import_btn.setStyleSheet("padding: 5px 7px;")
        self._import_btn.setIcon(_make_studio_icon("import", color="#CBD5E1"))
        self._import_btn.setToolTip("Import WAV, FLAC, AIFF, OGG, or MP3 file (Ctrl+I)")
        _no_focus(self._import_btn)
        btn_row.addWidget(self._import_btn)

        self._add_mix_btn = QtWidgets.QPushButton("Add Mix", container)
        self._add_mix_btn.setObjectName("PrimaryButton")
        self._add_mix_btn.setStyleSheet("padding: 5px 7px;")
        _no_focus(self._add_mix_btn)
        btn_row.addWidget(self._add_mix_btn, stretch=1)

        self._add_vocal_btn = QtWidgets.QPushButton("Add Vocals", container)
        self._add_vocal_btn.setStyleSheet("padding: 5px 7px;")
        self._add_vocal_btn.setToolTip("Add selected track as Lead Vocals with 100 Hz HPF enabled")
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
        self._bpm_window_btn.toggled.connect(self._on_bpm_window_toggled)
        self._clear_filters_btn.clicked.connect(self.clear_filters)

        self._table_view.doubleClicked.connect(self._on_row_double_clicked)
        self._import_btn.clicked.connect(self.import_audio_requested.emit)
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
        self._camelot_delegate.set_master_key(master_key)
        label = f"Compatible ({master_key.code})" if master_key is not None else "Compatible Key"
        self._compat_check.setText(label)
        self._table_view.viewport().update()
        self.update_count_label()

    def set_master_bpm(self, master_bpm: float) -> None:
        self._master_bpm = max(MIN_BPM, min(MAX_BPM, float(master_bpm)))
        if self._bpm_window_btn.isChecked():
            self._apply_bpm_window()

    def _apply_bpm_window(self) -> None:
        lo = max(MIN_BPM, round(self._master_bpm * 0.92))
        hi = min(MAX_BPM, round(self._master_bpm * 1.08))
        with (
            QtCore.QSignalBlocker(self._min_bpm_spin),
            QtCore.QSignalBlocker(self._max_bpm_spin),
            QtCore.QSignalBlocker(self._half_double_check),
        ):
            self._min_bpm_spin.setValue(float(lo))
            self._max_bpm_spin.setValue(float(hi))
            self._half_double_check.setChecked(True)
        self._on_filter_ui_changed()

    def _on_bpm_window_toggled(self, checked: bool) -> None:
        if checked:
            self._apply_bpm_window()
        else:
            with (
                QtCore.QSignalBlocker(self._min_bpm_spin),
                QtCore.QSignalBlocker(self._max_bpm_spin),
            ):
                self._min_bpm_spin.setValue(MIN_BPM - 1.0)
                self._max_bpm_spin.setValue(MAX_BPM)
            self._on_filter_ui_changed()

    def clear_filters(self) -> None:
        with (
            QtCore.QSignalBlocker(self._search_edit),
            QtCore.QSignalBlocker(self._min_bpm_spin),
            QtCore.QSignalBlocker(self._max_bpm_spin),
            QtCore.QSignalBlocker(self._half_double_check),
            QtCore.QSignalBlocker(self._compat_check),
            QtCore.QSignalBlocker(self._bpm_window_btn),
        ):
            self._search_edit.clear()
            self._min_bpm_spin.setValue(MIN_BPM - 1.0)
            self._max_bpm_spin.setValue(MAX_BPM)
            self._half_double_check.setChecked(False)
            self._compat_check.setChecked(False)
            self._bpm_window_btn.setChecked(False)
        self._on_filter_ui_changed()

    @property
    def bpm_window_button(self) -> QtWidgets.QPushButton:
        return self._bpm_window_btn

    @property
    def clear_filters_button(self) -> QtWidgets.QPushButton:
        return self._clear_filters_btn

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
        has_active_filter = bool(
            self._search_edit.text().strip()
            or min_val >= MIN_BPM
            or max_val < MAX_BPM
            or self._compat_check.isChecked()
        )
        self._clear_filters_btn.setVisible(has_active_filter)
        self._proxy.set_filters(
            text_query=self._search_edit.text(),
            min_bpm=None if min_val < MIN_BPM else min_val,
            max_bpm=None if max_val >= MAX_BPM else max_val,
            include_half_double_bpm=self._half_double_check.isChecked(),
            compatible_only=self._compat_check.isChecked(),
            update_bpm_bounds=True,
        )
        self.update_count_label()

    def _on_table_context_menu(self, pos: QtCore.QPoint) -> None:
        idx = self._table_view.indexAt(pos)
        if not idx.isValid():
            return
        self._table_view.selectRow(idx.row())
        src_idx = self._proxy.mapToSource(idx)
        track = self._model.track_at(src_idx.row())
        if track is None:
            return
        menu = QtWidgets.QMenu(self)
        act_mix = menu.addAction("Add as Full Mix")
        act_mix.triggered.connect(
            lambda _checked=False, t=track: self.track_add_requested.emit(t, StemKind.FULL_MIX)
        )
        act_vox = menu.addAction("Add as Lead Vocals (100 Hz HPF)")
        act_vox.triggered.connect(
            lambda _checked=False, t=track: self.track_add_requested.emit(t, StemKind.LEAD_VOCALS)
        )
        act_inst = menu.addAction("Add as Instrumental")
        act_inst.triggered.connect(
            lambda _checked=False, t=track: self.track_add_requested.emit(t, StemKind.INSTRUMENTAL)
        )
        if track.key_analysis is not None:
            menu.addSeparator()
            ckey = track.key_analysis.camelot
            act_key = menu.addAction(
                f"Set Project Master Key to {ckey.code} ({ckey.canonical_name})"
            )
            act_key.triggered.connect(
                lambda _checked=False, k=ckey: self.master_key_selected.emit(k)
            )
        menu.exec(self._table_view.viewport().mapToGlobal(pos))
        menu.deleteLater()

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

    def _on_header_context_menu(self, pos: QtCore.QPoint) -> None:
        """Allow DJs to toggle extra detail columns on/off from the table header."""
        menu = QtWidgets.QMenu(self)
        for col in range(1, self._model.columnCount()):
            title = str(
                self._model.headerData(
                    col,
                    QtCore.Qt.Orientation.Horizontal,
                    int(QtCore.Qt.ItemDataRole.DisplayRole),
                )
                or f"Column {col}"
            )
            act = menu.addAction(title)
            act.setCheckable(True)
            act.setChecked(not self._table_view.isColumnHidden(col))
            act.toggled.connect(
                lambda checked, c=col: self._table_view.setColumnHidden(c, not checked)
            )
        header = self._table_view.horizontalHeader()
        try:
            menu.exec(header.mapToGlobal(pos))
        finally:
            menu.deleteLater()


# ---------------------------------------------------------------------------
# 2. Harmonic Match Assistant Badge & Dock (`HarmonicMatchBadgeWidget`)
# ---------------------------------------------------------------------------


class HarmonicMatchBadgeWidget(QtWidgets.QWidget):
    """Harmonic Match Assistant badge, interactive Camelot wheel, & transposition controls."""

    semitone_edited = QtCore.Signal(str, int, bool)  # (clip_id, semitones, formant_preserve)
    apply_compatible_requested = QtCore.Signal(str, int)  # (clip_id, semitones)
    apply_exact_requested = QtCore.Signal(str, int)  # (clip_id, semitones)
    apply_split_requested = QtCore.Signal(str)  # (selected_clip_id)
    master_key_selected = QtCore.Signal(object)  # CamelotKey

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("HarmonicBadgeRoot")
        self._state: HarmonicMatchBadgeState | None = None
        self._syncing = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        # Prominent Color-Coded Tier Banner
        self._banner = QtWidgets.QFrame(self)
        self._banner.setObjectName("HarmonicBadgeBanner")
        self._banner.setProperty("tier", "unassigned")
        banner_lay = QtWidgets.QVBoxLayout(self._banner)
        banner_lay.setContentsMargins(8, 4, 8, 4)
        banner_lay.setSpacing(2)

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

        # Visual Camelot Key Flow Pill Strip (Source -> Applied vs Master Target)
        flow_card = QtWidgets.QFrame(self)
        flow_card.setObjectName("SectionCard")
        flow_lay = QtWidgets.QHBoxLayout(flow_card)
        flow_lay.setContentsMargins(6, 4, 6, 4)
        flow_lay.setSpacing(4)

        self._src_key_pill = QtWidgets.QLabel("SRC —", flow_card)
        self._src_key_pill.setObjectName("KeyPill")
        self._src_key_pill.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        flow_lay.addWidget(self._src_key_pill, stretch=1)

        arrow_lbl = QtWidgets.QLabel("\u2192", flow_card)
        arrow_lbl.setObjectName("MutedLabel")
        arrow_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        flow_lay.addWidget(arrow_lbl)

        self._applied_key_pill = QtWidgets.QLabel("NOW —", flow_card)
        self._applied_key_pill.setObjectName("KeyPill")
        self._applied_key_pill.setProperty("role", "neutral")
        self._applied_key_pill.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        flow_lay.addWidget(self._applied_key_pill, stretch=1)

        vs_lbl = QtWidgets.QLabel("vs", flow_card)
        vs_lbl.setObjectName("MutedLabel")
        vs_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        flow_lay.addWidget(vs_lbl)

        self._target_key_pill = QtWidgets.QLabel("MST —", flow_card)
        self._target_key_pill.setObjectName("KeyPill")
        self._target_key_pill.setProperty("role", "target")
        self._target_key_pill.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        flow_lay.addWidget(self._target_key_pill, stretch=1)
        layout.addWidget(flow_card)

        # Interactive 24-Key Camelot Harmonic Wheel
        self._camelot_wheel = CamelotWheelWidget(self)
        self._camelot_wheel.key_clicked.connect(self._on_wheel_key_clicked)
        self._camelot_wheel.master_key_clicked.connect(self.master_key_selected.emit)
        layout.addWidget(self._camelot_wheel)

        # Key & Micro-Tuning Info Card
        info_card = QtWidgets.QFrame(self)
        info_card.setObjectName("SectionCard")
        info_grid = QtWidgets.QGridLayout(info_card)
        info_grid.setContentsMargins(8, 4, 8, 4)
        info_grid.setHorizontalSpacing(6)
        info_grid.setVerticalSpacing(2)

        def _add_row(row: int, label_text: str) -> QtWidgets.QLabel:
            lbl = QtWidgets.QLabel(label_text, info_card)
            lbl.setObjectName("MutedLabel")
            val = _ElidingLabel("—", info_card)
            info_grid.addWidget(lbl, row, 0)
            info_grid.addWidget(val, row, 1)
            return val

        self._clip_value = _add_row(0, "Active Clip")
        self._source_key_value = _add_row(1, "Source Key")
        self._applied_key_value = _add_row(2, "Applied Key")
        self._target_key_value = _add_row(3, "Master Target")
        tuning_lbl = QtWidgets.QLabel("A440 Tuning", info_card)
        tuning_lbl.setObjectName("MutedLabel")
        tuning_box = QtWidgets.QHBoxLayout()
        tuning_box.setContentsMargins(0, 0, 0, 0)
        tuning_box.setSpacing(5)
        self._tuning_value = _ElidingLabel("—", info_card)
        tuning_box.addWidget(self._tuning_value, stretch=1)
        self._tuning_chip = QtWidgets.QLabel("A440", info_card)
        self._tuning_chip.setObjectName("TuningChip")
        self._tuning_chip.setProperty("detuned", False)
        tuning_box.addWidget(self._tuning_chip)
        info_grid.addWidget(tuning_lbl, 4, 0)
        info_grid.addLayout(tuning_box, 4, 1)
        info_grid.setColumnStretch(1, 1)
        layout.addWidget(info_card)

        # Manual Semitone & Formant Controls
        ctrl_card = QtWidgets.QFrame(self)
        ctrl_card.setObjectName("SectionCard")
        ctrl_lay = QtWidgets.QVBoxLayout(ctrl_card)
        ctrl_lay.setContentsMargins(8, 4, 8, 4)
        ctrl_lay.setSpacing(3)

        semi_row = QtWidgets.QHBoxLayout()
        semi_row.setSpacing(6)
        semi_lbl = QtWidgets.QLabel("Pitch Shift:", ctrl_card)
        semi_row.addWidget(semi_lbl)
        self._semitone_spin = QtWidgets.QSpinBox(ctrl_card)
        self._semitone_spin.setRange(-12, 12)
        self._semitone_spin.setSuffix(" st")
        self._semitone_spin.setFixedWidth(88)
        semi_row.addWidget(self._semitone_spin)

        self._reset_pitch_btn = QtWidgets.QPushButton("0 st", ctrl_card)
        self._reset_pitch_btn.setObjectName("MiniActionButton")
        self._reset_pitch_btn.setIcon(_make_studio_icon("reset", color="#94A3B8", size=14))
        self._reset_pitch_btn.setToolTip("Reset selected clip pitch shift to 0 semitones")
        _no_focus(self._reset_pitch_btn)
        semi_row.addWidget(self._reset_pitch_btn)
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
        self._apply_compat_btn.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )
        _no_focus(self._apply_compat_btn)
        layout.addWidget(self._apply_compat_btn)

        self._apply_exact_btn = QtWidgets.QPushButton("Apply Exact Match", self)
        self._apply_exact_btn.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )
        _no_focus(self._apply_exact_btn)
        layout.addWidget(self._apply_exact_btn)

        self._apply_split_btn = QtWidgets.QPushButton("Apply Split-Transposition", self)
        self._apply_split_btn.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )
        _no_focus(self._apply_split_btn)
        layout.addWidget(self._apply_split_btn)

        layout.addStretch(1)

        # Wire control signals
        self._semitone_spin.valueChanged.connect(self._on_manual_pitch_changed)
        self._formant_check.toggled.connect(self._on_manual_pitch_changed)
        self._reset_pitch_btn.clicked.connect(lambda: self._semitone_spin.setValue(0))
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

    @property
    def camelot_wheel(self) -> CamelotWheelWidget:
        return self._camelot_wheel

    def _on_wheel_key_clicked(self, clicked_key: CamelotKey) -> None:
        if self._state is not None and self._state.is_unpitched:
            return
        if (
            self._state is None
            or self._state.selected_clip_id is None
            or self._state.source_key is None
        ):
            self.master_key_selected.emit(clicked_key)
            return
        delta = self._state.source_key.semitones_to(clicked_key)
        formant = (
            True
            if (self._state.selected_is_vocal and abs(delta) >= 3)
            else bool(self._formant_check.isChecked())
        )
        self.semitone_edited.emit(self._state.selected_clip_id, delta, formant)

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
            self._camelot_wheel.set_badge_state(state)

            self._badge_title.setText(state.badge_title)
            self._badge_summary.setText(state.badge_summary)
            self._clip_value.setText(state.selected_clip_id or "None selected")

            # Sync visual Camelot key-flow pill strip (minor keys always carry `m` suffix!)
            self._src_key_pill.setText(
                _format_camelot_pill(state.source_key) if state.source_key is not None else "SRC —"
            )
            self._applied_key_pill.setText(
                f"{state.current_landed_key.code} ({state.current_semitone_shift:+d})"
                if state.current_landed_key is not None
                else "NOW —"
            )
            if state.badge_level == "optimal":
                applied_role = "applied_ok"
            elif state.badge_level == "caution":
                applied_role = "applied_warn"
            elif state.badge_level == "split":
                applied_role = "applied_split"
            else:
                applied_role = "neutral"
            self._applied_key_pill.setProperty("role", applied_role)
            pill_style = self._applied_key_pill.style()
            if pill_style is not None:
                pill_style.unpolish(self._applied_key_pill)
                pill_style.polish(self._applied_key_pill)
            self._target_key_pill.setText(
                _format_camelot_pill(state.target_key) if state.target_key is not None else "MST —"
            )

            if state.is_unpitched:
                self._source_key_value.setText("Unpitched (Drums)")
            elif state.source_notation is not None:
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
                f"{state.micro_tuning_compensation_cents:+.1f}c)"
            )
            is_detuned = abs(state.micro_tuning_compensation_cents) >= 1.5
            self._tuning_chip.setText(
                f"AUTO {state.micro_tuning_compensation_cents:+.0f}c" if is_detuned else "A440"
            )
            self._tuning_chip.setProperty("detuned", is_detuned)
            tc_st = self._tuning_chip.style()
            if tc_st is not None:
                tc_st.unpolish(self._tuning_chip)
                tc_st.polish(self._tuning_chip)

            has_clip = state.selected_clip_id is not None
            can_pitch_edit = has_clip and not state.is_unpitched
            with (
                QtCore.QSignalBlocker(self._semitone_spin),
                QtCore.QSignalBlocker(self._formant_check),
            ):
                self._semitone_spin.setEnabled(can_pitch_edit)
                self._semitone_spin.setValue(state.current_semitone_shift)
                self._reset_pitch_btn.setEnabled(
                    can_pitch_edit and state.current_semitone_shift != 0
                )

                mandatory = state.current_formant_lock_mandatory
                self._formant_check.setChecked(
                    True if mandatory else state.current_formant_preserve
                )
                self._formant_check.setEnabled(can_pitch_edit and not mandatory)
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
                lock_hint = " · Lock" if abs(state.exact_shift) >= 3 else ""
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
                self._apply_split_btn.setObjectName(
                    "SplitHighlightButton" if state.badge_level == "split" else ""
                )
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
                self._apply_split_btn.setObjectName("")
                self._apply_split_btn.setText("Apply Split-Transposition")
                self._apply_split_btn.setToolTip(
                    "Available when vocal & companion tracks sit ±4..±6 semitones apart."
                )
            split_st = self._apply_split_btn.style()
            if split_st is not None:
                split_st.unpolish(self._apply_split_btn)
                split_st.polish(self._apply_split_btn)
        finally:
            self._syncing = False

    def _on_manual_pitch_changed(self) -> None:
        if (
            self._syncing
            or self._state is None
            or self._state.selected_clip_id is None
            or self._state.is_unpitched
        ):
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
    """Dockable panel hosting :class:`HarmonicMatchBadgeWidget` inside a frameless scroll area."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__("Harmonic Match Assistant", parent)
        self.setObjectName("HarmonicMatchDock")
        self.setMinimumWidth(268)
        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
        )
        self._scroll_area = QtWidgets.QScrollArea(self)
        self._scroll_area.setObjectName("DockScrollArea")
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._badge_widget = HarmonicMatchBadgeWidget(self._scroll_area)
        self._badge_widget.setObjectName("DockContent")
        self._scroll_area.setWidget(self._badge_widget)
        self.setWidget(self._scroll_area)

    @property
    def badge_widget(self) -> HarmonicMatchBadgeWidget:
        return self._badge_widget

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        # Adapt Camelot wheel height cleanly so all 3 action buttons stay visible even at 760px
        avail_h = self.height()
        wheel_h = 166 if avail_h >= 585 else (138 if avail_h >= 540 else 104)
        self._badge_widget.camelot_wheel.setFixedHeight(wheel_h)
        lay = self._badge_widget.layout()
        if isinstance(lay, QtWidgets.QVBoxLayout):
            lay.setSpacing(3 if avail_h < 540 else 4)


# ---------------------------------------------------------------------------
# 3. Transport & Selected-Clip 3-Band Isolator Dock (`TransportIsolatorDock`)
# ---------------------------------------------------------------------------


class TransportIsolatorDock(QtWidgets.QDockWidget):
    """Master transport, Mono Club Check, audio device picker, and 3-band full-kill isolator."""

    play_pause_toggled = QtCore.Signal()
    stop_requested = QtCore.Signal()
    rtz_requested = QtCore.Signal()
    loop_toggled = QtCore.Signal(bool)
    master_bpm_changed = QtCore.Signal(float)
    sync_bpm_requested = QtCore.Signal()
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
    eq_preset_requested = QtCore.Signal(str)  # preset_name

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
        self._tap_tracker = TapTempoTracker()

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

        t_hdr = QtWidgets.QHBoxLayout()
        t_hdr.setSpacing(6)
        t_title = QtWidgets.QLabel("MASTER TRANSPORT & OUTPUT", transport_card)
        t_title.setObjectName("SectionTitle")
        t_hdr.addWidget(t_title)
        t_hdr.addStretch(1)
        self._level_meter = StereoLevelMeterWidget(transport_card)
        t_hdr.addWidget(self._level_meter, stretch=1)
        t_lay.addLayout(t_hdr)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(5)
        self._rtz_btn = QtWidgets.QPushButton("RTZ", transport_card)
        self._rtz_btn.setIcon(_make_studio_icon("rtz", color="#CBD5E1"))
        self._rtz_btn.setToolTip("Return to Zero (Bar 1)")
        _no_focus(self._rtz_btn)
        btn_row.addWidget(self._rtz_btn)

        self._play_btn = QtWidgets.QPushButton("Play", transport_card)
        self._play_btn.setObjectName("PlayButton")
        self._play_btn.setIcon(_make_studio_icon("play", color="#A7F3D0"))
        self._play_btn.setCheckable(True)
        self._play_btn.setMinimumWidth(70)
        self._play_btn.setToolTip("Play / Pause (Space)")
        _no_focus(self._play_btn)
        btn_row.addWidget(self._play_btn)

        self._stop_btn = QtWidgets.QPushButton("Stop", transport_card)
        self._stop_btn.setIcon(_make_studio_icon("stop", color="#CBD5E1"))
        self._stop_btn.setToolTip("Stop playback and return playhead to start")
        _no_focus(self._stop_btn)
        btn_row.addWidget(self._stop_btn)

        self._loop_btn = QtWidgets.QPushButton("Loop", transport_card)
        self._loop_btn.setObjectName("LoopButton")
        self._loop_btn.setCheckable(True)
        self._loop_btn.setToolTip(
            "Toggle Playback Loop Region (L · or double-click any Phrase Ruler block)"
        )
        _no_focus(self._loop_btn)
        btn_row.addWidget(self._loop_btn)

        self._mono_btn = QtWidgets.QPushButton("Mono", transport_card)
        self._mono_btn.setObjectName("MonoCheckButton")
        self._mono_btn.setIcon(_make_studio_icon("mono", color="#E2E8F0"))
        self._mono_btn.setCheckable(True)
        self._mono_btn.setToolTip(
            "Mono Club Check: sum master bus L+R to mono to check club PA phase compatibility"
        )
        _no_focus(self._mono_btn)
        btn_row.addWidget(self._mono_btn)
        t_lay.addLayout(btn_row)

        master_row = QtWidgets.QHBoxLayout()
        master_row.setSpacing(4)
        bpm_lbl = QtWidgets.QLabel("BPM:", transport_card)
        bpm_lbl.setObjectName("MutedLabel")
        master_row.addWidget(bpm_lbl)

        self._master_bpm_spin = QtWidgets.QDoubleSpinBox(transport_card)
        self._master_bpm_spin.setRange(MIN_BPM, MAX_BPM)
        self._master_bpm_spin.setDecimals(1)
        self._master_bpm_spin.setSingleStep(0.5)
        self._master_bpm_spin.setValue(128.0)
        self._master_bpm_spin.setFixedWidth(72)
        master_row.addWidget(self._master_bpm_spin)

        self._tap_btn = QtWidgets.QPushButton("Tap", transport_card)
        self._tap_btn.setObjectName("PresetChip")
        self._tap_btn.setToolTip("Tap repeatedly to set Master BPM naturally")
        _no_focus(self._tap_btn)
        master_row.addWidget(self._tap_btn)

        self._sync_bpm_btn = QtWidgets.QPushButton("Sync", transport_card)
        self._sync_bpm_btn.setObjectName("PresetChip")
        self._sync_bpm_btn.setToolTip("Warp all timeline clips to match Master BPM")
        _no_focus(self._sync_bpm_btn)
        master_row.addWidget(self._sync_bpm_btn)

        key_lbl = QtWidgets.QLabel("Key:", transport_card)
        key_lbl.setObjectName("MutedLabel")
        master_row.addWidget(key_lbl)

        self._master_key_combo = StudioComboBox(transport_card)
        for ckey in ALL_CAMELOT_KEYS:
            self._master_key_combo.addItem(
                f"{ckey.code} · {ckey.canonical_name} ({ckey.open_key})",
                ckey,
            )
        self._master_key_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._master_key_combo.setMinimumContentsLength(10)
        self._master_key_combo.setMinimumWidth(100)
        master_row.addWidget(self._master_key_combo, stretch=1)
        t_lay.addLayout(master_row)

        dev_row = QtWidgets.QHBoxLayout()
        dev_row.setSpacing(5)
        dev_lbl = QtWidgets.QLabel("Output:", transport_card)
        dev_lbl.setObjectName("MutedLabel")
        dev_row.addWidget(dev_lbl)

        self._device_combo = StudioComboBox(transport_card)
        self._device_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._device_combo.setMinimumContentsLength(14)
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
        i_lay.setSpacing(5)

        iso_hdr = QtWidgets.QHBoxLayout()
        iso_hdr.setSpacing(6)
        self._clip_header_label = _ElidingLabel("SELECTED CLIP ISOLATOR · None", iso_card)
        self._clip_header_label.setObjectName("SectionTitle")
        iso_hdr.addWidget(self._clip_header_label, stretch=1)

        # Quick one-click DJ EQ sculpting chips
        self._eq_preset_chips: list[QtWidgets.QPushButton] = []
        for chip_lbl, preset_id, tip in (
            ("Bass Swap", "bass_swap", "Toggle full-kill on Low band (<246 Hz)"),
            ("Vocal Clean", "vocal_clean", "100 Hz HPF + gentle low shelf cut for clean vocals"),
            ("Pocket -4", "pocket_carve", "Carve -4.0 dB vocal pocket in competing accompaniment"),
            ("Air +3", "vocal_air", "100 Hz HPF + crisp +3.0 dB high-band presence sheen"),
        ):
            pchip = QtWidgets.QPushButton(chip_lbl, iso_card)
            pchip.setObjectName("PresetChip")
            pchip.setToolTip(tip)
            _no_focus(pchip)
            pchip.clicked.connect(
                lambda _chk=False, pid=preset_id: self.eq_preset_requested.emit(pid)
            )
            iso_hdr.addWidget(pchip)
            self._eq_preset_chips.append(pchip)

        self._reset_eq_btn = QtWidgets.QPushButton("Reset EQ", iso_card)
        self._reset_eq_btn.setObjectName("MiniActionButton")
        self._reset_eq_btn.setIcon(_make_studio_icon("reset", color="#94A3B8", size=14))
        self._reset_eq_btn.setToolTip(
            "Reset 3-band EQ, kills, and pocket carve to flat 0.0 dB (or double-click any slider)"
        )
        _no_focus(self._reset_eq_btn)
        iso_hdr.addWidget(self._reset_eq_btn)

        self._hpf_check = QtWidgets.QCheckBox("100 Hz HPF", iso_card)
        self._hpf_check.setToolTip("Engage 100 Hz 24 dB/oct vocal high-pass rumble filter")
        iso_hdr.addWidget(self._hpf_check)

        self._mute_btn = QtWidgets.QPushButton("M", iso_card)
        self._mute_btn.setObjectName("MuteButton")
        self._mute_btn.setCheckable(True)
        self._mute_btn.setFixedWidth(30)
        self._mute_btn.setToolTip("Mute selected clip")
        _no_focus(self._mute_btn)
        iso_hdr.addWidget(self._mute_btn)

        self._solo_btn = QtWidgets.QPushButton("S", iso_card)
        self._solo_btn.setObjectName("SoloButton")
        self._solo_btn.setCheckable(True)
        self._solo_btn.setFixedWidth(30)
        self._solo_btn.setToolTip("Solo selected clip")
        _no_focus(self._solo_btn)
        iso_hdr.addWidget(self._solo_btn)
        i_lay.addLayout(iso_hdr)

        # 3-Band Full-Kill Isolator Grid + Live FabFilter-Style EQ Response Curve
        iso_body = QtWidgets.QHBoxLayout()
        iso_body.setSpacing(10)

        sliders_col = QtWidgets.QVBoxLayout()
        sliders_col.setSpacing(4)

        band_grid = QtWidgets.QGridLayout()
        band_grid.setHorizontalSpacing(6)
        band_grid.setVerticalSpacing(3)

        def _make_band_row(
            row: int,
            title: str,
            kill_text: str,
            band_name: str,
            slider_object_name: str,
            accent_hex: str,
        ) -> tuple[BipolarDbSlider, QtWidgets.QLabel, QtWidgets.QPushButton]:
            lbl = QtWidgets.QLabel(title, iso_card)
            lbl.setMinimumWidth(84)
            slider = BipolarDbSlider(
                QtCore.Qt.Orientation.Horizontal,
                iso_card,
                default_value=0,
                accent_color=accent_hex,
                bipolar=True,
            )
            slider.setObjectName(slider_object_name)
            slider.setRange(int(MIN_GAIN_DB * 10), int(MAX_GAIN_DB * 10))
            slider.setSingleStep(5)
            slider.setPageStep(30)
            slider.setValue(0)
            slider.setToolTip(
                f"{title} isolator gain (double-click to reset to 0.0 dB · Shift+drag for fine)"
            )
            readout = QtWidgets.QLabel("0.0 dB", iso_card)
            readout.setObjectName("DbReadout")
            readout.setFixedWidth(56)
            readout.setAlignment(
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
            )
            kill_btn = QtWidgets.QPushButton(kill_text, iso_card)
            kill_btn.setObjectName("KillButton")
            kill_btn.setCheckable(True)
            kill_btn.setFixedWidth(74)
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
            0, "Low (<246 Hz)", "LOW KILL", "low", "LowSlider", "#EF4444"
        )
        self._mid_slider, self._mid_readout, self._mid_kill_btn = _make_band_row(
            1, "Mid (246-2.5k)", "MID KILL", "mid", "MidSlider", "#22C55E"
        )
        self._high_slider, self._high_readout, self._high_kill_btn = _make_band_row(
            2, "High (>2.5k)", "HIGH KILL", "high", "HighSlider", "#38BDF8"
        )

        # Pocket Carve EQ & Gain row
        carve_lbl = QtWidgets.QLabel("Vocal Pocket", iso_card)
        self._carve_slider = BipolarDbSlider(
            QtCore.Qt.Orientation.Horizontal,
            iso_card,
            default_value=0,
            accent_color="#A78BFA",
            bipolar=True,
        )
        self._carve_slider.setObjectName("CarveSlider")
        self._carve_slider.setRange(-120, 0)
        self._carve_slider.setSingleStep(5)
        self._carve_slider.setValue(0)
        self._carve_slider.setToolTip(
            "Attenuate competing vocal presence frequencies (double-click to reset)"
        )
        self._carve_readout = QtWidgets.QLabel("0.0 dB", iso_card)
        self._carve_readout.setObjectName("DbReadout")
        self._carve_readout.setFixedWidth(54)
        self._carve_readout.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        gain_lbl = QtWidgets.QLabel("Clip Gain", iso_card)
        self._gain_slider = BipolarDbSlider(
            QtCore.Qt.Orientation.Horizontal,
            iso_card,
            default_value=0,
            accent_color="#3B82F6",
            bipolar=True,
        )
        self._gain_slider.setObjectName("GainSlider")
        self._gain_slider.setRange(int(MIN_GAIN_DB * 10), int(MAX_GAIN_DB * 10))
        self._gain_slider.setSingleStep(5)
        self._gain_slider.setValue(0)
        self._gain_slider.setToolTip(
            "Clip channel gain (double-click to reset to 0.0 dB · Shift+drag for fine)"
        )
        self._gain_readout = QtWidgets.QLabel("0.0 dB", iso_card)
        self._gain_readout.setObjectName("DbReadout")
        self._gain_readout.setFixedWidth(54)
        self._gain_readout.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )

        # Place Pocket Carve + Clip Gain side-by-side cleanly on row 3
        sub_row = QtWidgets.QHBoxLayout()
        sub_row.setSpacing(6)
        sub_row.addWidget(carve_lbl)
        sub_row.addWidget(self._carve_slider, stretch=1)
        sub_row.addWidget(self._carve_readout)
        sub_row.addSpacing(8)
        sub_row.addWidget(gain_lbl)
        sub_row.addWidget(self._gain_slider, stretch=1)
        sub_row.addWidget(self._gain_readout)

        band_grid.setColumnStretch(1, 1)
        sliders_col.addLayout(band_grid)
        sliders_col.addLayout(sub_row)
        iso_body.addLayout(sliders_col, stretch=1)

        self._eq_curve = IsolatorCurveWidget(iso_card)
        self._eq_curve.reset_requested.connect(self._on_reset_eq_clicked)
        self._eq_curve.band_drag_started.connect(self._on_curve_band_drag_started)
        self._eq_curve.band_gain_changed.connect(self._on_curve_band_gain_changed)
        self._eq_curve.band_drag_finished.connect(self._on_curve_band_drag_finished)
        self._eq_curve.band_drag_cancelled.connect(self._on_curve_band_drag_cancelled)
        self._eq_curve.band_kill_toggled.connect(self._on_curve_band_kill_toggled)
        iso_body.addWidget(self._eq_curve)
        i_lay.addLayout(iso_body)

        root.addWidget(iso_card, stretch=6)
        self.setWidget(container)

        # Wire transport & extra clip controls
        self._rtz_btn.clicked.connect(self.rtz_requested.emit)
        self._play_btn.clicked.connect(self.play_pause_toggled.emit)
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        self._loop_btn.toggled.connect(self._on_loop_toggled)
        self._mono_btn.toggled.connect(self._on_mono_toggled)
        self._master_bpm_spin.valueChanged.connect(self._on_master_bpm_changed)
        self._tap_btn.clicked.connect(self._on_tap_tempo_clicked)
        self._sync_bpm_btn.clicked.connect(self.sync_bpm_requested.emit)
        self._master_key_combo.currentIndexChanged.connect(self._on_master_key_changed)
        self._device_combo.currentIndexChanged.connect(self._on_audio_device_changed)

        self._reset_eq_btn.clicked.connect(self._on_reset_eq_clicked)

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
        self._eq_curve.installEventFilter(self)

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

    @property
    def reset_eq_button(self) -> QtWidgets.QPushButton:
        return self._reset_eq_btn

    @property
    def low_readout_label(self) -> QtWidgets.QLabel:
        return self._low_readout

    @property
    def loop_button(self) -> QtWidgets.QPushButton:
        return self._loop_btn

    @property
    def tap_button(self) -> QtWidgets.QPushButton:
        return self._tap_btn

    @property
    def sync_bpm_button(self) -> QtWidgets.QPushButton:
        return self._sync_bpm_btn

    @property
    def isolator_curve(self) -> IsolatorCurveWidget:
        return self._eq_curve

    def set_loop_enabled(self, enabled: bool) -> None:
        self._syncing = True
        try:
            with QtCore.QSignalBlocker(self._loop_btn):
                self._loop_btn.setChecked(bool(enabled))
        finally:
            self._syncing = False

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        w = self.width()
        self._eq_curve.setVisible(w >= 1060)
        show_presets = w >= 1340
        for chip in self._eq_preset_chips:
            chip.setVisible(show_presets)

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
                self._play_btn.setIcon(
                    _make_studio_icon(
                        "pause" if playing else "play",
                        color="#FFFFFF" if playing else "#A7F3D0",
                    )
                )
            if not playing:
                self._level_meter.reset()
        finally:
            self._syncing = False

    def set_level_meter(self, left_norm: float, right_norm: float) -> None:
        """Update the compact studio L/R peak LED bar."""
        self._level_meter.set_levels(left_norm, right_norm)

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
        """Reset active slider/EQ-curve drag flags & anchors when cancelling via Escape."""
        self._dragging_isolator = False
        self._dragging_gain = False
        for slider in (
            self._low_slider,
            self._mid_slider,
            self._high_slider,
            self._carve_slider,
            self._gain_slider,
        ):
            slider.cancel_fine_drag(emit_released=False)
        self._eq_curve.cancel_active_drag(emit_finished=False)

    def finish_active_slider_transactions(self) -> None:
        """Commit any open slider/EQ-curve drag transaction before clip selection switches."""
        if self._dragging_isolator and self._active_clip_id is not None:
            self._dragging_isolator = False
            self.isolator_edit_finished.emit(self._active_clip_id)
        if self._dragging_gain and self._active_clip_id is not None:
            self._dragging_gain = False
            self.mix_edit_finished.emit(self._active_clip_id)
        for slider in (
            self._low_slider,
            self._mid_slider,
            self._high_slider,
            self._carve_slider,
            self._gain_slider,
        ):
            slider.cancel_fine_drag(emit_released=False)
        self._eq_curve.cancel_active_drag(emit_finished=False)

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
                self._reset_eq_btn,
                self._hpf_check,
                self._carve_slider,
                self._gain_slider,
                self._mute_btn,
                self._solo_btn,
                *self._eq_preset_chips,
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
        for lbl, killed, val_db in (
            (self._low_readout, iso.low_kill, iso.low_gain_db),
            (self._mid_readout, iso.mid_kill, iso.mid_gain_db),
            (self._high_readout, iso.high_kill, iso.high_gain_db),
        ):
            lbl.setText("KILL" if killed else f"{val_db:+.1f} dB")
            if bool(lbl.property("killed")) != bool(killed):
                lbl.setProperty("killed", bool(killed))
                st = lbl.style()
                if st is not None:
                    st.unpolish(lbl)
                    st.polish(lbl)
        self._carve_readout.setText(f"{iso.vocal_pocket_carve_db:.1f} dB")
        self._gain_readout.setText(f"{self._current_gain_db:+.1f} dB")
        self._low_slider.set_killed(iso.low_kill)
        self._mid_slider.set_killed(iso.mid_kill)
        self._high_slider.set_killed(iso.high_kill)
        self._eq_curve.set_isolator(iso, has_clip=self._active_clip_id is not None)

    def _on_reset_eq_clicked(self) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        next_iso = replace(
            self._current_isolator,
            low_gain_db=0.0,
            mid_gain_db=0.0,
            high_gain_db=0.0,
            low_kill=False,
            mid_kill=False,
            high_kill=False,
            vocal_pocket_carve_db=0.0,
        )
        self._current_isolator = next_iso
        self._syncing = True
        try:
            with (
                QtCore.QSignalBlocker(self._low_slider),
                QtCore.QSignalBlocker(self._mid_slider),
                QtCore.QSignalBlocker(self._high_slider),
                QtCore.QSignalBlocker(self._low_kill_btn),
                QtCore.QSignalBlocker(self._mid_kill_btn),
                QtCore.QSignalBlocker(self._high_kill_btn),
                QtCore.QSignalBlocker(self._carve_slider),
            ):
                self._low_slider.setValue(0)
                self._mid_slider.setValue(0)
                self._high_slider.setValue(0)
                self._low_kill_btn.setChecked(False)
                self._mid_kill_btn.setChecked(False)
                self._high_kill_btn.setChecked(False)
                self._carve_slider.setValue(0)
            self._refresh_readouts()
        finally:
            self._syncing = False
        self.isolator_live_changed.emit(self._active_clip_id, next_iso, True)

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

    def _on_loop_toggled(self, checked: bool) -> None:
        if not self._syncing:
            self.loop_toggled.emit(bool(checked))

    def _on_tap_tempo_clicked(self) -> None:
        bpm = self._tap_tracker.tap()
        if bpm is not None:
            self._master_bpm_spin.setValue(bpm)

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

    def _on_curve_band_drag_started(self, band_name: str) -> None:
        self._on_iso_slider_pressed(band_name)

    def _on_curve_band_gain_changed(self, band_name: str, gain_db: float, commit: bool) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        slider_map = {
            "low": (self._low_slider, self._low_kill_btn),
            "mid": (self._mid_slider, self._mid_kill_btn),
            "high": (self._high_slider, self._high_kill_btn),
        }
        target = slider_map.get(band_name)
        if target is None:
            return
        slider, kill_btn = target
        clamped_int = max(slider.minimum(), min(slider.maximum(), round(float(gain_db) * 10.0)))
        self._syncing = True
        try:
            with QtCore.QSignalBlocker(slider), QtCore.QSignalBlocker(kill_btn):
                slider.setValue(clamped_int)
                if commit or abs(gain_db) > 0.0:
                    kill_btn.setChecked(False)
        finally:
            self._syncing = False
        next_iso = self._build_isolator_from_widgets()
        self._current_isolator = next_iso
        self._refresh_readouts()
        self.isolator_live_changed.emit(
            self._active_clip_id,
            next_iso,
            bool(commit) or (not self._dragging_isolator),
        )

    def _on_curve_band_drag_finished(self) -> None:
        self._on_iso_slider_released()

    def _on_curve_band_drag_cancelled(self) -> None:
        if self._dragging_isolator:
            self.cancel_active_slider_transactions()
            self.slider_edit_cancelled.emit()

    def _on_curve_band_kill_toggled(self, band_name: str) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        kill_map = {
            "low": self._low_kill_btn,
            "mid": self._mid_kill_btn,
            "high": self._high_kill_btn,
        }
        btn = kill_map.get(band_name)
        if btn is not None and btn.isEnabled():
            btn.setChecked(not btn.isChecked())

    def _on_kill_toggled(self, _band_name: str) -> None:
        if self._syncing or self._active_clip_id is None:
            return
        # Full-Kill preserves underlying slider dB values untouched!
        next_iso = self._build_isolator_from_widgets()
        self._current_isolator = next_iso
        self._refresh_readouts()
        self.isolator_live_changed.emit(self._active_clip_id, next_iso, not self._dragging_isolator)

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

    download_finished = QtCore.Signal(bool, str)  # (ok, model_id)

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
        self.setMinimumSize(1240, 620)
        self.resize(1380, 700)
        self.setStyleSheet(STUDIO_DARK_QSS)

        self._manager = model_manager
        self._file_picker = file_picker
        self._downloader = downloader
        self._download_handle: _ActiveBackgroundHandle | None = None
        self._dl_cancel_requested = False
        self._dl_progress_lock = threading.Lock()
        self._dl_progress_pct: int = -1
        self._dl_progress_msg: str | None = None
        self._dl_poll_timer = QtCore.QTimer(self)
        self._dl_poll_timer.setInterval(80)
        self._dl_poll_timer.timeout.connect(self._poll_download_progress)
        self._closed = False
        self._alive_flag: list[bool] = [True]
        self.destroyed.connect(lambda _obj=None, flag=self._alive_flag: flag.__setitem__(0, False))
        # Snapshot custom entries registered on the initial manager so tier toggles preserve them
        self._custom_entries: dict[str, ModelCatalogEntry] = {}
        builtin_ids = {entry.model_id for entry in BUILTIN_MODEL_CATALOG}
        for entry in model_manager.list_models(include_unavailable_opt_in=True):
            if entry.model_id not in builtin_ids:
                self._custom_entries[entry.model_id] = entry

        self._catalog_model = ModelCatalogTableModel(self._manager, parent=self)
        self._excluded_model = ExcludedModelsTableModel(parent=self)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Consistent Modern Dialog Header Banner
        hdr_banner = QtWidgets.QFrame(self)
        hdr_banner.setObjectName("DialogHeaderBanner")
        hb_lay = QtWidgets.QHBoxLayout(hdr_banner)
        hb_lay.setContentsMargins(12, 10, 12, 10)
        hb_lay.setSpacing(10)

        icon_lbl = QtWidgets.QLabel(hdr_banner)
        icon_lbl.setPixmap(_make_studio_icon("models", color="#38BDF8", size=22).pixmap(22, 22))
        hb_lay.addWidget(icon_lbl)

        hb_text = QtWidgets.QVBoxLayout()
        hb_text.setSpacing(2)
        hb_title = QtWidgets.QLabel("Model Manager", hdr_banner)
        hb_title.setObjectName("DialogHeaderTitle")
        hb_sub = QtWidgets.QLabel(
            "SHA-256 Verified ONNX & Beat Checkpoints  ·  On-Demand Local & Network Install",
            hdr_banner,
        )
        hb_sub.setObjectName("MutedLabel")
        hb_text.addWidget(hb_title)
        hb_text.addWidget(hb_sub)
        hb_lay.addLayout(hb_text, stretch=1)

        tb_pill = QtWidgets.QLabel("TRACK B", hdr_banner)
        tb_pill.setObjectName("TrackBPill")
        hb_lay.addWidget(tb_pill)
        root.addWidget(hdr_banner)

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

        self._progress_bar = QtWidgets.QProgressBar(self)
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setVisible(False)
        root.addWidget(self._progress_bar)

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
        self._catalog_view.setShowGrid(False)
        self._catalog_view.verticalHeader().setVisible(False)
        self._catalog_view.verticalHeader().setDefaultSectionSize(28)
        cat_hdr = self._catalog_view.horizontalHeader()
        cat_hdr.setDefaultAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        cat_hdr.setMinimumSectionSize(60)
        cat_hdr.setStretchLastSection(False)
        cat_hdr.setSectionResizeMode(
            int(ModelCatalogColumn.NAME), QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        for col_enum, width in (
            (ModelCatalogColumn.TASK, 162),
            (ModelCatalogColumn.LICENSE_TIER, 166),
            (ModelCatalogColumn.SIZE_MB, 74),
            (ModelCatalogColumn.STATUS, 172),
            (ModelCatalogColumn.SHA256, 130),
            (ModelCatalogColumn.ATTRIBUTION, 176),
            (ModelCatalogColumn.RUNTIME, 138),
        ):
            cat_hdr.setSectionResizeMode(
                int(col_enum), QtWidgets.QHeaderView.ResizeMode.Interactive
            )
            self._catalog_view.setColumnWidth(int(col_enum), width)
        cat_lay.addWidget(self._catalog_view, stretch=1)

        act_row = QtWidgets.QHBoxLayout()
        act_row.setSpacing(8)
        self._download_pack_btn = QtWidgets.QPushButton("Download Recommended Pack", cat_tab)
        self._download_pack_btn.setObjectName("PrimaryButton")
        self._download_pack_btn.setToolTip(
            "Download & SHA-256 verify the curated Track-B ONNX pack "
            "(SCNet 4-Stem, Kim Vocal 2, Inst HQ 3, Karaoke 2, Beat This small0)."
        )
        _no_focus(self._download_pack_btn)
        act_row.addWidget(self._download_pack_btn)

        self._download_btn = QtWidgets.QPushButton("Download Selected", cat_tab)
        _no_focus(self._download_btn)
        act_row.addWidget(self._download_btn)

        self._install_file_btn = QtWidgets.QPushButton("Install from Local File...", cat_tab)
        _no_focus(self._install_file_btn)
        act_row.addWidget(self._install_file_btn)

        self._register_onnx_btn = QtWidgets.QPushButton("Register Local ONNX...", cat_tab)
        _no_focus(self._register_onnx_btn)
        act_row.addWidget(self._register_onnx_btn)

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
        self._excluded_view.setShowGrid(False)
        self._excluded_view.verticalHeader().setVisible(False)
        self._excluded_view.verticalHeader().setDefaultSectionSize(28)
        exc_hdr = self._excluded_view.horizontalHeader()
        exc_hdr.setDefaultAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        exc_hdr.setStretchLastSection(True)
        for col_i, width in enumerate((182, 82, 126, 94, 248)):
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

        # Wire interactive buttons non-blockingly off the Qt GUI thread
        self._opt_gpl_check.toggled.connect(self._on_opt_in_changed)
        self._opt_unstated_check.toggled.connect(self._on_opt_in_changed)
        self._download_pack_btn.clicked.connect(self.start_download_recommended_pack_async)
        self._install_file_btn.clicked.connect(self.start_install_selected_from_file_async)
        self._register_onnx_btn.clicked.connect(self.start_register_custom_onnx_async)
        self._download_btn.clicked.connect(self.start_download_selected_async)
        self._verify_btn.clicked.connect(self.start_verify_selected_async)
        self._verify_all_btn.clicked.connect(self.start_verify_all_installed_async)

        sel_model = self._catalog_view.selectionModel()
        if sel_model is not None:
            sel_model.selectionChanged.connect(self._on_catalog_selection_changed)

        self._catalog_model.dataChanged.connect(
            lambda *_args: self._refresh_recommended_pack_button()
        )
        self._catalog_model.modelReset.connect(self._refresh_recommended_pack_button)

        if self._catalog_model.rowCount() > 0:
            self._catalog_view.selectRow(0)
        self._refresh_notices_text()
        self._refresh_recommended_pack_button()
        self._on_catalog_selection_changed()

    def _refresh_recommended_pack_button(self) -> None:
        installed, total = self._manager.recommended_pack_status()
        verified = sum(
            1
            for mid in RECOMMENDED_PACK_MODEL_IDS
            if self._catalog_model.status_for_model(mid) is ModelStatusKind.VERIFIED_OK
        )
        if installed >= total and verified >= total and total > 0:
            self._download_pack_btn.setText(f"Recommended Pack Ready ({verified}/{total})")
            self._download_pack_btn.setObjectName("ReadyPackButton")
        elif installed >= total and total > 0:
            self._download_pack_btn.setText(f"Verify Recommended Pack ({installed}/{total})")
            self._download_pack_btn.setObjectName("PrimaryButton")
        else:
            self._download_pack_btn.setText("Download Recommended Pack")
            self._download_pack_btn.setObjectName("PrimaryButton")
        st = self._download_pack_btn.style()
        if st is not None:
            st.unpolish(self._download_pack_btn)
            st.polish(self._download_pack_btn)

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

    @property
    def progress_bar(self) -> QtWidgets.QProgressBar:
        return self._progress_bar

    @property
    def download_button(self) -> QtWidgets.QPushButton:
        return self._download_btn

    @property
    def download_recommended_pack_button(self) -> QtWidgets.QPushButton:
        return self._download_pack_btn

    @property
    def register_onnx_button(self) -> QtWidgets.QPushButton:
        return self._register_onnx_btn

    @property
    def is_downloading(self) -> bool:
        return self._download_handle is not None and self._download_handle.is_running

    def _is_ui_alive(self) -> bool:
        return (not self._closed) and self._alive_flag[0] and _qobject_alive(self)

    def _is_dl_cancel_requested(self) -> bool:
        return self._dl_cancel_requested

    def _set_busy(self, busy: bool) -> None:
        for widget in (
            self._download_pack_btn,
            self._install_file_btn,
            self._register_onnx_btn,
            self._download_btn,
            self._verify_btn,
            self._verify_all_btn,
            self._opt_gpl_check,
            self._opt_unstated_check,
        ):
            widget.setEnabled(not busy)
        if not busy:
            self._progress_bar.setRange(0, 0)
        self._progress_bar.setVisible(busy)

    def _poll_download_progress(self) -> None:
        if not self._is_ui_alive():
            return
        with self._dl_progress_lock:
            pct = self._dl_progress_pct
            msg = self._dl_progress_msg
        if pct >= 0:
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(min(100, pct))
        if msg:
            self._set_status(msg, severity="info")

    def _on_catalog_selection_changed(self) -> None:
        if self.is_downloading:
            return
        entry = self.selected_entry()
        if entry is None:
            return
        compat = entry.runtime_compatibility
        if not entry.is_onnx_runtime_ready:
            self._set_status(
                f"{entry.display_name}: {compat}. Convert to .onnx and use "
                "'Register Local ONNX...' to run with ONNX Runtime.",
                severity="info",
            )
        elif not entry.has_download_url and self._downloader is None:
            self._set_status(
                f"{entry.display_name}: {compat} (local install via "
                "'Install from Local File...' or 'Register Local ONNX...').",
                severity="info",
            )
        else:
            self._set_status(
                f"{entry.display_name}: {compat}. Ready to install or verify SHA-256.",
                severity="info",
            )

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
        self._refresh_recommended_pack_button()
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

    def register_custom_onnx_from_file(
        self,
        source_path: Path | None = None,
        *,
        task: ModelTask | None = None,
        display_name: str | None = None,
        model_id: str | None = None,
    ) -> bool:
        """Register and install a user-supplied local ``.onnx`` checkpoint under Track B."""
        chosen = source_path
        if chosen is None:
            picked, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Register Local Track-B ONNX Checkpoint",
                str(self._manager.models_dir),
                "ONNX Model (*.onnx);;All Files (*)",
            )
            chosen = Path(picked) if picked else None
        if chosen is None:
            return False

        try:
            installed = self._manager.install_custom_onnx(
                chosen,
                model_id=model_id,
                display_name=display_name,
                task=task,
                overwrite=True,
            )
        except (MashupStudioError, KeyError, OSError) as err:
            self._set_status(f"Custom ONNX registration failed: {err}", severity="error")
            return False

        self._custom_entries[installed.model_id] = installed.entry
        self._catalog_model.refresh_from_manager()
        self._catalog_model.mark_model_status(installed.model_id, ModelStatusKind.VERIFIED_OK)
        row_idx = self._catalog_model.row_for_model_id(installed.model_id)
        if row_idx is not None:
            self._catalog_view.selectRow(row_idx)
        self._refresh_notices_text()
        self._set_status(
            f"Registered & SHA-256 verified local ONNX {installed.entry.display_name} "
            f"({installed.size_bytes:,} B).",
            severity="ok",
        )
        return True

    def start_install_selected_from_file_async(self) -> bool:
        """Non-blocking interactive local-file install & SHA-256 verification."""
        if self.is_downloading:
            return False
        entry = self.selected_entry()
        if entry is None:
            self._set_status(
                "Select a model row before installing from a local file.", severity="error"
            )
            return False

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
        manager = self._manager

        self._set_busy(True)
        self._set_status(
            f"Copying & SHA-256 verifying {entry.display_name}...",
            severity="info",
        )
        handle_box: list[_ActiveBackgroundHandle] = []

        def _on_ok(installed_obj: object) -> None:
            if not self._is_ui_alive():
                return
            self._set_busy(False)
            self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.VERIFIED_OK)
            size_b = int(getattr(installed_obj, "size_bytes", 0))
            self._set_status(
                f"Installed and SHA-256 verified {entry.display_name} ({size_b:,} B).",
                severity="ok",
            )
            self.download_finished.emit(True, entry.model_id)

        def _on_err(err_obj: object) -> None:
            if not self._is_ui_alive():
                return
            self._set_busy(False)
            self._reconcile_status_after_error(
                entry,
                was_installed_before=was_installed,
                prev_status=prev_status,
            )
            self._set_status(f"Install failed for {entry.model_id}: {err_obj}", severity="error")
            self.download_finished.emit(False, entry.model_id)

        def _on_done() -> None:
            if not self._alive_flag[0]:
                return
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None

        handle = _launch_background_task(
            lambda: manager.install_from_file(
                entry.model_id,
                chosen,
                overwrite=True,
                quarantine_corrupted=True,
            ),
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_done,
            name=f"mashup-model-install-{entry.model_id}",
        )
        handle_box.append(handle)
        self._download_handle = handle
        return True

    def start_register_custom_onnx_async(self) -> bool:
        """Non-blocking interactive registration of a local ``.onnx`` checkpoint."""
        if self.is_downloading:
            return False
        picked, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Register Local Track-B ONNX Checkpoint",
            str(self._manager.models_dir),
            "ONNX Model (*.onnx);;All Files (*)",
        )
        if not picked:
            return False
        chosen = Path(picked)
        # Snapshot immutable manager configuration so the worker thread NEVER mutates self._manager
        models_dir = self._manager.models_dir
        layout = self._manager.layout
        allow_gpl = self._manager.allow_gpl_external_data
        allow_unstated = self._manager.allow_unstated_verify
        allow_insecure = self._manager.allow_insecure_schemes
        self._set_busy(True)
        self._set_status(f"Hashing & registering {chosen.name}...", severity="info")
        handle_box: list[_ActiveBackgroundHandle] = []

        def _work_register() -> object:
            worker_mgr = ModelManager(
                models_dir=models_dir,
                layout=layout,
                allow_gpl_external_data=allow_gpl,
                allow_unstated_verify=allow_unstated,
                allow_insecure_schemes=allow_insecure,
                include_builtin_catalog=True,
            )
            return worker_mgr.install_custom_onnx(chosen, task=None, overwrite=True)

        def _on_ok(installed_obj: object) -> None:
            if not self._is_ui_alive():
                return
            self._set_busy(False)
            entry_obj = getattr(installed_obj, "entry", None)
            model_id_str = str(getattr(installed_obj, "model_id", chosen.stem))
            size_b = int(getattr(installed_obj, "size_bytes", 0))
            if isinstance(entry_obj, ModelCatalogEntry):
                self._custom_entries[model_id_str] = entry_obj
                with contextlib.suppress(LicenseComplianceError, ContractValidationError):
                    self._manager.register_model(entry_obj, overwrite=True)
            self._manager.reload_verified_receipts()
            self._catalog_model.refresh_from_manager()
            self._catalog_model.mark_model_status(model_id_str, ModelStatusKind.VERIFIED_OK)
            row_idx = self._catalog_model.row_for_model_id(model_id_str)
            if row_idx is not None:
                self._catalog_view.selectRow(row_idx)
            self._refresh_notices_text()
            self._refresh_recommended_pack_button()
            self._set_status(
                f"Registered & SHA-256 verified local ONNX {chosen.name} ({size_b:,} B).",
                severity="ok",
            )
            self.download_finished.emit(True, model_id_str)

        def _on_err(err_obj: object) -> None:
            if not self._is_ui_alive():
                return
            self._set_busy(False)
            self._set_status(f"Custom ONNX registration failed: {err_obj}", severity="error")
            self.download_finished.emit(False, chosen.stem)

        def _on_done() -> None:
            if not self._alive_flag[0]:
                return
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None

        handle = _launch_background_task(
            _work_register,
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_done,
            name="mashup-model-register-onnx",
        )
        handle_box.append(handle)
        self._download_handle = handle
        return True

    def start_verify_selected_async(self) -> bool:
        """Non-blocking interactive SHA-256 verification of the selected model."""
        if self.is_downloading:
            return False
        entry = self.selected_entry()
        if entry is None:
            self._set_status("Select a model row before verifying.", severity="error")
            return False
        dest = self._manager.models_dir / entry.filename
        was_installed = dest.is_file()
        prev_status = self._catalog_model.status_for_model(entry.model_id)
        manager = self._manager

        self._set_busy(True)
        self._set_status(f"Verifying SHA-256 for {entry.display_name}...", severity="info")
        handle_box: list[_ActiveBackgroundHandle] = []

        def _on_ok(verified_obj: object) -> None:
            if not self._is_ui_alive():
                return
            self._set_busy(False)
            self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.VERIFIED_OK)
            self._refresh_recommended_pack_button()
            name_str = verified_obj.name if isinstance(verified_obj, Path) else entry.filename
            self._set_status(
                f"SHA-256 verified OK for {entry.display_name} ({name_str}).",
                severity="ok",
            )
            self.download_finished.emit(True, entry.model_id)

        def _on_err(err_obj: object) -> None:
            if not self._is_ui_alive():
                return
            self._set_busy(False)
            self._reconcile_status_after_error(
                entry,
                was_installed_before=was_installed,
                prev_status=prev_status,
                verified_existing_disk_file=was_installed,
            )
            self._set_status(
                f"Verification failed for {entry.model_id}: {err_obj}", severity="error"
            )
            self.download_finished.emit(False, entry.model_id)

        def _on_done() -> None:
            if not self._alive_flag[0]:
                return
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None

        handle = _launch_background_task(
            lambda: manager.verify_installed(
                entry.model_id,
                remove_corrupted=False,
                quarantine_corrupted=True,
            ),
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_done,
            name=f"mashup-model-verify-{entry.model_id}",
        )
        handle_box.append(handle)
        self._download_handle = handle
        return True

    def start_verify_all_installed_async(self) -> bool:
        """Non-blocking interactive bulk SHA-256 audit of all installed checkpoints."""
        if self.is_downloading:
            return False
        manager = self._manager
        self._set_busy(True)
        self._set_status(
            "Auditing SHA-256 integrity of all installed checkpoints...", severity="info"
        )
        handle_box: list[_ActiveBackgroundHandle] = []

        def _on_ok(results_obj: object) -> None:
            if not self._is_ui_alive():
                return
            self._set_busy(False)
            if isinstance(results_obj, dict):
                self._catalog_model.apply_verification_results(results_obj)
                self._refresh_recommended_pack_button()
                if not results_obj:
                    self._set_status(
                        "No permitted models are currently installed on disk.", severity="info"
                    )
                else:
                    ok_count = sum(1 for res in results_obj.values() if res.verified)
                    bad_count = len(results_obj) - ok_count
                    if bad_count > 0:
                        self._set_status(
                            f"Audit complete: {ok_count} verified OK, "
                            f"{bad_count} corrupted/quarantined.",
                            severity="error",
                        )
                    else:
                        self._set_status(
                            f"Audit complete: all {ok_count} installed checkpoint(s) "
                            "SHA-256 verified OK.",
                            severity="ok",
                        )
            self.download_finished.emit(True, "__all__")

        def _on_err(err_obj: object) -> None:
            if not self._is_ui_alive():
                return
            self._set_busy(False)
            self._set_status(f"Bulk verification failed: {err_obj}", severity="error")
            self.download_finished.emit(False, "__all__")

        def _on_done() -> None:
            if not self._alive_flag[0]:
                return
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None

        handle = _launch_background_task(
            lambda: manager.verify_all_installed(
                remove_corrupted=False,
                quarantine_corrupted=True,
            ),
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_done,
            name="mashup-model-verify-all",
        )
        handle_box.append(handle)
        self._download_handle = handle
        return True

    def download_selected_model(self) -> bool:
        """Download/install the selected model using the configured or default downloader."""
        entry = self.selected_entry()
        if entry is None:
            self._set_status("Select a model row before downloading.", severity="error")
            return False

        if self._downloader is None and not entry.has_download_url:
            self._set_status(
                f"No remote download URL configured for {entry.display_name} "
                f"({entry.runtime_compatibility}); "
                "use 'Install from Local File...' or 'Register Local ONNX...'.",
                severity="error",
            )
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

    def start_download_selected_async(self) -> bool:
        """Non-blocking background download/install for interactive GUI triggers."""
        if self.is_downloading:
            return False
        entry = self.selected_entry()
        if entry is None:
            self._set_status("Select a model row before downloading.", severity="error")
            return False

        if self._downloader is None and not entry.has_download_url:
            self._set_status(
                f"No remote download URL configured for {entry.display_name} "
                f"({entry.runtime_compatibility}); "
                "use 'Install from Local File...' or 'Register Local ONNX...'.",
                severity="error",
            )
            return False

        dest = self._manager.models_dir / entry.filename
        was_installed = dest.is_file()
        prev_status = self._catalog_model.status_for_model(entry.model_id)
        manager = self._manager
        downloader = self._downloader

        self._dl_cancel_requested = False
        self._set_busy(True)
        with self._dl_progress_lock:
            self._dl_progress_pct = 0
            self._dl_progress_msg = f"Downloading and SHA-256 verifying {entry.display_name}..."
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._set_status(
            f"Downloading and SHA-256 verifying {entry.display_name}...",
            severity="info",
        )
        self._dl_poll_timer.start()

        handle_box: list[_ActiveBackgroundHandle] = []

        def _on_progress(downloaded: int, total: int | None) -> None:
            if total is not None and total > 0:
                pct = min(99, round(100.0 * float(downloaded) / float(total)))
                mb_done = downloaded / 1_048_576.0
                mb_tot = total / 1_048_576.0
                txt = (
                    f"Downloading {entry.display_name}: {mb_done:.1f} / {mb_tot:.1f} MB ({pct}%)..."
                )
            else:
                pct = -1
                txt = f"Downloading {entry.display_name}: {downloaded / 1_048_576.0:.1f} MB..."
            with self._dl_progress_lock:
                self._dl_progress_pct = pct
                self._dl_progress_msg = txt

        def _on_ok(installed_obj: object) -> None:
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None
            if not self._is_ui_alive():
                return
            with contextlib.suppress(RuntimeError):
                self._dl_poll_timer.stop()
            self._set_busy(False)
            self._catalog_model.mark_model_status(entry.model_id, ModelStatusKind.VERIFIED_OK)
            size_b = int(getattr(installed_obj, "size_bytes", 0))
            self._set_status(
                f"Downloaded and SHA-256 verified {entry.display_name} ({size_b:,} B).",
                severity="ok",
            )
            self.download_finished.emit(True, entry.model_id)

        def _on_err(err_obj: object) -> None:
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None
            if not self._is_ui_alive():
                return
            with contextlib.suppress(RuntimeError):
                self._dl_poll_timer.stop()
            self._set_busy(False)
            self._reconcile_status_after_error(
                entry,
                was_installed_before=was_installed,
                prev_status=prev_status,
            )
            self._set_status(f"Download failed for {entry.model_id}: {err_obj}", severity="error")
            self.download_finished.emit(False, entry.model_id)

        def _on_thread_done() -> None:
            if not self._alive_flag[0]:
                return
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None

        handle = _launch_background_task(
            lambda: manager.download_model(
                entry.model_id,
                downloader=downloader,
                overwrite=True,
                quarantine_corrupted=True,
                progress_callback=_on_progress if downloader is None else None,
                cancel_check=self._is_dl_cancel_requested,
            ),
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_thread_done,
            name=f"mashup-model-dl-{entry.model_id}",
        )
        handle_box.append(handle)
        self._download_handle = handle
        return True

    def start_download_recommended_pack_async(self) -> bool:
        """Download and SHA-256 verify all missing Track-B Recommended Pack ONNX models."""
        if self.is_downloading:
            return False
        manager = self._manager
        downloader = self._downloader
        targets: list[ModelCatalogEntry] = []
        for mid in RECOMMENDED_PACK_MODEL_IDS:
            with contextlib.suppress(KeyError, LicenseComplianceError):
                ent = manager.get_entry(mid)
                if ent.has_download_url or downloader is not None:
                    targets.append(ent)

        if not targets:
            self._set_status(
                "No downloadable Track-B Recommended Pack models available in current tier policy.",
                severity="error",
            )
            self.download_finished.emit(False, "__recommended_pack__")
            return False

        snapshots: dict[str, tuple[bool, ModelStatusKind]] = {}
        for ent in targets:
            dest = manager.models_dir / ent.filename
            snapshots[ent.model_id] = (
                dest.is_file(),
                self._catalog_model.status_for_model(ent.model_id),
            )

        self._dl_cancel_requested = False
        self._set_busy(True)
        with self._dl_progress_lock:
            self._dl_progress_pct = 0
            self._dl_progress_msg = (
                f"Downloading Track-B Recommended Pack (1/{len(targets)}): "
                f"{targets[0].display_name}..."
            )
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._set_status(self._dl_progress_msg or "", severity="info")
        self._dl_poll_timer.start()

        handle_box: list[_ActiveBackgroundHandle] = []
        completed_ids: list[str] = []
        verified_existing_failed_ids: set[str] = set()

        def _work_pack() -> tuple[list[str], list[tuple[str, str]]]:
            installed_ids: list[str] = []
            failures: list[tuple[str, str]] = []
            total_count = len(targets)
            for idx, ent in enumerate(targets):
                if self._is_dl_cancel_requested():
                    break
                base_pct = (100.0 * idx) / float(total_count)
                span_pct = 100.0 / float(total_count)

                def _cb(
                    downloaded: int,
                    total: int | None,
                    *,
                    _idx: int = idx,
                    _ent: ModelCatalogEntry = ent,
                    _base: float = base_pct,
                    _span: float = span_pct,
                ) -> None:
                    frac = (
                        min(1.0, float(downloaded) / float(total))
                        if (total is not None and total > 0)
                        else 0.0
                    )
                    pct = min(99, round(_base + (_span * frac)))
                    mb_done = downloaded / 1_048_576.0
                    size_note = (
                        f"{mb_done:.1f} / {total / 1_048_576.0:.1f} MB"
                        if (total is not None and total > 0)
                        else f"{mb_done:.1f} MB"
                    )
                    with self._dl_progress_lock:
                        self._dl_progress_pct = pct
                        self._dl_progress_msg = (
                            f"Downloading Pack ({_idx + 1}/{total_count}): "
                            f"{_ent.display_name} ({size_note})..."
                        )

                try:
                    # Verify existing file via SHA-256 first; quarantine & re-download if corrupt.
                    if manager.is_installed(ent.model_id):
                        verified_existing_failed_ids.add(ent.model_id)
                        try:
                            manager.verify_installed(
                                ent.model_id,
                                remove_corrupted=False,
                                quarantine_corrupted=True,
                            )
                            verified_existing_failed_ids.discard(ent.model_id)
                            installed_ids.append(ent.model_id)
                            completed_ids.append(ent.model_id)
                            continue
                        except CacheIntegrityError:
                            pass
                    manager.download_model(
                        ent.model_id,
                        downloader=downloader,
                        overwrite=False,
                        quarantine_corrupted=True,
                        progress_callback=_cb if downloader is None else None,
                        cancel_check=self._is_dl_cancel_requested,
                    )
                    verified_existing_failed_ids.discard(ent.model_id)
                    installed_ids.append(ent.model_id)
                    completed_ids.append(ent.model_id)
                except (MashupStudioError, KeyError, OSError) as err:
                    if self._is_dl_cancel_requested():
                        break
                    failures.append((ent.display_name, str(err)))
            return (installed_ids, failures)

        def _on_ok(res_obj: object) -> None:
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None
            if not self._is_ui_alive():
                return
            with contextlib.suppress(RuntimeError):
                self._dl_poll_timer.stop()
            self._set_busy(False)
            installed_ids: list[str] = []
            failures: list[tuple[str, str]] = []
            if isinstance(res_obj, tuple) and len(res_obj) == 2:
                installed_ids, failures = res_obj
            installed_set = set(installed_ids)
            for mid in installed_ids:
                self._catalog_model.mark_model_status(mid, ModelStatusKind.VERIFIED_OK)
            for ent in targets:
                if ent.model_id in installed_set:
                    continue
                was_installed, prev_status = snapshots[ent.model_id]
                self._reconcile_status_after_error(
                    ent,
                    was_installed_before=was_installed,
                    prev_status=prev_status,
                    verified_existing_disk_file=(
                        was_installed and ent.model_id in verified_existing_failed_ids
                    ),
                )
            self._refresh_recommended_pack_button()
            if not failures:
                self._set_status(
                    f"Installed and SHA-256 verified {len(installed_ids)} Track-B Recommended "
                    "Pack model(s).",
                    severity="ok",
                )
                self.download_finished.emit(True, "__recommended_pack__")
            else:
                first_name, first_err = failures[0]
                self._set_status(
                    f"Installed {len(installed_ids)} model(s); {len(failures)} failed "
                    f"({first_name}: {first_err}).",
                    severity="error",
                )
                self.download_finished.emit(False, "__recommended_pack__")

        def _on_err(err_obj: object) -> None:
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None
            if not self._is_ui_alive():
                return
            with contextlib.suppress(RuntimeError):
                self._dl_poll_timer.stop()
            self._set_busy(False)
            completed_set = set(completed_ids)
            for mid in completed_ids:
                self._catalog_model.mark_model_status(mid, ModelStatusKind.VERIFIED_OK)
            for ent in targets:
                if ent.model_id in completed_set:
                    continue
                was_installed, prev_status = snapshots[ent.model_id]
                self._reconcile_status_after_error(
                    ent,
                    was_installed_before=was_installed,
                    prev_status=prev_status,
                    verified_existing_disk_file=(
                        was_installed and ent.model_id in verified_existing_failed_ids
                    ),
                )
            self._refresh_recommended_pack_button()
            self._set_status(f"Recommended Pack download failed: {err_obj}", severity="error")
            self.download_finished.emit(False, "__recommended_pack__")

        def _on_done() -> None:
            if not self._alive_flag[0]:
                return
            if handle_box and self._download_handle is handle_box[0]:
                self._download_handle = None

        handle = _launch_background_task(
            _work_pack,
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_done,
            name="mashup-model-dl-pack",
        )
        handle_box.append(handle)
        self._download_handle = handle
        return True

    def _finish_closing(self) -> None:
        self._closed = True
        self._dl_cancel_requested = True
        with contextlib.suppress(RuntimeError):
            self._dl_poll_timer.stop()
        if self._download_handle is not None:
            self._download_handle.join_briefly(0.25)

    def accept(self) -> None:
        self._finish_closing()
        super().accept()

    def reject(self) -> None:
        self._finish_closing()
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._finish_closing()
        super().closeEvent(event)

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
        self._refresh_recommended_pack_button()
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
        self._refresh_recommended_pack_button()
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
    """Normalize a 1D or 2D (mono/stereo/>2ch surround) buffer into contiguous stereo float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        if arr.size == 0:
            raise AudioProcessingError(f"Audio buffer for {label!r} is empty.")
        stereo = np.stack((arr, arr), axis=1)
    elif arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] < 1:
            raise AudioProcessingError(
                f"Audio buffer for {label!r} must have shape (frames, channels>=1), "
                f"got {arr.shape}."
            )
        if arr.shape[1] == 1:
            stereo = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] == 2:
            stereo = arr
        else:
            stereo = _downmix_multichannel_to_stereo(arr)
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
        snapshot_provider: Callable[
            [MashupProjectManifest],
            Callable[
                [],
                NDArray[np.float32]
                | tuple[NDArray[np.float32], Mapping[StemKind, NDArray[np.float32]] | None],
            ],
        ]
        | None = None,
        async_export: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Mashup — Mastering & DJ Ecosystem (Track B)")
        self.resize(680, 648)
        self.setStyleSheet(STUDIO_DARK_QSS)

        self._manifest = manifest
        self._audio_provider = audio_provider
        self._snapshot_provider = snapshot_provider
        self._masterer = masterer
        self._stem_muxer = stem_muxer
        self._export_runner = export_runner if export_runner is not None else export_mashup
        self._file_picker = file_picker
        self._async_export = bool(async_export)
        self._last_result: ExportResult | None = None
        self._export_handle: _ActiveBackgroundHandle | None = None
        self._active_event_loop: QtCore.QEventLoop | None = None
        self._closed = False
        self._alive_flag: list[bool] = [True]
        self.destroyed.connect(lambda _obj=None, flag=self._alive_flag: flag.__setitem__(0, False))
        self._syncing = False
        self._fallback_stem = _slugify_export_stem(manifest.title)

        base_dir = default_output_dir if default_output_dir is not None else Path.cwd()
        default_path = base_dir / f"{self._fallback_stem}.wav"

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 8, 14, 8)
        root.setSpacing(5)

        # -- 0. Modern Dialog Header Banner (pinned at top) --
        hdr_banner = QtWidgets.QFrame(self)
        hdr_banner.setObjectName("DialogHeaderBanner")
        hb_lay = QtWidgets.QHBoxLayout(hdr_banner)
        hb_lay.setContentsMargins(12, 6, 12, 6)
        hb_lay.setSpacing(10)

        icon_lbl = QtWidgets.QLabel(hdr_banner)
        icon_lbl.setPixmap(_make_studio_icon("export", color="#38BDF8", size=22).pixmap(22, 22))
        hb_lay.addWidget(icon_lbl)

        hb_text = QtWidgets.QVBoxLayout()
        hb_text.setSpacing(2)
        hb_title = QtWidgets.QLabel("Export & Loudness Mastering", hdr_banner)
        hb_title.setObjectName("DialogHeaderTitle")
        hb_sub = QtWidgets.QLabel(
            f"{manifest.title}  ·  {manifest.sample_rate_hz:,} Hz  ·  "
            "Two-Pass ITU-R BS.1770-4 & DJ Stems",
            hdr_banner,
        )
        hb_sub.setObjectName("MutedLabel")
        hb_text.addWidget(hb_title)
        hb_text.addWidget(hb_sub)
        hb_lay.addLayout(hb_text, stretch=1)

        tb_pill = QtWidgets.QLabel("TRACK B", hdr_banner)
        tb_pill.setObjectName("TrackBPill")
        hb_lay.addWidget(tb_pill)
        root.addWidget(hdr_banner)

        # Frameless vertical scroll container for the 4 configuration cards so the dialog
        # fits comfortably within 720p and 1024x640 viewports without clipping.
        body_scroll = QtWidgets.QScrollArea(self)
        body_scroll.setObjectName("DialogBodyScroll")
        body_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        body_scroll.setWidgetResizable(True)
        body_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body_scroll.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        body_container = QtWidgets.QWidget(body_scroll)
        cards_lay = QtWidgets.QVBoxLayout(body_container)
        cards_lay.setContentsMargins(0, 0, 2, 0)
        cards_lay.setSpacing(5)

        # -- 1. Output & Format Card --
        fmt_card = QtWidgets.QFrame(body_container)
        fmt_card.setObjectName("SectionCard")
        fmt_lay = QtWidgets.QGridLayout(fmt_card)
        fmt_lay.setContentsMargins(12, 5, 12, 5)
        fmt_lay.setHorizontalSpacing(10)
        fmt_lay.setVerticalSpacing(4)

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
        self._format_combo = StudioComboBox(fmt_card)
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

        self._stem_codec_label = QtWidgets.QLabel("Stem Codec:", fmt_card)
        fmt_lay.addWidget(self._stem_codec_label, 3, 0)
        self._stem_codec_combo = StudioComboBox(fmt_card)
        self._stem_codec_combo.addItem("ALAC (Lossless)", StemMuxCodec.ALAC)
        self._stem_codec_combo.addItem("AAC (Lossy)", StemMuxCodec.AAC)
        fmt_lay.addWidget(self._stem_codec_combo, 3, 1)

        self._aac_bitrate_label = QtWidgets.QLabel("AAC Bitrate:", fmt_card)
        fmt_lay.addWidget(self._aac_bitrate_label, 3, 2)
        self._aac_bitrate_spin = QtWidgets.QSpinBox(fmt_card)
        self._aac_bitrate_spin.setRange(96, 512)
        self._aac_bitrate_spin.setSingleStep(32)
        self._aac_bitrate_spin.setValue(256)
        self._aac_bitrate_spin.setSuffix(" kbps")
        fmt_lay.addWidget(self._aac_bitrate_spin, 3, 3)

        self._id3_version_label = QtWidgets.QLabel("ID3 Tag Version:", fmt_card)
        fmt_lay.addWidget(self._id3_version_label, 4, 0)
        self._id3_version_combo = StudioComboBox(fmt_card)
        self._id3_version_combo.addItem("ID3v2.3 (Legacy Pioneer CDJ / UTF-16)", Id3Version.ID3V2_3)
        self._id3_version_combo.addItem("ID3v2.4 (Modern UTF-8)", Id3Version.ID3V2_4)
        fmt_lay.addWidget(self._id3_version_combo, 4, 1)

        fmt_lay.addWidget(QtWidgets.QLabel("Key Notation:", fmt_card), 4, 2)
        self._key_notation_combo = StudioComboBox(fmt_card)
        self._key_notation_combo.addItem("Camelot", KeyTagNotation.CAMELOT)
        self._key_notation_combo.addItem("Standard", KeyTagNotation.STANDARD)
        self._key_notation_combo.addItem("Open Key", KeyTagNotation.OPEN_KEY)
        fmt_lay.addWidget(self._key_notation_combo, 4, 3)

        self._stem_advisory_label = QtWidgets.QLabel(
            "Advisory: Project contains unseparated FULL_MIX / INSTRUMENTAL clip(s). "
            "In .stem containers those clips route to the Melody/Other stem track; run "
            "Tools \u2192 Separate Stems... first for independent Drums/Bass/Melody/Vocals.",
            fmt_card,
        )
        self._stem_advisory_label.setWordWrap(True)
        self._stem_advisory_label.setStyleSheet("color: #FBBF24; font-size: 11px;")
        self._stem_advisory_label.setVisible(False)
        fmt_lay.addWidget(self._stem_advisory_label, 5, 0, 1, 4)

        fmt_lay.setColumnStretch(1, 2)
        fmt_lay.setColumnStretch(3, 1)
        cards_lay.addWidget(fmt_card)

        # -- 2. Track Metadata Card --
        meta_card = QtWidgets.QFrame(body_container)
        meta_card.setObjectName("SectionCard")
        meta_lay = QtWidgets.QGridLayout(meta_card)
        meta_lay.setContentsMargins(12, 5, 12, 5)
        meta_lay.setHorizontalSpacing(10)
        meta_lay.setVerticalSpacing(4)

        meta_title = QtWidgets.QLabel("TRACK METADATA & HARMONIC TAGS", meta_card)
        meta_title.setObjectName("SectionTitle")
        meta_lay.addWidget(meta_title, 0, 0, 1, 4)

        meta_lay.addWidget(QtWidgets.QLabel("Title:", meta_card), 1, 0)
        self._title_edit = QtWidgets.QLineEdit(manifest.title, meta_card)
        meta_lay.addWidget(self._title_edit, 1, 1, 1, 3)

        meta_lay.addWidget(QtWidgets.QLabel("Artist:", meta_card), 2, 0)
        self._artist_edit = QtWidgets.QLineEdit("", meta_card)
        self._artist_edit.setPlaceholderText("e.g. DJ Name / Artist")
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
        self._key_readout_label.setObjectName("ExportKeyPill")
        meta_lay.addWidget(self._key_readout_label, 3, 3)

        meta_lay.addWidget(QtWidgets.QLabel("Comment:", meta_card), 4, 0)
        self._comment_edit = QtWidgets.QLineEdit("", meta_card)
        self._comment_edit.setPlaceholderText("Optional club notes or phrase cues summary")
        meta_lay.addWidget(self._comment_edit, 4, 1, 1, 3)
        meta_lay.setColumnStretch(1, 1)
        meta_lay.setColumnStretch(3, 1)
        cards_lay.addWidget(meta_card)

        # -- 3. ITU-R BS.1770-4 Loudness Mastering Card --
        master_card = QtWidgets.QFrame(body_container)
        master_card.setObjectName("SectionCard")
        master_lay = QtWidgets.QGridLayout(master_card)
        master_lay.setContentsMargins(12, 5, 12, 5)
        master_lay.setHorizontalSpacing(10)
        master_lay.setVerticalSpacing(4)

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
        preset_row = QtWidgets.QHBoxLayout()
        preset_row.setSpacing(5)
        self._mastering_preset_combo = StudioComboBox(master_card)
        self._mastering_preset_combo.addItem(
            "Streaming -14 LUFS", MasteringPreset.STREAMING_14_LUFS
        )
        self._mastering_preset_combo.addItem("Club DJ -11 LUFS", MasteringPreset.CLUB_DJ_11_LUFS)
        self._mastering_preset_combo.addItem("Loud Club -9 LUFS", MasteringPreset.LOUD_CLUB_9_LUFS)
        self._mastering_preset_combo.addItem("Custom", MasteringPreset.CUSTOM)
        preset_row.addWidget(self._mastering_preset_combo, stretch=1)

        self._preset_chips: list[tuple[QtWidgets.QPushButton, MasteringPreset]] = []
        for chip_lbl, preset_val in (
            ("-14 Stream", MasteringPreset.STREAMING_14_LUFS),
            ("-11 DJ", MasteringPreset.CLUB_DJ_11_LUFS),
            ("-9 Club", MasteringPreset.LOUD_CLUB_9_LUFS),
        ):
            chip = QtWidgets.QPushButton(chip_lbl, master_card)
            chip.setObjectName("PresetChip")
            chip.setCheckable(True)
            _no_focus(chip)
            chip.clicked.connect(
                lambda _checked=False, pv=preset_val: self.set_selected_mastering_preset(pv)
            )
            preset_row.addWidget(chip)
            self._preset_chips.append((chip, preset_val))
        master_lay.addLayout(preset_row, 2, 1, 1, 3)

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
        cards_lay.addWidget(master_card)

        # -- 4. DJ Ecosystem Sidecar Card --
        dj_card = QtWidgets.QFrame(body_container)
        dj_card.setObjectName("SectionCard")
        dj_lay = QtWidgets.QVBoxLayout(dj_card)
        dj_lay.setContentsMargins(12, 6, 12, 6)
        dj_lay.setSpacing(3)

        dj_title = QtWidgets.QLabel("DJ ECOSYSTEM SIDECAR", dj_card)
        dj_title.setObjectName("SectionTitle")
        dj_lay.addWidget(dj_title)

        self._rekordbox_xml_check = QtWidgets.QCheckBox(
            "Export Rekordbox XML Sidecar (TEMPO beatgrid && phrase hot-cues via pyrekordbox)",
            dj_card,
        )
        self._rekordbox_xml_check.setChecked(False)
        dj_lay.addWidget(self._rekordbox_xml_check)
        cards_lay.addWidget(dj_card)

        body_scroll.setWidget(body_container)
        root.addWidget(body_scroll, stretch=1)

        # -- 4b. Live Export Telemetry Summary Bar --
        self._export_summary_label = QtWidgets.QLabel("", self)
        self._export_summary_label.setObjectName("ExportSummaryBar")
        self._export_summary_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self._export_summary_label)

        # -- 5. Status & Telemetry Banner --
        self._status_banner = QtWidgets.QFrame(self)
        self._status_banner.setObjectName("ExportStatusBanner")
        self._status_banner.setProperty("severity", "info")
        sb_lay = QtWidgets.QHBoxLayout(self._status_banner)
        sb_lay.setContentsMargins(10, 7, 10, 7)
        self._status_label = QtWidgets.QLabel(
            f"Ready to export mastered audio at {manifest.sample_rate_hz:,} Hz "
            "(Licensing Track B).",
            self._status_banner,
        )
        self._status_label.setWordWrap(True)
        sb_lay.addWidget(self._status_label)
        root.addWidget(self._status_banner)

        self._progress_bar = QtWidgets.QProgressBar(self)
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setVisible(False)
        root.addWidget(self._progress_bar)

        # -- 6. Footer Buttons --
        footer = QtWidgets.QHBoxLayout()
        footer.addStretch(1)
        self._close_btn = QtWidgets.QPushButton("Close", self)
        _no_focus(self._close_btn)
        footer.addWidget(self._close_btn)

        self._export_btn = QtWidgets.QPushButton("Export Mashup", self)
        self._export_btn.setObjectName("PrimaryButton")
        self._export_btn.setIcon(_make_studio_icon("export", color="#FFFFFF"))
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
        self._true_peak_spin.valueChanged.connect(lambda _v: self._refresh_export_summary())
        self._rekordbox_xml_check.toggled.connect(lambda _c: self._refresh_export_summary())
        self._export_btn.clicked.connect(self._on_export_button_clicked)
        self._close_btn.clicked.connect(self.reject)

        self._refresh_key_readout()
        self._update_format_dependent_controls()
        self._update_mastering_controls()
        self._refresh_export_summary()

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
    def stem_advisory_label(self) -> QtWidgets.QLabel:
        return self._stem_advisory_label

    @property
    def last_result(self) -> ExportResult | None:
        return self._last_result

    @property
    def progress_bar(self) -> QtWidgets.QProgressBar:
        return self._progress_bar

    @property
    def is_exporting(self) -> bool:
        return self._export_handle is not None and self._export_handle.is_running

    def _set_export_busy(self, busy: bool) -> None:
        self._export_btn.setEnabled(not busy)
        self._browse_btn.setEnabled(not busy)
        self._format_combo.setEnabled(not busy)
        self._output_path_edit.setEnabled(not busy)
        self._progress_bar.setVisible(busy)
        if not busy:
            self._update_format_dependent_controls()
            self._update_mastering_controls()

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
        self._key_readout_label.setText(f"{primary} \u00b7 {ckey.canonical_name} / {ckey.open_key}")

    def _has_unseparated_audible_clips(self) -> bool:
        any_solo = any(c.solo for c in self._manifest.clips)
        for clip in self._manifest.clips:
            if clip.muted or (any_solo and not clip.solo):
                continue
            if clip.stem_kind in (StemKind.FULL_MIX, StemKind.INSTRUMENTAL):
                return True
        return False

    def _update_format_dependent_controls(self) -> None:
        fmt = self.selected_format()
        is_stem = fmt in (ExportAudioFormat.STEM_MP4, ExportAudioFormat.STEM_M4A)
        uses_id3 = fmt in (ExportAudioFormat.MP3_320_CBR, ExportAudioFormat.WAV_24)
        aac_active = is_stem and self.selected_stem_codec() is StemMuxCodec.AAC
        self._stem_codec_combo.setEnabled(is_stem)
        self._stem_codec_label.setEnabled(is_stem)
        self._aac_bitrate_spin.setEnabled(aac_active)
        self._aac_bitrate_label.setEnabled(aac_active)
        self._id3_version_combo.setEnabled(uses_id3)
        self._id3_version_label.setEnabled(uses_id3)
        self._stem_advisory_label.setVisible(is_stem and self._has_unseparated_audible_clips())
        self._refresh_export_summary()

    def _refresh_export_summary(self) -> None:
        if not hasattr(self, "_export_summary_label"):
            return
        any_solo = any(c.solo for c in self._manifest.clips)
        audible = [c for c in self._manifest.clips if not c.muted and (not any_solo or c.solo)]
        end_frame = max(
            (ClipTimeMap.from_clip(c).active_timeline_end_frame for c in audible),
            default=0,
        )
        dur_s = round(end_frame / max(1, self._manifest.sample_rate_hz))
        mins, secs = divmod(dur_s, 60)
        fmt_short = {
            ExportAudioFormat.WAV_24: "WAV 24-bit",
            ExportAudioFormat.FLAC_24: "FLAC 24-bit",
            ExportAudioFormat.MP3_320_CBR: "MP3 320k",
            ExportAudioFormat.STEM_MP4: f"5-Stem MP4 ({self.selected_stem_codec().value.upper()})",
            ExportAudioFormat.STEM_M4A: f"5-Stem M4A ({self.selected_stem_codec().value.upper()})",
        }.get(self.selected_format(), self.selected_format().value)
        loud_str = (
            f"{self._target_lufs_spin.value():.1f} LUFS / {self._true_peak_spin.value():.1f} dBTP"
            if self._mastering_enabled_check.isChecked()
            else "Mastering Bypassed"
        )
        rb_str = " · +Rekordbox XML" if self._rekordbox_xml_check.isChecked() else ""
        self._export_summary_label.setText(
            f"{mins:02d}:{secs:02d}  ·  {len(audible)} audible clip(s)  ·  "
            f"{fmt_short} ({self._manifest.sample_rate_hz / 1000.0:.1f} kHz)  ·  "
            f"{loud_str}{rb_str}"
        )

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
        cur_preset = self.selected_mastering_preset()
        for chip, preset_val in self._preset_chips:
            chip.setEnabled(enabled)
            with QtCore.QSignalBlocker(chip):
                chip.setChecked(enabled and cur_preset is preset_val)
        self._refresh_export_summary()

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
        self._update_mastering_controls()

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
            self._update_mastering_controls()
        self._refresh_export_summary()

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

        effective_manifest = (
            replace(self._manifest, master_bpm=float(request.metadata.bpm))
            if request.metadata.bpm is not None
            else self._manifest
        )

        try:
            provided = self._audio_provider(effective_manifest)
            if isinstance(provided, tuple) and len(provided) == 2:
                master_audio, stems = provided
            else:
                master_audio = provided
                stems = None

            result = self._export_runner(
                master_audio,
                request,
                manifest=effective_manifest,
                stems=stems,
                masterer=self._masterer,
                stem_muxer=self._stem_muxer,
            )
        except (MashupStudioError, OSError, ValueError) as err:
            self._set_status(f"Export failed: {err}", severity="error")
            return None

        self._apply_export_success(result)
        return result

    def _apply_export_success(self, result: ExportResult) -> None:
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

    def start_export_async(self) -> bool:
        """Run rendering, loudness mastering, and audio encoding on a background QThread."""
        if self.is_exporting:
            return False
        try:
            request = self.build_export_request()
        except MashupStudioError as err:
            self._set_status(f"Invalid export settings: {err}", severity="error")
            return False

        if self._audio_provider is None and self._snapshot_provider is None:
            self._set_status(
                "No rendered mashup audio buffer attached; supply an audio_provider to export.",
                severity="error",
            )
            return False

        effective_manifest = (
            replace(self._manifest, master_bpm=float(request.metadata.bpm))
            if request.metadata.bpm is not None
            else self._manifest
        )
        export_runner = self._export_runner
        masterer = self._masterer
        stem_muxer = self._stem_muxer

        # Snapshot immutable audio inputs synchronously on the GUI thread when supported so
        # concurrent New/Open/Close cannot mutate buffers or close MashupMixer mid-export.
        snapshot_render_fn: (
            Callable[
                [],
                NDArray[np.float32]
                | tuple[NDArray[np.float32], Mapping[StemKind, NDArray[np.float32]] | None],
            ]
            | None
        ) = None
        if self._snapshot_provider is not None:
            try:
                snapshot_render_fn = self._snapshot_provider(effective_manifest)
            except (MashupStudioError, OSError, ValueError) as err:
                self._set_status(f"Export failed: {err}", severity="error")
                return False

        audio_provider = self._audio_provider

        def _work() -> ExportResult:
            if snapshot_render_fn is not None:
                provided = snapshot_render_fn()
            else:
                assert audio_provider is not None
                provided = audio_provider(effective_manifest)
            if isinstance(provided, tuple) and len(provided) == 2:
                master_audio, stems = provided
            else:
                master_audio = provided
                stems = None
            return export_runner(
                master_audio,
                request,
                manifest=effective_manifest,
                stems=stems,
                masterer=masterer,
                stem_muxer=stem_muxer,
            )

        self._set_export_busy(True)
        self._set_status(
            f"Rendering & mastering {request.output_path.name} in background...",
            severity="info",
        )

        handle_box: list[_ActiveBackgroundHandle] = []

        def _on_ok(res_obj: object) -> None:
            if self._closed or not self._alive_flag[0] or not _qobject_alive(self):
                return
            self._set_export_busy(False)
            if isinstance(res_obj, ExportResult):
                self._apply_export_success(res_obj)

        def _on_err(err_obj: object) -> None:
            if self._closed or not self._alive_flag[0] or not _qobject_alive(self):
                return
            self._set_export_busy(False)
            self._set_status(f"Export failed: {err_obj}", severity="error")

        def _on_thread_done() -> None:
            if not self._alive_flag[0]:
                return
            if handle_box and self._export_handle is handle_box[0]:
                self._export_handle = None

        handle = _launch_background_task(
            _work,
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_thread_done,
            name="mashup-export-worker",
        )
        handle_box.append(handle)
        self._export_handle = handle
        return True

    def _on_export_button_clicked(self) -> None:
        if self._async_export:
            self.start_export_async()
            return
        # Backwards-compatible click path for headless tests: still executes off the GUI thread
        # while driving a local event loop until main-thread completion signals have fired.
        if not self.start_export_async():
            return
        handle = self._export_handle
        if handle is not None:
            loop = QtCore.QEventLoop(self)
            self._active_event_loop = loop
            handle.relay.completed.connect(loop.quit)
            try:
                if (
                    self._export_handle is handle
                    and not handle.finished_on_gui
                    and not self._closed
                ):
                    loop.exec()
            finally:
                if self._active_event_loop is loop:
                    self._active_event_loop = None

    def _finish_closing(self) -> None:
        self._closed = True
        if self._active_event_loop is not None and self._active_event_loop.isRunning():
            self._active_event_loop.quit()
        if self._export_handle is not None:
            self._export_handle.join_briefly(0.15)

    def accept(self) -> None:
        self._finish_closing()
        super().accept()

    def reject(self) -> None:
        self._finish_closing()
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._finish_closing()
        super().closeEvent(event)


class StudioShortcutsDialog(QtWidgets.QDialog):
    """Categorized dark-studio reference dialog for timeline gestures, shortcuts, & Track B."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Mashup Studio — Keyboard Shortcuts & Controls")
        self.resize(880, 616)
        self.setMinimumSize(820, 576)
        self.setStyleSheet(STUDIO_DARK_QSS)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QtWidgets.QFrame(self)
        hdr.setObjectName("DialogHeaderBanner")
        hl = QtWidgets.QHBoxLayout(hdr)
        hl.setContentsMargins(12, 10, 12, 10)
        hl.setSpacing(10)
        ic = QtWidgets.QLabel(hdr)
        ic.setPixmap(_make_studio_icon("brand", size=22).pixmap(22, 22))
        hl.addWidget(ic)
        title_box = QtWidgets.QVBoxLayout()
        title_box.setSpacing(2)
        t_lbl = QtWidgets.QLabel("Keyboard Shortcuts & Timeline Gestures", hdr)
        t_lbl.setObjectName("DialogHeaderTitle")
        s_lbl = QtWidgets.QLabel(
            "Non-destructive phrase-aligned DJ mashup workflow (Licensing Track B)", hdr
        )
        s_lbl.setObjectName("MutedLabel")
        title_box.addWidget(t_lbl)
        title_box.addWidget(s_lbl)
        hl.addLayout(title_box, stretch=1)
        root.addWidget(hdr)

        # Live instant search filter for keyboard shortcuts & gestures
        self._search_edit = QtWidgets.QLineEdit(self)
        self._search_edit.setPlaceholderText(
            "Filter shortcuts or gestures (e.g. 'warp', 'loop', 'camelot', 'stem', 'eq')..."
        )
        self._search_edit.setClearButtonEnabled(True)
        root.addWidget(self._search_edit)

        sections: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
            (
                "TRANSPORT & NAVIGATION",
                (
                    ("Space", "Play / Pause master transport"),
                    ("L", "Toggle playback loop brace"),
                    ("Dbl-Click Phrase", "Jump & loop phrase block"),
                    ("C", "Drop hot cue at playhead"),
                    ("F", "Zoom timeline to fit project"),
                    ("Tab", "Toggle Timeline Focus mode"),
                ),
            ),
            (
                "TIMELINE & WARPING",
                (
                    ("Space + Drag", "Pan waveform horizontally"),
                    ("Wheel / + / -", "Cursor-anchored timeline zoom"),
                    ("Drag Clip", "Magnetic phrase snap (4/8/16B)"),
                    ("Alt + Drag", "Bypass snap for fine nudge"),
                    ("Drag Clip Edge", "Non-destructive In / Out trim"),
                    ("Shift + Drag Lane", "Slip track beatgrid offset"),
                    ("Ctrl+Click / Dbl", "Pin elastic WarpAnchor"),
                    ("Right-Click Pin", "Remove WarpAnchor"),
                ),
            ),
            (
                "ISOLATOR & MIXING",
                (
                    ("M / S", "Mute / Solo selected clip"),
                    ("Dbl-Click Fader", "Reset EQ / gain to 0.0 dB"),
                    ("Shift + Fader", "Fine 0.1 dB precision drag"),
                    ("Click Wheel", "Transpose clip on Camelot wheel"),
                    ("Shift + Wheel", "Set project Master Key"),
                    ("Ctrl+D / Del", "Duplicate / Remove selected clip"),
                ),
            ),
            (
                "WORKFLOW & STUDIO",
                (
                    ("Ctrl + K", "Open Studio Command Palette"),
                    ("Ctrl + I", "Import audio file(s)"),
                    ("Ctrl + E", "Export mastered mashup & stems"),
                    ("Ctrl + Shift + T", "Separate track into ONNX stems"),
                    ("Ctrl + Z / Y", "Undo / Redo (drag-coalesced)"),
                    ("Escape", "Cancel active drag or edit"),
                ),
            ),
        )

        grid = QtWidgets.QGridLayout()
        grid.setSpacing(10)
        self._shortcut_cards: list[
            tuple[QtWidgets.QFrame, list[tuple[str, QtWidgets.QLabel, QtWidgets.QLabel]]]
        ] = []
        for s_idx, (sec_title, rows) in enumerate(sections):
            card = QtWidgets.QFrame(self)
            card.setObjectName("SectionCard")
            c_lay = QtWidgets.QVBoxLayout(card)
            c_lay.setContentsMargins(12, 10, 12, 10)
            c_lay.setSpacing(7)

            st_lbl = QtWidgets.QLabel(sec_title, card)
            st_lbl.setObjectName("SectionTitle")
            c_lay.addWidget(st_lbl)

            r_grid = QtWidgets.QGridLayout()
            r_grid.setHorizontalSpacing(10)
            r_grid.setVerticalSpacing(6)
            row_widgets: list[tuple[str, QtWidgets.QLabel, QtWidgets.QLabel]] = []
            for r_idx, (keycap, desc) in enumerate(rows):
                k_lbl = QtWidgets.QLabel(keycap, card)
                k_lbl.setObjectName("KeycapPill")
                k_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                k_lbl.setMinimumWidth(124)
                d_lbl = QtWidgets.QLabel(desc, card)
                r_grid.addWidget(k_lbl, r_idx, 0)
                r_grid.addWidget(d_lbl, r_idx, 1)
                row_widgets.append((f"{sec_title} {keycap} {desc}".lower(), k_lbl, d_lbl))
            r_grid.setColumnStretch(1, 1)
            c_lay.addLayout(r_grid)
            c_lay.addStretch(1)
            grid.addWidget(card, s_idx // 2, s_idx % 2)
            self._shortcut_cards.append((card, row_widgets))
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        root.addLayout(grid, stretch=1)

        footer = QtWidgets.QHBoxLayout()
        self._match_lbl = QtWidgets.QLabel("26 shortcuts & studio gestures", self)
        self._match_lbl.setObjectName("MutedLabel")
        footer.addWidget(self._match_lbl)
        footer.addStretch(1)
        close_btn = QtWidgets.QPushButton("Close", self)
        close_btn.setObjectName("PrimaryButton")
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

        self._search_edit.textChanged.connect(self._filter_shortcuts)

    @property
    def search_edit(self) -> QtWidgets.QLineEdit:
        return self._search_edit

    def _filter_shortcuts(self, query: str) -> None:
        q = query.strip().lower()
        visible_rows = 0
        for card, rows in self._shortcut_cards:
            card_hits = 0
            for haystack, k_lbl, d_lbl in rows:
                matched = (not q) or (q in haystack)
                k_lbl.setVisible(matched)
                d_lbl.setVisible(matched)
                if matched:
                    card_hits += 1
            visible_rows += card_hits
            card.setVisible(card_hits > 0 or not q)
        self._match_lbl.setText(
            f"{visible_rows} matching shortcut(s)" if q else "26 shortcuts & studio gestures"
        )


# ---------------------------------------------------------------------------
# 4c. Interactive Track-B ONNX Stem Separation Dialog (`StemSeparationDialog`)
# ---------------------------------------------------------------------------

_SEPARATION_MODEL_TASKS: Final[frozenset[ModelTask]] = frozenset(
    {
        ModelTask.MULTI_STEM_4,
        ModelTask.MULTI_STEM_6,
        ModelTask.VOCAL_SEPARATION,
        ModelTask.INSTRUMENTAL_SEPARATION,
        ModelTask.KARAOKE_LEAD_BACKING,
        ModelTask.DEREVERB,
    }
)


def _post_process_separated_stems(
    source_mix: NDArray[np.float32],
    raw_stems: Mapping[StemKind, NDArray[np.float32]],
    sample_rate_hz: int,
    *,
    phase_exact_subtraction: bool,
    apply_bleed_gate: bool,
) -> dict[StemKind, NDArray[np.float32]]:
    """Apply optional Track-B phase-exact subtraction and Wiener bleed gating to stems."""
    src = _to_stereo_export_f32(source_mix, label="separation_source_mix")
    target_frames = int(src.shape[0])

    def _fit_frames(arr: NDArray[np.float32], label: str) -> NDArray[np.float32]:
        stereo = _to_stereo_export_f32(arr, label=label)
        if int(stereo.shape[0]) == target_frames:
            return stereo
        out = np.zeros((target_frames, 2), dtype=np.float32)
        copy_n = min(target_frames, int(stereo.shape[0]))
        if copy_n > 0:
            out[:copy_n] = stereo[:copy_n]
        return out

    stems: dict[StemKind, NDArray[np.float32]] = {
        kind: _fit_frames(arr, kind.value) for kind, arr in raw_stems.items()
    }

    vocal_kind: StemKind | None = None
    if StemKind.VOCALS in stems:
        vocal_kind = StemKind.VOCALS
    elif StemKind.LEAD_VOCALS in stems:
        vocal_kind = StemKind.LEAD_VOCALS
    elif StemKind.INSTRUMENTAL in stems and (phase_exact_subtraction or apply_bleed_gate):
        # Instrumental-only checkpoint (e.g. UVR MDX Inst_HQ): derive vocal by phase subtraction
        stems[StemKind.VOCALS] = subtract_vocal_phase_exact(src, stems[StemKind.INSTRUMENTAL])
        vocal_kind = StemKind.VOCALS

    # Apply Wiener bleed gate BEFORE phase-exact subtraction so final stems satisfy BOTH
    # vocal bleed attenuation and exact null-sum conservation (sum(stems) == source_mix).
    if apply_bleed_gate and vocal_kind is not None:
        interference: NDArray[np.float32] | None = stems.get(StemKind.INSTRUMENTAL)
        if interference is None:
            interference = subtract_vocal_phase_exact(src, stems[vocal_kind])
        stems[vocal_kind] = apply_wiener_bleed_gate(
            stems[vocal_kind],
            sample_rate_hz=sample_rate_hz,
            interference_audio=interference,
        )

    if phase_exact_subtraction and vocal_kind is not None:
        exact_inst = subtract_vocal_phase_exact(src, stems[vocal_kind])
        if StemKind.OTHER in stems:
            # Multi-stem (4-stem, 6-stem, etc.): absorb residual into OTHER so ALL stems sum to src
            residual_other = exact_inst.astype(np.float64)
            for kind, arr in stems.items():
                if kind not in (vocal_kind, StemKind.OTHER):
                    residual_other -= arr.astype(np.float64)
            stems[StemKind.OTHER] = np.ascontiguousarray(residual_other, dtype=np.float32)
        elif (
            vocal_kind is StemKind.LEAD_VOCALS
            and StemKind.BACKING_VOCALS in stems
            and StemKind.INSTRUMENTAL not in stems
            and not any(
                k in stems for k in (StemKind.DRUMS, StemKind.BASS, StemKind.GUITAR, StemKind.KEYS)
            )
        ):
            # 2-stem karaoke split (LEAD_VOCALS + BACKING_VOCALS): preserve 2-stem null sum
            stems[StemKind.BACKING_VOCALS] = exact_inst
        else:
            # 2-stem (VOCALS+INST), 3-stem (LEAD+BACKING+INST), or partial multi-stem without OTHER
            residual_inst = exact_inst.astype(np.float64)
            for kind, arr in stems.items():
                if kind not in (vocal_kind, StemKind.INSTRUMENTAL):
                    residual_inst -= arr.astype(np.float64)
            stems[StemKind.INSTRUMENTAL] = np.ascontiguousarray(residual_inst, dtype=np.float32)

    return stems


class StemSeparationDialog(QtWidgets.QDialog):
    """Interactive Track-B ONNX stem separation dialog wired to ``SubprocessStemSeparator``."""

    separation_completed = QtCore.Signal(str, object, str)  # (track_id, stems_dict, model_id)

    def __init__(
        self,
        track: SourceTrackRef,
        source_audio: NDArray[np.float32],
        model_manager: ModelManager,
        *,
        source_file_path: Path | None = None,
        cache_dir: Path | None = None,
        mipmap_cache_dir: Path | None = None,
        separator: SubprocessStemSeparator | None = None,
        open_model_manager_callback: Callable[[], ModelManager | None] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Separate Stems — Track-B ONNX Isolation")
        self.setMinimumSize(690, 495)
        self.resize(700, 500)
        self.setStyleSheet(STUDIO_DARK_QSS)

        self._track = track
        self._source_audio = _to_stereo_export_f32(source_audio, label="track_source_audio")
        self._source_file_path = source_file_path
        self._model_manager = model_manager
        self._cache_dir = cache_dir
        self._mipmap_cache_dir = mipmap_cache_dir
        self._separator = separator
        self._owns_separator = False
        self._open_model_manager_cb = open_model_manager_callback

        self._active_job: SeparationJob | None = None
        self._cancel_requested = False
        self._closed = False
        self._alive_flag: list[bool] = [True]
        self.destroyed.connect(lambda _obj=None, flag=self._alive_flag: flag.__setitem__(0, False))
        self._resource_lock = threading.Lock()
        self._sep_handle: _ActiveBackgroundHandle | None = None
        self._pack_dl_handle: _ActiveBackgroundHandle | None = None
        self._pack_dl_lock = threading.Lock()
        self._pack_dl_pct: int = -1
        self._pack_dl_msg: str | None = None
        self._temp_dirs: list[tempfile.TemporaryDirectory[str]] = []
        self._last_stems: dict[StemKind, NDArray[np.float32]] | None = None
        self._last_stem_keys: dict[StemKind, StemCacheKey] = {}
        self._last_mipmap_paths: dict[StemKind, Path] = {}
        self._last_phrases: tuple[PhraseSegment, ...] | None = None

        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(50)
        self._poll_timer.timeout.connect(self._poll_job_progress)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # -- 0. Modern Dialog Header Banner --
        hdr = QtWidgets.QFrame(self)
        hdr.setObjectName("DialogHeaderBanner")
        hl = QtWidgets.QHBoxLayout(hdr)
        hl.setContentsMargins(12, 10, 12, 10)
        hl.setSpacing(10)

        icon_lbl = QtWidgets.QLabel(hdr)
        icon_lbl.setPixmap(_make_studio_icon("stems", size=22).pixmap(22, 22))
        hl.addWidget(icon_lbl)

        dur_s = track.duration_frames / max(1, track.sample_rate_hz)
        bpm_txt = f"{track.beat_grid.nominal_bpm:.1f} BPM" if track.beat_grid else "Unanalyzed BPM"
        key_txt = (
            _format_camelot_pill(track.key_analysis.camelot)
            if track.key_analysis is not None
            else "No Key"
        )
        hb_text = QtWidgets.QVBoxLayout()
        hb_text.setSpacing(2)
        hb_title = QtWidgets.QLabel("Separate Track Stems", hdr)
        hb_title.setObjectName("DialogHeaderTitle")
        hb_sub = QtWidgets.QLabel(
            f"{track.original_filename}  ·  {dur_s:.1f}s  ·  {bpm_txt}  ·  {key_txt}",
            hdr,
        )
        hb_sub.setObjectName("MutedLabel")
        hb_text.addWidget(hb_title)
        hb_text.addWidget(hb_sub)
        hl.addLayout(hb_text, stretch=1)

        tb_pill = QtWidgets.QLabel("TRACK B", hdr)
        tb_pill.setObjectName("TrackBPill")
        hl.addWidget(tb_pill)
        root.addWidget(hdr)

        # -- 1. Model Selection Card --
        model_card = QtWidgets.QFrame(self)
        model_card.setObjectName("SectionCard")
        mc_lay = QtWidgets.QVBoxLayout(model_card)
        mc_lay.setContentsMargins(12, 10, 12, 10)
        mc_lay.setSpacing(8)

        mc_title = QtWidgets.QLabel("INSTALLED TRACK-B SEPARATION MODEL", model_card)
        mc_title.setObjectName("SectionTitle")
        mc_lay.addWidget(mc_title)

        model_row = QtWidgets.QHBoxLayout()
        model_row.setSpacing(8)
        model_row.addWidget(QtWidgets.QLabel("Checkpoint:", model_card))
        self._model_combo = StudioComboBox(model_card)
        self._model_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._model_combo.setMinimumContentsLength(22)
        model_row.addWidget(self._model_combo, stretch=1)

        self._manage_models_btn = QtWidgets.QPushButton("Model Manager...", model_card)
        self._manage_models_btn.setIcon(_make_studio_icon("models", color="#CBD5E1"))
        _no_focus(self._manage_models_btn)
        model_row.addWidget(self._manage_models_btn)
        mc_lay.addLayout(model_row)

        # Live color-coded Output Stems Preview strip (collapses to 0px when 0 models installed)
        self._stem_preview_bar = QtWidgets.QWidget(model_card)
        self._stem_preview_row = QtWidgets.QHBoxLayout(self._stem_preview_bar)
        self._stem_preview_row.setContentsMargins(0, 2, 0, 0)
        self._stem_preview_row.setSpacing(6)
        self._stem_preview_caption = QtWidgets.QLabel("Output Stems:", self._stem_preview_bar)
        self._stem_preview_caption.setObjectName("MutedLabel")
        self._stem_preview_row.addWidget(self._stem_preview_caption)
        self._stem_preview_host = QtWidgets.QWidget(self._stem_preview_bar)
        self._stem_preview_pills_lay = QtWidgets.QHBoxLayout(self._stem_preview_host)
        self._stem_preview_pills_lay.setContentsMargins(0, 0, 0, 0)
        self._stem_preview_pills_lay.setSpacing(5)
        self._stem_preview_row.addWidget(self._stem_preview_host, stretch=1)
        self._model_meta_lbl = QtWidgets.QLabel("", self._stem_preview_bar)
        self._model_meta_lbl.setObjectName("MutedLabel")
        self._stem_preview_row.addWidget(self._model_meta_lbl)
        mc_lay.addWidget(self._stem_preview_bar)

        # Notice displayed when zero separation models are installed on disk
        self._no_models_card = QtWidgets.QFrame(model_card)
        self._no_models_card.setObjectName("WarnNoticeCard")
        self._no_models_card.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        nm_lay = QtWidgets.QVBoxLayout(self._no_models_card)
        nm_lay.setContentsMargins(12, 10, 12, 10)
        nm_lay.setSpacing(8)
        nm_lbl = QtWidgets.QLabel(
            "No Track-B separation checkpoint is currently installed. Click 'Download Best "
            "Models' for one-click setup (SCNet 4-Stem, Kim Vocal 2, Inst HQ 3, Karaoke 2, "
            "Beat This), or open Model Manager for individual checkpoints.",
            self._no_models_card,
        )
        nm_lbl.setWordWrap(True)
        nm_lbl.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        nm_lbl.setMinimumHeight(46)
        nm_lay.addWidget(nm_lbl)

        nm_btns = QtWidgets.QHBoxLayout()
        nm_btns.setSpacing(8)
        self._download_pack_cta_btn = QtWidgets.QPushButton(
            "Download Best Models (~250 MB)", self._no_models_card
        )
        self._download_pack_cta_btn.setObjectName("PrimaryButton")
        _no_focus(self._download_pack_cta_btn)
        nm_btns.addWidget(self._download_pack_cta_btn)

        self._open_models_cta_btn = QtWidgets.QPushButton(
            "Open Model Manager...", self._no_models_card
        )
        _no_focus(self._open_models_cta_btn)
        nm_btns.addWidget(self._open_models_cta_btn)
        nm_btns.addStretch(1)
        nm_lay.addLayout(nm_btns)
        mc_lay.addWidget(self._no_models_card)
        root.addWidget(model_card)

        # -- 2. Separation Quality & Post-Processing Card --
        opt_card = QtWidgets.QFrame(self)
        opt_card.setObjectName("SectionCard")
        opt_lay = QtWidgets.QGridLayout(opt_card)
        opt_lay.setContentsMargins(12, 10, 12, 10)
        opt_lay.setHorizontalSpacing(10)
        opt_lay.setVerticalSpacing(8)

        opt_title = QtWidgets.QLabel("QUALITY & PHASE-EXACT POST-PROCESSING", opt_card)
        opt_title.setObjectName("SectionTitle")
        opt_lay.addWidget(opt_title, 0, 0, 1, 2)

        opt_lay.addWidget(QtWidgets.QLabel("Overlap Quality:", opt_card), 1, 0)
        self._overlap_combo = StudioComboBox(opt_card)
        self._overlap_combo.addItem("Draft (Overlap 2 — Fastest)", OverlapMode.DRAFT)
        self._overlap_combo.addItem("Balanced (Overlap 4 — Recommended)", OverlapMode.BALANCED)
        self._overlap_combo.addItem("High (Overlap 6 — High Detail)", OverlapMode.HIGH)
        self._overlap_combo.addItem("Ultra (Overlap 8 — Smoothest Seams)", OverlapMode.ULTRA)
        self._overlap_combo.setCurrentIndex(1)
        opt_lay.addWidget(self._overlap_combo, 1, 1)

        self._phase_sub_check = QtWidgets.QCheckBox(
            "Phase-Exact Instrumental Subtraction (mix - vocal preserves kick/snare transients)",
            opt_card,
        )
        self._phase_sub_check.setChecked(True)
        opt_lay.addWidget(self._phase_sub_check, 2, 0, 1, 2)

        self._bleed_gate_check = QtWidgets.QCheckBox(
            "Apply Wiener Soft-Mask && RMS Vocal Bleed Gate (cleans residual accompaniment bleed)",
            opt_card,
        )
        self._bleed_gate_check.setChecked(False)
        opt_lay.addWidget(self._bleed_gate_check, 3, 0, 1, 2)

        self._dry_vocal_check = QtWidgets.QCheckBox(
            "Two-Stage Dry Lead Acapella (Karaoke Lead/Backing + Dereverb using installed models)",
            opt_card,
        )
        self._dry_vocal_check.setChecked(False)
        opt_lay.addWidget(self._dry_vocal_check, 4, 0, 1, 2)
        opt_lay.setColumnStretch(1, 1)
        root.addWidget(opt_card)

        # -- 3. Status Banner & Progress Bar --
        self._status_banner = QtWidgets.QFrame(self)
        self._status_banner.setObjectName("StemStatusBanner")
        self._status_banner.setProperty("severity", "info")
        sb_lay = QtWidgets.QHBoxLayout(self._status_banner)
        sb_lay.setContentsMargins(10, 7, 10, 7)
        self._status_label = QtWidgets.QLabel(
            "Ready to isolate stems in a process-isolated ONNX worker.",
            self._status_banner,
        )
        self._status_label.setWordWrap(True)
        sb_lay.addWidget(self._status_label)
        root.addWidget(self._status_banner)

        self._progress_bar = QtWidgets.QProgressBar(self)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        root.addWidget(self._progress_bar)

        root.addStretch(1)

        # -- 4. Footer Buttons --
        footer = QtWidgets.QHBoxLayout()
        footer.addStretch(1)
        self._cancel_btn = QtWidgets.QPushButton("Close", self)
        _no_focus(self._cancel_btn)
        footer.addWidget(self._cancel_btn)

        self._separate_btn = QtWidgets.QPushButton("Separate Stems", self)
        self._separate_btn.setObjectName("PrimaryButton")
        self._separate_btn.setIcon(_make_studio_icon("stems", size=15))
        _no_focus(self._separate_btn)
        footer.addWidget(self._separate_btn)
        root.addLayout(footer)

        # Wire controls
        self._model_combo.currentIndexChanged.connect(lambda _i: self._refresh_stem_preview())
        self._dry_vocal_check.toggled.connect(lambda _c: self._refresh_stem_preview())
        self._manage_models_btn.clicked.connect(self._on_open_model_manager)
        self._open_models_cta_btn.clicked.connect(self._on_open_model_manager)
        self._download_pack_cta_btn.clicked.connect(self.start_download_recommended_pack_async)
        self._separate_btn.clicked.connect(self.start_separation)
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)

        self.refresh_installed_models()

    # -- Properties --

    @property
    def model_combo(self) -> QtWidgets.QComboBox:
        return self._model_combo

    @property
    def overlap_combo(self) -> QtWidgets.QComboBox:
        return self._overlap_combo

    @property
    def phase_subtraction_checkbox(self) -> QtWidgets.QCheckBox:
        return self._phase_sub_check

    @property
    def bleed_gate_checkbox(self) -> QtWidgets.QCheckBox:
        return self._bleed_gate_check

    @property
    def dry_vocal_checkbox(self) -> QtWidgets.QCheckBox:
        return self._dry_vocal_check

    @property
    def open_model_manager_button(self) -> QtWidgets.QPushButton:
        return self._open_models_cta_btn

    @property
    def download_best_models_button(self) -> QtWidgets.QPushButton:
        return self._download_pack_cta_btn

    @property
    def separate_button(self) -> QtWidgets.QPushButton:
        return self._separate_btn

    @property
    def cancel_button(self) -> QtWidgets.QPushButton:
        return self._cancel_btn

    @property
    def progress_bar(self) -> QtWidgets.QProgressBar:
        return self._progress_bar

    @property
    def status_label(self) -> QtWidgets.QLabel:
        return self._status_label

    @property
    def is_running(self) -> bool:
        sep_busy = self._sep_handle is not None and self._sep_handle.is_running
        dl_busy = self._pack_dl_handle is not None and self._pack_dl_handle.is_running
        return sep_busy or dl_busy

    @property
    def last_stems(self) -> dict[StemKind, NDArray[np.float32]] | None:
        return self._last_stems

    def selected_entry(self) -> ModelCatalogEntry | None:
        data = self._model_combo.currentData()
        return data if isinstance(data, ModelCatalogEntry) else None

    def selected_overlap(self) -> OverlapMode:
        raw = self._overlap_combo.currentData()
        if isinstance(raw, OverlapMode):
            return raw
        if isinstance(raw, int):
            return OverlapMode(raw)
        return OverlapMode.BALANCED

    def _set_status(self, message: str, *, severity: str = "info") -> None:
        self._status_label.setText(message)
        self._status_banner.setProperty("severity", severity)
        style = self._status_banner.style()
        if style is not None:
            style.unpolish(self._status_banner)
            style.polish(self._status_banner)

    def refresh_installed_models(self, model_manager: ModelManager | None = None) -> int:
        """Scan ``ModelManager`` for installed Track-B separation checkpoints."""
        if model_manager is not None:
            self._model_manager = model_manager

        task_priority: dict[ModelTask, int] = {
            ModelTask.MULTI_STEM_4: 0,
            ModelTask.MULTI_STEM_6: 1,
            ModelTask.VOCAL_SEPARATION: 2,
            ModelTask.INSTRUMENTAL_SEPARATION: 3,
            ModelTask.KARAOKE_LEAD_BACKING: 4,
            ModelTask.DEREVERB: 5,
        }
        preferred_model_rank: dict[str, int] = {
            "scnet-4stem-onnx": 0,
            "kim-mel-band-roformer-vocals": 1,
            "kim-vocal-2-mdx": 2,
            "uvr-mdx-net-voc-ft": 3,
            "uvr-mdx-net-inst-hq-3": 4,
            "uvr-mdx-net-inst-hq-5": 5,
            "uvr-mdx-net-inst-hq-4": 6,
            "kuielab-mdx-net-vocals": 7,
        }
        installed_entries: list[ModelCatalogEntry] = [
            entry
            for entry in self._model_manager.list_models()
            if entry.task in _SEPARATION_MODEL_TASKS
            and self._model_manager.is_installed(entry.model_id)
        ]
        installed_entries.sort(
            key=lambda e: (
                0 if e.is_onnx_runtime_ready else 1,
                task_priority.get(e.task, 9),
                preferred_model_rank.get(e.model_id, 50),
                e.display_name.lower(),
            )
        )

        with QtCore.QSignalBlocker(self._model_combo):
            self._model_combo.clear()
            for entry in installed_entries:
                size_tag = f" · {entry.approx_size_mb:.0f} MB" if entry.approx_size_mb else ""
                compat_tag = "" if entry.is_onnx_runtime_ready else " [Convert to .onnx]"
                self._model_combo.addItem(f"{entry.display_name}{size_tag}{compat_tag}", entry)
            if not installed_entries:
                self._model_combo.addItem("No Track-B separation model installed", None)

        has_models = len(installed_entries) > 0
        self._model_combo.setEnabled(has_models and not self.is_running)
        self._no_models_card.setVisible(not has_models)
        self._separate_btn.setEnabled(has_models and not self.is_running)
        if not has_models:
            self._set_status(
                "Install a Track-B ONNX separation model in Model Manager to begin.",
                severity="info",
            )
        else:
            self._set_status(
                f"{len(installed_entries)} installed Track-B separation model(s) ready.",
                severity="info",
            )
        self._refresh_stem_preview()
        return len(installed_entries)

    def _refresh_stem_preview(self) -> None:
        while self._stem_preview_pills_lay.count():
            item = self._stem_preview_pills_lay.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        entry = self.selected_entry()
        if entry is None:
            self._stem_preview_bar.setVisible(False)
            self._model_meta_lbl.setText("")
            return
        self._stem_preview_bar.setVisible(True)
        stems = (
            list(entry.output_stems)
            if entry.output_stems
            else (
                list(FOUR_STEM_ORDER)
                if entry.task in (ModelTask.MULTI_STEM_4, ModelTask.MULTI_STEM_6)
                else [StemKind.VOCALS, StemKind.INSTRUMENTAL]
            )
        )
        if self._dry_vocal_check.isChecked():
            expanded: list[StemKind] = []
            for sk in stems:
                if sk is StemKind.VOCALS:
                    expanded.extend((StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS))
                else:
                    expanded.append(sk)
            if StemKind.LEAD_VOCALS not in expanded:
                expanded.extend((StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS))
            stems = list(dict.fromkeys(expanded))

        stem_styles: dict[StemKind, tuple[str, str, str]] = {
            StemKind.DRUMS: ("DRUMS", "#F87171", "#2B1418"),
            StemKind.BASS: ("BASS", "#FB923C", "#2C1A10"),
            StemKind.OTHER: ("MELODY", "#38BDF8", "#102436"),
            StemKind.VOCALS: ("VOCALS", "#C084FC", "#261638"),
            StemKind.LEAD_VOCALS: ("LEAD VOX", "#E879F9", "#2B1536"),
            StemKind.BACKING_VOCALS: ("BACK VOX", "#A78BFA", "#1F1836"),
            StemKind.INSTRUMENTAL: ("INSTRUMENTAL", "#34D399", "#0D2B21"),
            StemKind.GUITAR: ("GUITAR", "#FACC15", "#2B240E"),
            StemKind.KEYS: ("KEYS", "#60A5FA", "#132238"),
        }
        for sk in stems:
            lbl_txt, fg_hex, bg_hex = stem_styles.get(sk, (sk.value.upper(), "#CBD5E1", "#1B2232"))
            pill = QtWidgets.QLabel(lbl_txt, self._stem_preview_host)
            pill.setStyleSheet(
                f"background-color: {bg_hex}; color: {fg_hex}; "
                f"border: 1px solid {fg_hex}; border-radius: 5px; "
                "padding: 1px 7px; font-family: 'JetBrains Mono', monospace; "
                "font-size: 9px; font-weight: 800;"
            )
            self._stem_preview_pills_lay.addWidget(pill)
        self._stem_preview_pills_lay.addStretch(1)
        tier_short = entry.weights_tier.value.upper().replace("_", " ")
        self._model_meta_lbl.setText(f"{tier_short} · {entry.family.upper()}")

    def _on_open_model_manager(self) -> None:
        if self._open_model_manager_cb is not None:
            updated = self._open_model_manager_cb()
            self.refresh_installed_models(updated)
            return
        dlg = ModelManagerDialog(self._model_manager, parent=self)
        try:
            dlg.exec()
            self.refresh_installed_models(dlg.model_manager)
        finally:
            dlg.deleteLater()

    def _set_running_ui(self, running: bool) -> None:
        has_model = self.selected_entry() is not None
        self._separate_btn.setEnabled((not running) and has_model)
        self._model_combo.setEnabled((not running) and has_model)
        self._manage_models_btn.setEnabled(not running)
        self._overlap_combo.setEnabled(not running)
        self._phase_sub_check.setEnabled(not running)
        self._bleed_gate_check.setEnabled(not running)
        self._dry_vocal_check.setEnabled(not running)
        self._cancel_btn.setText("Cancel" if running else "Close")
        self._progress_bar.setVisible(running)

    def _is_ui_alive(self) -> bool:
        return (not self._closed) and self._alive_flag[0] and _qobject_alive(self)

    def _ensure_source_wav_path(self) -> Path:
        if self._source_file_path is not None and self._source_file_path.is_file():
            return self._source_file_path
        tmp = tempfile.TemporaryDirectory(prefix="mashup_sep_src_")
        with self._resource_lock:
            self._temp_dirs.append(tmp)
        wav_path = Path(tmp.name) / f"{self._track.track_id}_source.wav"
        soundfile.write(wav_path, self._source_audio, self._track.sample_rate_hz, subtype="FLOAT")
        return wav_path

    def _resolve_separator(self) -> SubprocessStemSeparator:
        if self._separator is not None:
            return self._separator
        cache_dir = self._cache_dir
        if cache_dir is None:
            tmp = tempfile.TemporaryDirectory(prefix="mashup_sep_cache_")
            with self._resource_lock:
                self._temp_dirs.append(tmp)
            cache_dir = Path(tmp.name)
        store = DiskStemCacheStore(cache_dir=cache_dir)
        self._separator = SubprocessStemSeparator(
            model_manager=self._model_manager,
            cache_store=store,
            max_workers=1,
        )
        self._owns_separator = True
        return self._separator

    def start_download_recommended_pack_async(
        self,
        *,
        downloader: ModelDownloader | None = None,
    ) -> bool:
        """One-click download & SHA-256 verification of the curated Track-B ONNX pack."""
        if self.is_running:
            return False
        manager = self._model_manager
        targets: list[ModelCatalogEntry] = []
        for mid in RECOMMENDED_PACK_MODEL_IDS:
            with contextlib.suppress(KeyError, LicenseComplianceError):
                ent = manager.get_entry(mid)
                if ent.has_download_url or downloader is not None:
                    targets.append(ent)
        if not targets:
            self.refresh_installed_models()
            return False

        self._cancel_requested = False
        with self._pack_dl_lock:
            self._pack_dl_pct = 0
            self._pack_dl_msg = (
                f"Downloading Track-B Pack (1/{len(targets)}): {targets[0].display_name}..."
            )
        self._set_running_ui(True)
        self._download_pack_cta_btn.setEnabled(False)
        self._open_models_cta_btn.setEnabled(False)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._set_status(self._pack_dl_msg or "", severity="info")

        handle_box: list[_ActiveBackgroundHandle] = []

        def _work_dl() -> tuple[int, list[tuple[str, str]]]:
            ok_count = 0
            failures: list[tuple[str, str]] = []
            total_count = len(targets)
            for idx, ent in enumerate(targets):
                if self._is_cancel_requested():
                    break
                base_pct = (100.0 * idx) / float(total_count)
                span_pct = 100.0 / float(total_count)

                def _cb(
                    downloaded: int,
                    total: int | None,
                    *,
                    _idx: int = idx,
                    _ent: ModelCatalogEntry = ent,
                    _base: float = base_pct,
                    _span: float = span_pct,
                ) -> None:
                    frac = (
                        min(1.0, float(downloaded) / float(total))
                        if (total is not None and total > 0)
                        else 0.0
                    )
                    pct = min(99, round(_base + (_span * frac)))
                    mb_done = downloaded / 1_048_576.0
                    size_note = (
                        f"{mb_done:.1f} / {total / 1_048_576.0:.1f} MB"
                        if (total is not None and total > 0)
                        else f"{mb_done:.1f} MB"
                    )
                    with self._pack_dl_lock:
                        self._pack_dl_pct = pct
                        self._pack_dl_msg = (
                            f"Downloading Pack ({_idx + 1}/{total_count}): "
                            f"{_ent.display_name} ({size_note})..."
                        )

                try:
                    if manager.is_installed(ent.model_id):
                        try:
                            manager.verify_installed(
                                ent.model_id,
                                remove_corrupted=False,
                                quarantine_corrupted=True,
                            )
                            ok_count += 1
                            continue
                        except CacheIntegrityError:
                            pass
                    manager.download_model(
                        ent.model_id,
                        downloader=downloader,
                        overwrite=False,
                        quarantine_corrupted=True,
                        progress_callback=_cb if downloader is None else None,
                        cancel_check=self._is_cancel_requested,
                    )
                    ok_count += 1
                except (MashupStudioError, KeyError, OSError) as err:
                    if self._is_cancel_requested():
                        break
                    failures.append((ent.display_name, str(err)))
            return (ok_count, failures)

        def _on_ok(res_obj: object) -> None:
            if handle_box and self._pack_dl_handle is handle_box[0]:
                self._pack_dl_handle = None
            if not self._is_ui_alive():
                return
            with contextlib.suppress(RuntimeError):
                self._poll_timer.stop()
            self._download_pack_cta_btn.setEnabled(True)
            self._open_models_cta_btn.setEnabled(True)
            self._set_running_ui(False)
            self.refresh_installed_models()
            ok_count = 0
            failures: list[tuple[str, str]] = []
            if isinstance(res_obj, tuple) and len(res_obj) == 2:
                ok_count, failures = res_obj
            if self._cancel_requested:
                self._set_status("Model pack download cancelled.", severity="info")
            elif not failures:
                self._set_status(
                    f"Installed and SHA-256 verified {ok_count} Track-B model(s). "
                    "Ready to separate!",
                    severity="ok",
                )
            else:
                first_name, first_err = failures[0]
                self._set_status(
                    f"Installed {ok_count} model(s); {len(failures)} failed "
                    f"({first_name}: {first_err}).",
                    severity="error",
                )

        def _on_err(err_obj: object) -> None:
            if handle_box and self._pack_dl_handle is handle_box[0]:
                self._pack_dl_handle = None
            if not self._is_ui_alive():
                return
            with contextlib.suppress(RuntimeError):
                self._poll_timer.stop()
            self._download_pack_cta_btn.setEnabled(True)
            self._open_models_cta_btn.setEnabled(True)
            self._set_running_ui(False)
            self.refresh_installed_models()
            self._set_status(f"Model pack download failed: {err_obj}", severity="error")

        def _on_done() -> None:
            if not self._alive_flag[0]:
                return
            if handle_box and self._pack_dl_handle is handle_box[0]:
                self._pack_dl_handle = None

        self._poll_timer.start()
        handle = _launch_background_task(
            _work_dl,
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_done,
            name="mashup-sep-dl-pack",
        )
        handle_box.append(handle)
        self._pack_dl_handle = handle
        return True

    def _poll_job_progress(self) -> None:
        if not self._is_ui_alive() or self._cancel_requested:
            return
        if self._pack_dl_handle is not None and self._pack_dl_handle.is_running:
            with self._pack_dl_lock:
                pct = self._pack_dl_pct
                msg = self._pack_dl_msg
            if pct >= 0:
                self._progress_bar.setRange(0, 100)
                self._progress_bar.setValue(min(100, pct))
            if msg:
                self._set_status(msg, severity="info")
            return
        job = self._active_job
        if job is None:
            return
        done, total = job.progress
        if total > 0:
            if done >= total and job.state is JobState.SUCCEEDED:
                self._progress_bar.setRange(0, 100)
                self._progress_bar.setValue(92)
                self._set_status("Post-processing separated stems...", severity="info")
                return
            pct = min(90, 10 + round(78.0 * float(done) / float(total)))
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(pct)
            self._set_status(
                f"Separating stems in isolated ONNX worker... ({done}/{total} chunks)",
                severity="info",
            )
        elif job.state is JobState.RUNNING:
            self._progress_bar.setRange(0, 0)

    def start_separation(self) -> bool:
        """Launch non-blocking ONNX stem separation in ``SubprocessStemSeparator``."""
        if self.is_running:
            return False
        entry = self.selected_entry()
        if entry is None:
            self._set_status(
                "No installed separation model selected. Open Model Manager to install one.",
                severity="error",
            )
            return False

        separator = self._resolve_separator()
        is_real_separator = isinstance(separator, SubprocessStemSeparator)
        if is_real_separator and not entry.is_onnx_runtime_ready:
            self._set_status(
                f"{entry.display_name} ({entry.filename}) is not an ONNX graph "
                f"({entry.runtime_compatibility}); convert to .onnx and register it via "
                "Model Manager \u2192 Register Local ONNX...",
                severity="error",
            )
            return False

        overlap = self.selected_overlap()
        phase_exact = self._phase_sub_check.isChecked()
        bleed_gate = self._bleed_gate_check.isChecked()
        two_stage_dry = self._dry_vocal_check.isChecked()
        requested_stems = (
            entry.output_stems
            if entry.output_stems
            else (
                FOUR_STEM_ORDER
                if entry.task in (ModelTask.MULTI_STEM_4, ModelTask.MULTI_STEM_6)
                else (StemKind.VOCALS, StemKind.INSTRUMENTAL)
            )
        )
        if two_stage_dry:
            # Replace coarse VOCALS with non-overlapping (LEAD_VOCALS, BACKING_VOCALS) so
            # dry lead vocals are NEVER duplicated alongside VOCALS (+6 dB double stack!).
            expanded: list[StemKind] = []
            for s in requested_stems:
                if s is StemKind.VOCALS:
                    expanded.extend((StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS))
                else:
                    expanded.append(s)
            if StemKind.LEAD_VOCALS not in expanded:
                expanded.extend((StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS))
            requested_stems = tuple(dict.fromkeys(expanded))

        params = StemSeparationParams(
            model_id=entry.model_id,
            model_sha256=entry.sha256,
            overlap=int(overlap),
            sample_rate_hz=self._track.sample_rate_hz,
            two_stage_dry_vocal=two_stage_dry,
            phase_exact_subtraction=phase_exact,
            bleed_gate_enabled=bleed_gate,
        )
        source_audio = self._source_audio
        track_ref = self._track
        sr = track_ref.sample_rate_hz
        mipmap_cache_dir = self._mipmap_cache_dir

        self._cancel_requested = False
        self._active_job = None
        self._set_running_ui(True)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(5)
        self._set_status(
            f"Staging source audio & starting {entry.display_name} (Overlap {int(overlap)})...",
            severity="info",
        )

        def _work() -> tuple[
            dict[StemKind, NDArray[np.float32]],
            dict[StemKind, StemCacheKey],
            dict[StemKind, Path],
            tuple[PhraseSegment, ...],
        ]:
            # Stage temp WAV and compute SHA-256 on worker thread (never freeze Qt GUI thread!)
            source_path = self._ensure_source_wav_path()
            try:
                source_sha = compute_streaming_sha256(source_path)
            except MashupStudioError:
                source_sha = track_ref.audio_sha256

            if self._is_cancel_requested():
                raise SeparationCancelledError("Stem separation cancelled before launch.")

            job = separator.submit_separation(
                source_path=source_path,
                source_audio_sha256=source_sha,
                params=params,
                stems=requested_stems,
            )
            self._active_job = job
            if self._is_cancel_requested():
                job.cancel()
            job_result = job.result()
            raw_stems: dict[StemKind, NDArray[np.float32]] = {}
            stem_keys: dict[StemKind, StemCacheKey] = dict(job_result.stem_keys)
            for skind, cache_key in stem_keys.items():
                mm = separator.cache_store.open_memmap(cache_key)
                try:
                    raw_stems[skind] = np.array(mm, dtype=np.float32, copy=True)
                finally:
                    mm_handle = getattr(mm, "_mmap", None)
                    close_fn = getattr(mm_handle, "close", None)
                    if callable(close_fn):
                        with contextlib.suppress(OSError, BufferError, ValueError):
                            close_fn()
                    del mm
            if is_real_separator:
                has_four_or_split = all(
                    k in raw_stems for k in (StemKind.DRUMS, StemKind.BASS, StemKind.OTHER)
                ) and (StemKind.VOCALS in raw_stems or StemKind.LEAD_VOCALS in raw_stems)
                if phase_exact and has_four_or_split and StemKind.INSTRUMENTAL not in raw_stems:
                    final_stems = _post_process_separated_stems(
                        source_audio,
                        raw_stems,
                        sr,
                        phase_exact_subtraction=True,
                        apply_bleed_gate=False,
                    )
                else:
                    final_stems = raw_stems
            else:
                final_stems = _post_process_separated_stems(
                    source_audio,
                    raw_stems,
                    sr,
                    phase_exact_subtraction=phase_exact,
                    apply_bleed_gate=bleed_gate,
                )

            # Precompute RGB mipmaps & 4-stem phrases off the GUI thread (M9)
            precomputed_mipmaps: dict[StemKind, Path] = {}
            if mipmap_cache_dir is not None and not self._is_cancel_requested():
                mm_store = MipmapCacheStore(mipmaps_dir=mipmap_cache_dir)
                builder = BesselRgbMipmapBuilder()
                for skind, s_arr in final_stems.items():
                    if self._is_cancel_requested():
                        break
                    with contextlib.suppress(MashupStudioError, OSError):
                        st_arr = _to_stereo_export_f32(s_arr, label=skind.value)
                        m_key = MipmapCacheKey(
                            source_digest=track_ref.audio_sha256,
                            stem_kind=skind,
                            sample_rate_hz=track_ref.sample_rate_hz,
                            dtype=MipmapDType.FLOAT32,
                        )
                        acc = builder.create_accumulator(sample_rate_hz=track_ref.sample_rate_hz)
                        acc.feed(st_arr)
                        _hdr, m_path = mm_store.put_from_accumulator(m_key, acc)
                        precomputed_mipmaps[skind] = m_path

            precomputed_phrases = (
                ()
                if self._is_cancel_requested()
                else _segment_four_stem_phrases_off_thread(track_ref, final_stems)
            )
            return (final_stems, stem_keys, precomputed_mipmaps, precomputed_phrases)

        handle_box: list[_ActiveBackgroundHandle] = []

        def _on_ok(result_obj: object) -> None:
            self._active_job = None
            if not self._is_ui_alive():
                return
            with contextlib.suppress(RuntimeError):
                self._poll_timer.stop()
            self._set_running_ui(False)
            if isinstance(result_obj, tuple) and len(result_obj) == 4:
                stems_map, stem_keys, mm_paths, phrases = result_obj
                if isinstance(stems_map, dict):
                    self._last_stems = stems_map
                    self._last_stem_keys = dict(stem_keys) if isinstance(stem_keys, dict) else {}
                    self._last_mipmap_paths = dict(mm_paths) if isinstance(mm_paths, dict) else {}
                    self._last_phrases = tuple(phrases) if isinstance(phrases, tuple) else ()
                    self._progress_bar.setRange(0, 100)
                    self._progress_bar.setValue(100)
                    self._progress_bar.setVisible(True)
                    stem_names = ", ".join(k.value for k in stems_map)
                    self._set_status(
                        f"Separated {len(stems_map)} stem(s) ({stem_names}) and updated timeline.",
                        severity="ok",
                    )
                    self.separation_completed.emit(self._track.track_id, stems_map, entry.model_id)

        def _on_err(err_obj: object) -> None:
            self._active_job = None
            if not self._is_ui_alive():
                return
            with contextlib.suppress(RuntimeError):
                self._poll_timer.stop()
            self._set_running_ui(False)
            if isinstance(err_obj, SeparationCancelledError) or self._cancel_requested:
                self._set_status("Stem separation cancelled.", severity="info")
            else:
                self._set_status(f"Stem separation failed: {err_obj}", severity="error")

        def _on_thread_done() -> None:
            if not self._alive_flag[0]:
                self._release_owned_resources()
                return
            if handle_box and self._sep_handle is handle_box[0]:
                self._sep_handle = None
            if self._closed:
                self._release_owned_resources()

        self._poll_timer.start()
        handle = _launch_background_task(
            _work,
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_thread_done,
            name=f"mashup-sep-{self._track.track_id}",
        )
        handle_box.append(handle)
        self._sep_handle = handle
        return True

    def _is_cancel_requested(self) -> bool:
        return self._cancel_requested

    def cancel_active_separation(self) -> None:
        self._cancel_requested = True
        job = self._active_job
        if job is not None:
            with contextlib.suppress(Exception):
                job.cancel()
        if self.is_running and self._is_ui_alive():
            if self._pack_dl_handle is not None and self._pack_dl_handle.is_running:
                self._set_status("Cancelling model pack download...", severity="info")
            else:
                self._set_status("Cancelling stem separation worker...", severity="info")

    def _on_cancel_clicked(self) -> None:
        if self.is_running:
            self.cancel_active_separation()
        else:
            self.reject()

    def _release_owned_resources(self) -> None:
        if self._owns_separator and self._separator is not None:
            with contextlib.suppress(Exception):
                self._separator.close(cancel_active=True)
            self._separator = None
            self._owns_separator = False
        with self._resource_lock:
            dirs = list(self._temp_dirs)
            self._temp_dirs.clear()
        for td in dirs:
            with contextlib.suppress(Exception):
                td.cleanup()

    def _cleanup_resources(self) -> None:
        self._closed = True
        with contextlib.suppress(RuntimeError):
            self._poll_timer.stop()
        if self.is_running:
            self.cancel_active_separation()
            if self._sep_handle is not None:
                self._sep_handle.join_briefly(1.5)
            if self._pack_dl_handle is not None:
                self._pack_dl_handle.join_briefly(0.5)
        if self._sep_handle is None or not self._sep_handle.thread.is_alive():
            self._release_owned_resources()

    def accept(self) -> None:
        self._cleanup_resources()
        super().accept()

    def reject(self) -> None:
        self._cleanup_resources()
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._cleanup_resources()
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# 4d. Cue Markers & Rekordbox Hot-Cue Manager Dialog (`CueMarkersDialog`)
# ---------------------------------------------------------------------------


_CUE_SWATCH_PALETTE: Final[tuple[str, ...]] = (
    "#38BDF8",
    "#34D399",
    "#F43F5E",
    "#F59E0B",
    "#A855F7",
    "#3B82F6",
    "#FB923C",
    "#84CC16",
)


def _make_color_swatch_icon(color_hex: str, size: int = 12) -> QtGui.QIcon:
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    p.setPen(QtGui.QPen(QtGui.QColor("#0B0E15"), 1.0))
    p.setBrush(QtGui.QColor(color_hex))
    p.drawRoundedRect(QtCore.QRectF(1.0, 1.0, float(size - 2), float(size - 2)), 3.0, 3.0)
    p.end()
    return QtGui.QIcon(pm)


class CueMarkersDialog(QtWidgets.QDialog):
    """Dark-studio dialog for adding, editing, and removing timeline CueMarkers."""

    cue_jump_requested = QtCore.Signal(float)  # position_beats

    def __init__(
        self,
        cue_markers: Sequence[CueMarker],
        *,
        playhead_beats: float = 0.0,
        phrase_presets: Sequence[tuple[str, float, str]] = (),
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cue Markers & Rekordbox Hot Cues")
        self.resize(680, 480)
        self.setStyleSheet(STUDIO_DARK_QSS)

        self._cues: list[CueMarker] = list(cue_markers)
        self._playhead_beats = max(0.0, float(playhead_beats))
        self._phrase_presets = tuple(phrase_presets)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QtWidgets.QFrame(self)
        hdr.setObjectName("DialogHeaderBanner")
        hl = QtWidgets.QHBoxLayout(hdr)
        hl.setContentsMargins(12, 8, 12, 8)
        title_box = QtWidgets.QVBoxLayout()
        t_lbl = QtWidgets.QLabel("Cue Markers & Hot Cues", hdr)
        t_lbl.setObjectName("DialogHeaderTitle")
        s_lbl = QtWidgets.QLabel(
            "Manage timeline hot cues, vocal-in markers, and loops exported to Rekordbox XML.",
            hdr,
        )
        s_lbl.setObjectName("MutedLabel")
        title_box.addWidget(t_lbl)
        title_box.addWidget(s_lbl)
        hl.addLayout(title_box, stretch=1)
        self._auto_phrases_btn: QtWidgets.QPushButton | None = None
        if self._phrase_presets:
            btn = QtWidgets.QPushButton("Auto-Add from Phrases", hdr)
            btn.setObjectName("PresetChip")
            btn.setToolTip("Populate hot cues automatically from detected reference track phrases")
            _no_focus(btn)
            btn.clicked.connect(self.add_cues_from_phrases)
            hl.addWidget(btn)
            self._auto_phrases_btn = btn
        root.addWidget(hdr)

        self._table = QtWidgets.QTableWidget(0, 5, self)
        self._table.setHorizontalHeaderLabels(["Label", "Beat", "Kind", "Color", "Loop Beats"])
        self._table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self._table, stretch=1)

        form_card = QtWidgets.QFrame(self)
        form_card.setObjectName("SectionCard")
        grid = QtWidgets.QGridLayout(form_card)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setSpacing(6)

        grid.addWidget(QtWidgets.QLabel("Label:", form_card), 0, 0)
        self._label_edit = QtWidgets.QLineEdit("Drop", form_card)
        grid.addWidget(self._label_edit, 0, 1)

        grid.addWidget(QtWidgets.QLabel("Position (Beats):", form_card), 0, 2)
        self._beat_spin = QtWidgets.QDoubleSpinBox(form_card)
        self._beat_spin.setRange(0.0, 100_000.0)
        self._beat_spin.setDecimals(2)
        self._beat_spin.setValue(round(self._playhead_beats, 2))
        grid.addWidget(self._beat_spin, 0, 3)

        grid.addWidget(QtWidgets.QLabel("Kind:", form_card), 1, 0)
        self._kind_combo = StudioComboBox(form_card)
        for kind in CueKind:
            self._kind_combo.addItem(kind.value.replace("_", " ").title(), kind)
        grid.addWidget(self._kind_combo, 1, 1)

        grid.addWidget(QtWidgets.QLabel("Color:", form_card), 1, 2)
        color_row = QtWidgets.QHBoxLayout()
        color_row.setSpacing(4)
        self._color_edit = QtWidgets.QLineEdit("#38BDF8", form_card)
        self._color_edit.setFixedWidth(84)
        color_row.addWidget(self._color_edit)
        for sw_hex in _CUE_SWATCH_PALETTE:
            sw_btn = QtWidgets.QPushButton("", form_card)
            sw_btn.setFixedSize(18, 18)
            sw_btn.setStyleSheet(
                f"background-color: {sw_hex}; border: 1px solid #334155; "
                "border-radius: 4px; padding: 0px;"
            )
            sw_btn.setToolTip(f"Use cue color {sw_hex}")
            _no_focus(sw_btn)
            sw_btn.clicked.connect(lambda _checked=False, hx=sw_hex: self._color_edit.setText(hx))
            color_row.addWidget(sw_btn)
        color_row.addStretch(1)
        grid.addLayout(color_row, 1, 3)

        grid.addWidget(QtWidgets.QLabel("Loop Length (0 = None):", form_card), 2, 0)
        self._loop_spin = QtWidgets.QDoubleSpinBox(form_card)
        self._loop_spin.setRange(0.0, 1024.0)
        self._loop_spin.setDecimals(2)
        self._loop_spin.setValue(0.0)
        grid.addWidget(self._loop_spin, 2, 1)

        btn_row = QtWidgets.QHBoxLayout()
        self._add_btn = QtWidgets.QPushButton("Add Cue", form_card)
        self._add_btn.setObjectName("PrimaryButton")
        self._update_btn = QtWidgets.QPushButton("Update Selected", form_card)
        self._delete_btn = QtWidgets.QPushButton("Delete Selected", form_card)
        btn_row.addWidget(self._add_btn)
        btn_row.addWidget(self._update_btn)
        btn_row.addWidget(self._delete_btn)
        grid.addLayout(btn_row, 2, 2, 1, 2)
        root.addWidget(form_card)

        self._status_label = QtWidgets.QLabel(f"{len(self._cues)} cue marker(s) configured.", self)
        self._status_label.setObjectName("MutedLabel")
        root.addWidget(self._status_label)

        footer = QtWidgets.QHBoxLayout()
        self._jump_btn = QtWidgets.QPushButton("Jump Playhead to Cue", self)
        self._jump_btn.setObjectName("MiniActionButton")
        self._jump_btn.setToolTip("Seek timeline playhead directly to the selected cue marker")
        _no_focus(self._jump_btn)
        footer.addWidget(self._jump_btn)
        footer.addStretch(1)
        cancel_btn = QtWidgets.QPushButton("Cancel", self)
        apply_btn = QtWidgets.QPushButton("Apply Cues", self)
        apply_btn.setObjectName("PrimaryButton")
        footer.addWidget(cancel_btn)
        footer.addWidget(apply_btn)
        root.addLayout(footer)

        self._add_btn.clicked.connect(self.add_cue_from_inputs)
        self._update_btn.clicked.connect(self.update_selected_cue_from_inputs)
        self._delete_btn.clicked.connect(self.delete_selected_cue)
        self._jump_btn.clicked.connect(self._jump_to_selected_cue)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        self._table.doubleClicked.connect(lambda _idx: self._jump_to_selected_cue())
        cancel_btn.clicked.connect(self.reject)
        apply_btn.clicked.connect(self.accept)

        self._refresh_table()

    def _jump_to_selected_cue(self) -> None:
        row = self._table.currentRow()
        if 0 <= row < len(self._cues):
            cue = self._cues[row]
            self.cue_jump_requested.emit(cue.position_beats)
            self._status_label.setText(
                f"Jumped playhead to '{cue.label}' (Beat {cue.position_beats:.2f})."
            )

    def add_cues_from_phrases(self) -> int:
        prev_row = self._table.currentRow()
        prev_cue_id = self._cues[prev_row].cue_id if 0 <= prev_row < len(self._cues) else None
        existing_beats = {round(c.position_beats, 2) for c in self._cues}
        added = 0
        for label, beat_pos, color_hex in self._phrase_presets:
            key = round(float(beat_pos), 2)
            if key in existing_beats:
                continue
            self._cues.append(
                CueMarker(
                    cue_id=f"cue-phr-{uuid.uuid4().hex[:6]}",
                    label=label,
                    position_beats=max(0.0, key),
                    kind=CueKind.PHRASE,
                    color_hex=color_hex,
                )
            )
            existing_beats.add(key)
            added += 1
        self._cues.sort(key=lambda c: c.position_beats)
        self._refresh_table(selected_cue_id=prev_cue_id)
        if added > 0:
            self._status_label.setText(f"Added {added} cue marker(s) from detected phrases.")
        return added

    @property
    def cue_markers(self) -> tuple[CueMarker, ...]:
        return tuple(self._cues)

    @property
    def label_edit(self) -> QtWidgets.QLineEdit:
        return self._label_edit

    @property
    def beat_spin(self) -> QtWidgets.QDoubleSpinBox:
        return self._beat_spin

    @property
    def kind_combo(self) -> QtWidgets.QComboBox:
        return self._kind_combo

    @property
    def color_edit(self) -> QtWidgets.QLineEdit:
        return self._color_edit

    @property
    def loop_spin(self) -> QtWidgets.QDoubleSpinBox:
        return self._loop_spin

    @property
    def table(self) -> QtWidgets.QTableWidget:
        return self._table

    def _refresh_table(self, selected_cue_id: str | None = None) -> None:
        prev_row = self._table.currentRow()
        with QtCore.QSignalBlocker(self._table):
            self._table.setRowCount(len(self._cues))
            for row, cue in enumerate(self._cues):
                self._table.setItem(row, 0, QtWidgets.QTableWidgetItem(cue.label))
                self._table.setItem(row, 1, QtWidgets.QTableWidgetItem(f"{cue.position_beats:.2f}"))
                kind_disp = cue.kind.value.replace("_", " ").title()
                self._table.setItem(row, 2, QtWidgets.QTableWidgetItem(kind_disp))
                color_item = QtWidgets.QTableWidgetItem(
                    _make_color_swatch_icon(cue.color_hex), cue.color_hex
                )
                self._table.setItem(row, 3, color_item)
                loop_txt = (
                    f"{cue.loop_length_beats:.2f}" if cue.loop_length_beats is not None else "—"
                )
                self._table.setItem(row, 4, QtWidgets.QTableWidgetItem(loop_txt))

            if self._cues:
                target_row: int | None = None
                if selected_cue_id is not None:
                    for idx, cue in enumerate(self._cues):
                        if cue.cue_id == selected_cue_id:
                            target_row = idx
                            break
                if target_row is None:
                    target_row = prev_row if (0 <= prev_row < len(self._cues)) else 0
                self._table.setCurrentCell(target_row, 0)
                self._table.selectRow(target_row)
            else:
                self._table.clearSelection()
                self._table.setCurrentCell(-1, -1)

        self._on_selection_changed()
        self._jump_btn.setEnabled(0 <= self._table.currentRow() < len(self._cues))
        self._status_label.setText(f"{len(self._cues)} cue marker(s) configured.")

    def _on_selection_changed(self) -> None:
        row = self._table.currentRow()
        has_valid_row = 0 <= row < len(self._cues)
        self._jump_btn.setEnabled(has_valid_row)
        if not has_valid_row:
            return
        cue = self._cues[row]
        self._label_edit.setText(cue.label)
        self._beat_spin.setValue(cue.position_beats)
        for idx in range(self._kind_combo.count()):
            if self._kind_combo.itemData(idx) in (cue.kind, cue.kind.value):
                self._kind_combo.setCurrentIndex(idx)
                break
        self._color_edit.setText(cue.color_hex)
        self._loop_spin.setValue(cue.loop_length_beats or 0.0)

    def _build_cue_from_inputs(self, *, cue_id: str | None = None) -> CueMarker:
        cid = cue_id or f"cue-{uuid.uuid4().hex[:8]}"
        kind = _decode_combo_enum(self._kind_combo, CueKind, "cue_kind")
        loop_val = float(self._loop_spin.value())
        return CueMarker(
            cue_id=cid,
            label=self._label_edit.text().strip(),
            position_beats=float(self._beat_spin.value()),
            kind=kind,
            color_hex=self._color_edit.text().strip() or "#38BDF8",
            loop_length_beats=loop_val if loop_val > 0.0 else None,
        )

    def add_cue_from_inputs(self) -> bool:
        try:
            cue = self._build_cue_from_inputs()
        except ContractValidationError as err:
            self._status_label.setText(f"Invalid cue: {err}")
            return False
        self._cues.append(cue)
        self._cues.sort(key=lambda c: c.position_beats)
        self._refresh_table(selected_cue_id=cue.cue_id)
        return True

    def update_selected_cue_from_inputs(self) -> bool:
        row = self._table.currentRow()
        if not (0 <= row < len(self._cues)):
            self._status_label.setText("Select a cue row to update.")
            return False
        try:
            cue = self._build_cue_from_inputs(cue_id=self._cues[row].cue_id)
        except ContractValidationError as err:
            self._status_label.setText(f"Invalid cue: {err}")
            return False
        self._cues[row] = cue
        self._cues.sort(key=lambda c: c.position_beats)
        self._refresh_table(selected_cue_id=cue.cue_id)
        return True

    def delete_selected_cue(self) -> bool:
        row = self._table.currentRow()
        if not (0 <= row < len(self._cues)):
            return False
        self._cues.pop(row)
        next_cue_id = self._cues[min(row, len(self._cues) - 1)].cue_id if self._cues else None
        self._refresh_table(selected_cue_id=next_cue_id)
        return True


# ---------------------------------------------------------------------------
# 5. Timeline Event Filter (DnD + Space Pan vs Play/Pause Arbitration)
# ---------------------------------------------------------------------------


class _TimelineEventFilter(QtCore.QObject):
    """Installs drag-and-drop, Space pan/play, and Tab Focus Mode arbitration on timeline."""

    library_drop_received = QtCore.Signal(object, float)  # (tuple[dict, ...], drop_x_px)
    file_drop_received = QtCore.Signal(object, float)  # (tuple[Path, ...], drop_x_px)
    space_play_pause_triggered = QtCore.Signal()
    tab_focus_mode_triggered = QtCore.Signal()

    def __init__(
        self,
        timeline_widget: WaveformTimelineWidget,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._timeline = timeline_widget
        self._drop_forward_widgets: list[QtWidgets.QWidget] = []
        self._space_down = False
        self._space_panned = False

    def register_drop_widget(self, widget: QtWidgets.QWidget) -> None:
        """Accept drag-and-drop on an overlay widget and forward coordinates to timeline."""
        if widget not in self._drop_forward_widgets:
            self._drop_forward_widgets.append(widget)
            widget.setAcceptDrops(True)
            widget.installEventFilter(self)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        is_timeline = watched is self._timeline
        is_overlay = (
            isinstance(watched, QtWidgets.QWidget) and watched in self._drop_forward_widgets
        )
        if not is_timeline and not is_overlay:
            return False
        etype = event.type()

        # 1. Space pan-vs-play/pause & Tab Focus Mode (before QWidget focusNextPrevChild):
        if is_timeline:
            if etype == QtCore.QEvent.Type.FocusOut:
                self._space_down = False
                self._space_panned = False
                return False

            if etype == QtCore.QEvent.Type.KeyPress and isinstance(event, QtGui.QKeyEvent):
                if (
                    event.key() == QtCore.Qt.Key.Key_Tab
                    and event.modifiers() == QtCore.Qt.KeyboardModifier.NoModifier
                    and not event.isAutoRepeat()
                ):
                    self.tab_focus_mode_triggered.emit()
                    event.accept()
                    return True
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

        # 2. Drag-and-drop from TrackLibraryDock or OS file manager (timeline + overlay)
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
            if is_overlay and isinstance(watched, QtWidgets.QWidget):
                mapped = watched.mapTo(self._timeline, event.position().toPoint())
                drop_x = float(mapped.x())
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
# 6. Central Timeline Workspace (`EmptyWorkspaceOverlay`, `TimelineWorkspaceWidget`)
# ---------------------------------------------------------------------------


class EmptyWorkspaceOverlay(QtWidgets.QWidget):
    """Crisp native Qt empty-workspace onboarding overlay over the WebGPU timeline."""

    import_audio_requested = QtCore.Signal()
    load_demo_requested = QtCore.Signal()
    open_project_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("EmptyWorkspaceOverlay")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAcceptDrops(True)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(14, 54, 14, 20)
        outer.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        self._card = QtWidgets.QFrame(self)
        self._card.setObjectName("EmptyStateCard")
        self._card.setMaximumWidth(560)
        card_lay = QtWidgets.QVBoxLayout(self._card)
        card_lay.setContentsMargins(16, 18, 16, 16)
        card_lay.setSpacing(11)

        hdr_row = QtWidgets.QHBoxLayout()
        hdr_row.setSpacing(10)
        hdr_row.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        emblem = QtWidgets.QLabel(self._card)
        emblem.setPixmap(_make_studio_icon("brand", size=24).pixmap(24, 24))
        hdr_row.addWidget(emblem)

        title = QtWidgets.QLabel("Mashup Studio Workspace", self._card)
        title.setObjectName("EmptyStateTitle")
        hdr_row.addWidget(title)
        card_lay.addLayout(hdr_row)

        subtitle = QtWidgets.QLabel(
            "Drop WAV, FLAC, AIFF, OGG, or MP3 files directly onto the timeline, "
            "or start a session below:",
            self._card,
        )
        subtitle.setObjectName("EmptyStateSubtitle")
        subtitle.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        subtitle.setWordWrap(True)
        card_lay.addWidget(subtitle)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        self._import_btn = QtWidgets.QPushButton("Import Audio...", self._card)
        self._import_btn.setObjectName("PrimaryButton")
        self._import_btn.setIcon(_make_studio_icon("import", color="#FFFFFF", size=14))
        self._import_btn.setToolTip("Decode, analyze BPM/Key/LUFS, and add tracks (Ctrl+I)")
        _no_focus(self._import_btn)
        btn_row.addWidget(self._import_btn)

        self._demo_btn = QtWidgets.QPushButton("Load Demo Mashup", self._card)
        self._demo_btn.setIcon(_make_studio_icon("demo", color="#34D399", size=14))
        self._demo_btn.setToolTip("Load a complete 4-stem DJ mashup showcase")
        _no_focus(self._demo_btn)
        btn_row.addWidget(self._demo_btn)

        self._open_btn = QtWidgets.QPushButton("Open .mashup...", self._card)
        self._open_btn.setIcon(_make_studio_icon("open", color="#CBD5E1", size=14))
        self._open_btn.setToolTip("Open an existing Mashup Studio project (Ctrl+O)")
        _no_focus(self._open_btn)
        btn_row.addWidget(self._open_btn)
        card_lay.addLayout(btn_row)

        # 4-Step Guided Mashup Workflow Strip
        wf_row = QtWidgets.QHBoxLayout()
        wf_row.setSpacing(6)
        wf_row.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        for idx, step_txt in enumerate(
            ("1 Import Audio", "2 Split Stems", "3 Match Key & BPM", "4 Export Master")
        ):
            if idx > 0:
                arr = QtWidgets.QLabel("\u2192", self._card)
                arr.setObjectName("EmptyStateHint")
                wf_row.addWidget(arr)
            pill = QtWidgets.QLabel(step_txt, self._card)
            pill.setObjectName("WorkflowStepPill")
            wf_row.addWidget(pill)
        card_lay.addLayout(wf_row)

        # Live Studio Readiness Telemetry Pills (AI Models + Audio Backend)
        ready_row = QtWidgets.QHBoxLayout()
        ready_row.setSpacing(8)
        ready_row.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._models_ready_pill = QtWidgets.QLabel("", self._card)
        self._models_ready_pill.setObjectName("ReadinessPill")
        self._models_ready_pill.setVisible(False)
        ready_row.addWidget(self._models_ready_pill)
        self._audio_ready_pill = QtWidgets.QLabel("", self._card)
        self._audio_ready_pill.setObjectName("ReadinessPill")
        self._audio_ready_pill.setVisible(False)
        ready_row.addWidget(self._audio_ready_pill)
        card_lay.addLayout(ready_row)

        hint = QtWidgets.QLabel(
            "Phrase-aligned beatgrid  ·  Camelot harmonic match  ·  "
            "4-stem ONNX isolation  ·  Ctrl+K Palette  ·  F1 Shortcuts",
            self._card,
        )
        hint.setObjectName("EmptyStateHint")
        hint.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        hint.setWordWrap(True)
        card_lay.addWidget(hint)

        outer.addWidget(self._card)

        self._import_btn.clicked.connect(self.import_audio_requested.emit)
        self._demo_btn.clicked.connect(self.load_demo_requested.emit)
        self._open_btn.clicked.connect(self.open_project_requested.emit)

    def set_readiness_status(
        self,
        *,
        installed_models: int,
        audio_label: str,
        audio_ready: bool,
    ) -> None:
        if installed_models > 0:
            self._models_ready_pill.setText(f"\u25cf {installed_models} Track-B AI Models Ready")
            self._models_ready_pill.setProperty("muted", False)
        else:
            self._models_ready_pill.setText("\u25cb 0 AI Models Installed")
            self._models_ready_pill.setProperty("muted", True)
        self._models_ready_pill.setVisible(True)
        st1 = self._models_ready_pill.style()
        if st1 is not None:
            st1.unpolish(self._models_ready_pill)
            st1.polish(self._models_ready_pill)

        dot = "\u25cf" if audio_ready else "\u25cb"
        self._audio_ready_pill.setText(f"{dot} {audio_label}")
        self._audio_ready_pill.setProperty("muted", not audio_ready)
        self._audio_ready_pill.setVisible(True)
        st2 = self._audio_ready_pill.style()
        if st2 is not None:
            st2.unpolish(self._audio_ready_pill)
            st2.polish(self._audio_ready_pill)

    @property
    def card(self) -> QtWidgets.QFrame:
        return self._card

    @property
    def import_button(self) -> QtWidgets.QPushButton:
        return self._import_btn

    @property
    def load_demo_button(self) -> QtWidgets.QPushButton:
        return self._demo_btn

    @property
    def open_project_button(self) -> QtWidgets.QPushButton:
        return self._open_btn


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
        self._has_active_phrase = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Compact Responsive Top Timeline Toolbar (zero overlaps at 1024px..1440px+)
        toolbar = QtWidgets.QFrame(self)
        toolbar.setObjectName("TimelineToolbar")
        tb_outer = QtWidgets.QVBoxLayout(toolbar)
        tb_outer.setContentsMargins(4, 5, 4, 5)
        tb_outer.setSpacing(4)

        row1 = QtWidgets.QHBoxLayout()
        row1.setSpacing(1)

        self._playhead_lcd = QtWidgets.QLabel("Bar 001:1 | 00:00.000", toolbar)
        self._playhead_lcd.setObjectName("PlayheadLcd")
        self._playhead_lcd.setFixedWidth(140)
        self._playhead_lcd.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        row1.addWidget(self._playhead_lcd)

        # Live active phrase indicator pill synced with playhead position
        self._active_phrase_pill = QtWidgets.QLabel("—", toolbar)
        self._active_phrase_pill.setObjectName("PhrasePill")
        self._active_phrase_pill.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._active_phrase_pill.setToolTip("Active musical phrase at current playhead position")
        self._active_phrase_pill.setVisible(False)
        row1.addWidget(self._active_phrase_pill)

        # Zoom controls
        self._zoom_out_btn = QtWidgets.QPushButton("-", toolbar)
        self._zoom_out_btn.setFixedWidth(22)
        self._zoom_out_btn.setStyleSheet("padding: 3px 2px;")
        self._zoom_out_btn.setToolTip("Zoom Out (-)")
        _no_focus(self._zoom_out_btn)
        row1.addWidget(self._zoom_out_btn)

        self._zoom_in_btn = QtWidgets.QPushButton("+", toolbar)
        self._zoom_in_btn.setFixedWidth(22)
        self._zoom_in_btn.setStyleSheet("padding: 3px 2px;")
        self._zoom_in_btn.setToolTip("Zoom In (+)")
        _no_focus(self._zoom_in_btn)
        row1.addWidget(self._zoom_in_btn)

        self._zoom_fit_btn = QtWidgets.QPushButton("Fit", toolbar)
        self._zoom_fit_btn.setFixedWidth(28)
        self._zoom_fit_btn.setStyleSheet("padding: 3px 3px;")
        self._zoom_fit_btn.setToolTip("Zoom to Fit Project")
        _no_focus(self._zoom_fit_btn)
        row1.addWidget(self._zoom_fit_btn)

        # Phrase Snap selector (generous width prevents "Snap: 8B"/"Snap: 16B" clipping!)
        self._snap_combo = StudioComboBox(toolbar)
        self._snap_combo.addItem("Snap: Off", 0)
        self._snap_combo.addItem("Snap: 4B", 4)
        self._snap_combo.addItem("Snap: 8B", 8)
        self._snap_combo.addItem("Snap: 16B", 16)
        self._snap_combo.setCurrentIndex(2)  # 8 Bars default
        self._snap_combo.setMinimumWidth(92)
        self._snap_combo.setFixedWidth(92)
        self._snap_combo.setToolTip("Phrase-quantized magnetic snap (Hold Alt to fine-nudge)")
        row1.addWidget(self._snap_combo)

        # Lane display mode selector
        self._lane_mode_combo = StudioComboBox(toolbar)
        self._lane_mode_combo.addItem("Lanes: Mix", LaneDisplayMode.COLLAPSED)
        self._lane_mode_combo.addItem("Lanes: 4-Stem", LaneDisplayMode.EXPANDED_STACKED)
        self._lane_mode_combo.addItem("Lanes: Overlay", LaneDisplayMode.OVERLAID)
        self._lane_mode_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._lane_mode_combo.setMinimumContentsLength(9)
        self._lane_mode_combo.setMinimumWidth(96)
        self._lane_mode_combo.setMaximumWidth(114)
        self._lane_mode_combo.setToolTip("Stem lane display mode for active track")
        row1.addWidget(self._lane_mode_combo)

        row1.addStretch(1)

        # Compact unified clip-action & history cluster (fits cleanly down to 1024px!)
        self._dup_clip_btn = QtWidgets.QPushButton("", toolbar)
        self._dup_clip_btn.setObjectName("MiniActionButton")
        self._dup_clip_btn.setIcon(_make_studio_icon("duplicate", color="#94A3B8", size=14))
        self._dup_clip_btn.setFixedWidth(22)
        self._dup_clip_btn.setToolTip("Duplicate selected clip (Ctrl+D)")
        self._dup_clip_btn.setEnabled(False)
        _no_focus(self._dup_clip_btn)
        row1.addWidget(self._dup_clip_btn)

        self._del_clip_btn = QtWidgets.QPushButton("", toolbar)
        self._del_clip_btn.setObjectName("MiniActionButton")
        self._del_clip_btn.setIcon(_make_studio_icon("trash", color="#94A3B8", size=14))
        self._del_clip_btn.setFixedWidth(22)
        self._del_clip_btn.setToolTip("Remove selected clip (Del)")
        self._del_clip_btn.setEnabled(False)
        _no_focus(self._del_clip_btn)
        row1.addWidget(self._del_clip_btn)

        self._undo_btn = QtWidgets.QPushButton("", toolbar)
        self._undo_btn.setObjectName("MiniActionButton")
        self._undo_btn.setIcon(_make_studio_icon("undo", color="#CBD5E1", size=14))
        self._undo_btn.setFixedWidth(22)
        self._undo_btn.setToolTip("Undo (Ctrl+Z)")
        self._undo_btn.setEnabled(False)
        _no_focus(self._undo_btn)
        row1.addWidget(self._undo_btn)

        self._redo_btn = QtWidgets.QPushButton("", toolbar)
        self._redo_btn.setObjectName("MiniActionButton")
        self._redo_btn.setIcon(_make_studio_icon("redo", color="#CBD5E1", size=14))
        self._redo_btn.setFixedWidth(22)
        self._redo_btn.setToolTip("Redo (Ctrl+Y)")
        self._redo_btn.setEnabled(False)
        _no_focus(self._redo_btn)
        row1.addWidget(self._redo_btn)
        tb_outer.addLayout(row1)

        # Row 2: Beatgrid Multipliers, BPM Range Preset, & Beatgrid Slip Controls
        row2 = QtWidgets.QHBoxLayout()
        row2.setSpacing(3)

        self._grid_lbl = QtWidgets.QLabel("Grid:", toolbar)
        self._grid_lbl.setObjectName("MutedLabel")
        row2.addWidget(self._grid_lbl)

        self._grid_x2_btn = QtWidgets.QPushButton("\u00d72", toolbar)
        self._grid_x2_btn.setFixedWidth(28)
        self._grid_x2_btn.setStyleSheet("padding: 3px 2px;")
        self._grid_x2_btn.setToolTip("Double beatgrid tempo (x2)")
        _no_focus(self._grid_x2_btn)
        row2.addWidget(self._grid_x2_btn)

        self._grid_half_btn = QtWidgets.QPushButton("\u00f72", toolbar)
        self._grid_half_btn.setFixedWidth(28)
        self._grid_half_btn.setStyleSheet("padding: 3px 2px;")
        self._grid_half_btn.setToolTip("Halve beatgrid tempo (/2)")
        _no_focus(self._grid_half_btn)
        row2.addWidget(self._grid_half_btn)

        self._grid_two_thirds_btn = QtWidgets.QPushButton("\u00f73\u00d72", toolbar)
        self._grid_two_thirds_btn.setFixedWidth(42)
        self._grid_two_thirds_btn.setStyleSheet("padding: 3px 2px;")
        self._grid_two_thirds_btn.setToolTip("Triplet-to-duple beatgrid multiplier (/3x2)")
        _no_focus(self._grid_two_thirds_btn)
        row2.addWidget(self._grid_two_thirds_btn)

        self._preset_lbl = QtWidgets.QLabel("Range:", toolbar)
        self._preset_lbl.setObjectName("MutedLabel")
        row2.addWidget(self._preset_lbl)

        self._bpm_preset_combo = StudioComboBox(toolbar)
        self._bpm_preset_combo.addItem("70-140 BPM", BpmRangePreset.BPM_70_140)
        self._bpm_preset_combo.addItem("90-180 BPM", BpmRangePreset.BPM_90_180)
        self._bpm_preset_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._bpm_preset_combo.setMinimumContentsLength(8)
        self._bpm_preset_combo.setMinimumWidth(86)
        self._bpm_preset_combo.setMaximumWidth(104)
        self._bpm_preset_combo.setToolTip("Beatgrid BPM folding range preset")
        row2.addWidget(self._bpm_preset_combo)

        self._slip_lbl = QtWidgets.QLabel("Slip:", toolbar)
        self._slip_lbl.setObjectName("MutedLabel")
        row2.addWidget(self._slip_lbl)

        self._slip_left_btn = QtWidgets.QPushButton("-10ms", toolbar)
        self._slip_left_btn.setToolTip("Slip beatgrid earlier by 10 ms")
        _no_focus(self._slip_left_btn)
        row2.addWidget(self._slip_left_btn)

        self._slip_right_btn = QtWidgets.QPushButton("+10ms", toolbar)
        self._slip_right_btn.setToolTip("Slip beatgrid later by 10 ms")
        _no_focus(self._slip_right_btn)
        row2.addWidget(self._slip_right_btn)

        self._slip_reset_btn = QtWidgets.QPushButton("Reset", toolbar)
        self._slip_reset_btn.setToolTip("Reset beatgrid slip offset to 0")
        _no_focus(self._slip_reset_btn)
        row2.addWidget(self._slip_reset_btn)

        row2.addStretch(1)
        self._snap_status_label = QtWidgets.QLabel("Alt: Fine · Ctrl: Warp", toolbar)
        self._snap_status_label.setObjectName("MutedLabel")
        self._snap_status_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        row2.addWidget(self._snap_status_label)
        tb_outer.addLayout(row2)

        layout.addWidget(toolbar)

        # Embed WebGPU timeline alongside an auto-hiding native vertical QScrollBar
        # and a crisp native Qt empty-workspace onboarding overlay.
        self._canvas_host = QtWidgets.QWidget(self)
        canvas_row = QtWidgets.QHBoxLayout(self._canvas_host)
        canvas_row.setContentsMargins(0, 0, 0, 0)
        canvas_row.setSpacing(0)
        canvas_row.addWidget(self._timeline, stretch=1)

        self._v_scrollbar = QtWidgets.QScrollBar(QtCore.Qt.Orientation.Vertical, self._canvas_host)
        self._v_scrollbar.setSingleStep(24)
        self._v_scrollbar.setVisible(False)
        self._v_scrollbar.setToolTip("Scroll tracks vertically (or Alt + Mouse Wheel)")
        canvas_row.addWidget(self._v_scrollbar)
        layout.addWidget(self._canvas_host, stretch=1)

        # Bird's-eye interactive overview minimap & zoom lens bar
        self._minimap_bar = TimelineMinimapBar(
            header_width_px=self._timeline.state.layout_config.header_width_px,
            parent=self,
        )
        layout.addWidget(self._minimap_bar)

        # Floating non-blocking studio toast notification anchored inside timeline workspace
        self._toast_overlay = StudioToastOverlay(self._canvas_host)
        self._toast_overlay.raise_()

        # Replace low-res GPU bitmap placeholder with crisp native Qt onboarding card
        self._timeline.set_show_gpu_empty_card(False)
        self._empty_overlay = EmptyWorkspaceOverlay(self._canvas_host)
        self._empty_overlay.raise_()
        self._empty_overlay.setVisible(
            not self._timeline.manifest.tracks and not self._timeline.manifest.clips
        )
        self._timeline.installEventFilter(self)

        self._timeline.scroll_metrics_changed.connect(self._on_timeline_scroll_metrics_changed)
        self._timeline.viewport_changed.connect(lambda _s, _f: self.sync_minimap())
        self._timeline.loop_region_changed.connect(lambda _e, _s, _end: self.sync_minimap())
        self._v_scrollbar.valueChanged.connect(self._on_scrollbar_value_changed)
        self._minimap_bar.pan_start_requested.connect(self._timeline.pan_to_frame)
        self._minimap_bar.viewport_range_requested.connect(self._timeline.set_viewport_range)
        self._minimap_bar.zoom_fit_requested.connect(self._timeline.zoom_to_fit)

        # Wire controls
        self._zoom_in_btn.clicked.connect(lambda: self._timeline.zoom_in())
        self._zoom_out_btn.clicked.connect(lambda: self._timeline.zoom_out())
        self._zoom_fit_btn.clicked.connect(lambda: self._timeline.zoom_to_fit())
        self._snap_combo.currentIndexChanged.connect(self._on_snap_changed)
        self._lane_mode_combo.currentIndexChanged.connect(self._on_lane_mode_changed)
        self._dup_clip_btn.clicked.connect(lambda: self._timeline.duplicate_selected_clip())
        self._del_clip_btn.clicked.connect(lambda: self._timeline.remove_selected_clip())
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

    def set_active_phrase(self, label: PhraseLabel | None) -> None:
        self._has_active_phrase = label is not None
        if label is None:
            self._active_phrase_pill.setText("—")
            self._active_phrase_pill.setVisible(False)
            return
        phrase_styles: dict[PhraseLabel, tuple[str, str]] = {
            PhraseLabel.INTRO: ("#7DD3FC", "#0F293B"),
            PhraseLabel.VERSE: ("#6EE7B7", "#0D2D21"),
            PhraseLabel.CHORUS: ("#FDBA74", "#331F0D"),
            PhraseLabel.DROP: ("#FDA4AF", "#38121E"),
            PhraseLabel.BRIDGE: ("#D8B4FE", "#26153A"),
            PhraseLabel.BREAKDOWN: ("#FCD34D", "#33220B"),
            PhraseLabel.OUTRO: ("#93C5FD", "#15233B"),
        }
        fg_hex, bg_hex = phrase_styles.get(label, ("#CBD5E1", "#182032"))
        self._active_phrase_pill.setText(label.value.upper())
        self._active_phrase_pill.setStyleSheet(
            f"background-color: {bg_hex}; color: {fg_hex}; border: 1px solid {fg_hex}; "
            "border-radius: 5px; padding: 2px 7px; "
            "font-family: 'JetBrains Mono', 'DejaVu Sans Mono', monospace; "
            "font-size: 10px; font-weight: 800; letter-spacing: 0.4px;"
        )
        self._active_phrase_pill.setVisible(self.width() >= 540)

    @property
    def active_phrase_pill(self) -> QtWidgets.QLabel:
        return self._active_phrase_pill

    def set_undo_state(self, can_undo: bool, can_redo: bool) -> None:
        self._undo_btn.setEnabled(bool(can_undo))
        self._redo_btn.setEnabled(bool(can_redo))

    def set_has_selected_clip(self, has_clip: bool) -> None:
        self._dup_clip_btn.setEnabled(bool(has_clip))
        self._del_clip_btn.setEnabled(bool(has_clip))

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

    def _on_timeline_scroll_metrics_changed(
        self, scroll_y: float, max_scroll_y: float, page_h: float
    ) -> None:
        max_int = max(0, round(max_scroll_y))
        show = max_int > 1
        with QtCore.QSignalBlocker(self._v_scrollbar):
            self._v_scrollbar.setVisible(show)
            self._v_scrollbar.setRange(0, max_int)
            self._v_scrollbar.setPageStep(max(24, round(page_h)))
            self._v_scrollbar.setValue(max(0, min(max_int, round(scroll_y))))

    def _on_scrollbar_value_changed(self, value: int) -> None:
        self._timeline.set_scroll_y(float(value))

    @property
    def vertical_scrollbar(self) -> QtWidgets.QScrollBar:
        return self._v_scrollbar

    @property
    def empty_state_overlay(self) -> EmptyWorkspaceOverlay:
        return self._empty_overlay

    @property
    def minimap_bar(self) -> TimelineMinimapBar:
        return self._minimap_bar

    @property
    def toast_overlay(self) -> StudioToastOverlay:
        return self._toast_overlay

    def sync_minimap(self) -> None:
        st = self._timeline.state
        vp = st.viewport
        content_end = 0.0
        for track in st.manifest.tracks:
            content_end = max(content_end, float(track.duration_frames))
        for clip in st.manifest.clips:
            end_f = float(ClipTimeMap.from_clip(clip).active_timeline_end_frame)
            content_end = max(content_end, end_f)
        overview_max = max(
            vp.end_frame,
            content_end if content_end > 0.0 else max(vp.visible_frames, 1.0),
            float(st.playhead_frame + 1),
        )
        ref_track = st.reference_track()
        ref_tid = ref_track.track_id if ref_track is not None else None
        ref_clip_off = st.reference_clip_offset_frames(ref_tid) if ref_tid is not None else 0
        self._minimap_bar.sync_state(
            st.manifest,
            max_timeline_frames=overview_max,
            visible_start_frame=vp.start_frame,
            visible_end_frame=vp.end_frame,
            playhead_frame=st.playhead_frame,
            loop_enabled=st.loop_enabled,
            loop_start_frame=st.loop_start_frame,
            loop_end_frame=st.loop_end_frame,
            ref_track_id=ref_tid,
            ref_clip_offset_frames=ref_clip_off,
        )

    def show_toast(
        self,
        message: str,
        *,
        severity: str = "info",
        duration_ms: int = 3200,
        action_label: str | None = None,
        action_callback: Callable[[], None] | None = None,
    ) -> None:
        self._toast_overlay.show_toast(
            message,
            severity=severity,
            duration_ms=duration_ms,
            action_label=action_label,
            action_callback=action_callback,
        )

    def set_empty_workspace(self, is_empty: bool) -> None:
        self._empty_overlay.setVisible(bool(is_empty))
        if is_empty:
            self._sync_empty_overlay_geometry()
            self._empty_overlay.raise_()

    def _sync_empty_overlay_geometry(self) -> None:
        rect = self._timeline.geometry()
        if rect.width() > 0 and rect.height() > 0:
            self._empty_overlay.setGeometry(rect)
        else:
            self._empty_overlay.setGeometry(self._canvas_host.rect())
        self._toast_overlay.reposition()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if watched is self._timeline and event.type() in (
            QtCore.QEvent.Type.Resize,
            QtCore.QEvent.Type.Move,
        ):
            self._sync_empty_overlay_geometry()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        w = self.width()
        self._snap_status_label.setVisible(w >= 580)
        if self._has_active_phrase:
            self._active_phrase_pill.setVisible(w >= 540)
        show_compact_extras = w >= 495
        self._dup_clip_btn.setVisible(show_compact_extras)
        self._del_clip_btn.setVisible(show_compact_extras)
        self._grid_lbl.setVisible(show_compact_extras)
        self._preset_lbl.setVisible(show_compact_extras)
        self._slip_lbl.setVisible(show_compact_extras)
        self._sync_empty_overlay_geometry()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._sync_empty_overlay_geometry()


# ---------------------------------------------------------------------------
# 7. Root PySide6 Main Window (`MashupMainWindow`)
# ---------------------------------------------------------------------------


class MashupMainWindow(QtWidgets.QMainWindow):
    """PySide6 dockable Mashup Studio shell integrating timeline, library, harmony, & mixer."""

    audio_import_finished = QtCore.Signal(object)  # list[StemClip]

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
        self._disposed = False
        app_inst = QtWidgets.QApplication.instance()
        if isinstance(app_inst, QtWidgets.QApplication):
            apply_studio_dark_palette(app_inst)
        self.setStyleSheet(STUDIO_DARK_QSS)
        self.resize(1440, 900)
        self.setMinimumSize(1024, 640)

        self._fast_path_clip_edit = False
        self._no_audio = bool(no_audio)
        self._directory_provider: DirectoryProvider = (
            PlatformDirectoryProvider() if directory_provider is None else directory_provider
        )
        self._manifest_store = AtomicProjectManifestStore()
        self._project_path: Path | None = project_path
        self._project_generation: int = 0
        self._is_dirty: bool = False
        self._suppress_dirty: bool = True
        self._auto_sync_bpm: bool = False
        self._focus_mode: bool = False
        self._pre_focus_dock_visibility: tuple[bool, bool] = (True, True)
        self._prompt_unsaved_changes: bool = True
        self._startup_notices: list[str] = []
        self._owned_mipmaps: list[MemoryMappedMipmap] = []
        self._bound_mipmaps: dict[tuple[str, StemKind], MemoryMappedMipmap] = {}
        self._temp_dirs: list[tempfile.TemporaryDirectory[str]] = []
        self._demo_temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._clip_audio_buffers: dict[str, NDArray[np.float32]] = {}
        self._track_stem_audio_buffers: dict[tuple[str, StemKind], NDArray[np.float32]] = {}
        self._track_source_paths: dict[str, Path] = {}
        self._active_import_handles: list[_ActiveBackgroundHandle] = []
        self._pending_loop_seek_target: int | None = None
        self._pending_loop_seek_end: int | None = None

        # Resource ownership tracking for deterministic teardown (graceful read-only fallback)
        if store is not None:
            self._store: TrackAnalysisStore | None = store
            self._owns_store = False
        else:
            try:
                self._store = TrackAnalysisStore(directory_provider=self._directory_provider)
                self._owns_store = True
            except (OSError, PermissionError, sqlite3.Error, MashupStudioError) as err:
                self._store = None
                self._owns_store = False
                self._startup_notices.append(
                    f"Track library running in memory-only mode (database unavailable: {err})."
                )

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
        self._synced_mixer_geometry: dict[str, tuple[int, int, int]] = {}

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
        self._timeline_filter.register_drop_widget(self._timeline_workspace.empty_state_overlay)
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

        # Lazily initialize owned real-time C++ mixer for interactive playback when audio exists
        if (
            self._mixer is None
            and not self._no_audio
            and self._selected_audio_device_index is not None
        ):
            with contextlib.suppress(MashupStudioError):
                self._mixer = MashupMixer(sample_rate_hz=initial_manifest.sample_rate_hz)
                self._owns_mixer = True

        # Full-width bottom DJ mixer console (matches Ableton Live / Logic / Rekordbox ergonomics)
        self.setCorner(
            QtCore.Qt.Corner.BottomLeftCorner, QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
        )
        self.setCorner(
            QtCore.Qt.Corner.BottomRightCorner, QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
        )
        self.addDockWidget(QtCore.Qt.DockWidgetArea.LeftDockWidgetArea, self._library_dock)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self._harmonic_dock)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self._transport_dock)
        self.resizeDocks(
            [self._library_dock, self._harmonic_dock],
            [336, 304],
            QtCore.Qt.Orientation.Horizontal,
        )
        self.resizeDocks(
            [self._transport_dock],
            [184],
            QtCore.Qt.Orientation.Vertical,
        )

        # Menus, Main Toolbar, & Structured Status Bar Telemetry
        self._build_menus_and_toolbar()
        self._status_progress_bar = QtWidgets.QProgressBar(self)
        self._status_progress_bar.setFixedWidth(140)
        self._status_progress_bar.setRange(0, 0)
        self._status_progress_bar.setTextVisible(False)
        self._status_progress_bar.setVisible(False)
        self._telemetry_loop_pill = QtWidgets.QLabel("LOOP", self)
        self._telemetry_loop_pill.setObjectName("TelemetryPill")
        self._telemetry_loop_pill.setProperty("active", True)
        self._telemetry_loop_pill.setVisible(False)
        self._telemetry_clips_pill = QtWidgets.QLabel("0 clips", self)
        self._telemetry_clips_pill.setObjectName("TelemetryPill")
        self._telemetry_audio_btn = QtWidgets.QPushButton("", self)
        self._telemetry_audio_btn.setObjectName("TelemetryButton")
        self._telemetry_audio_btn.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._telemetry_audio_btn.setToolTip("Active real-time audio output backend")
        self._telemetry_models_btn = QtWidgets.QPushButton("", self)
        self._telemetry_models_btn.setObjectName("TelemetryButton")
        self._telemetry_models_btn.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._telemetry_models_btn.setToolTip("Open Track-B SHA-256 Model Manager")
        self._telemetry_models_btn.clicked.connect(lambda: self.open_model_manager())
        self._telemetry_sr_pill = QtWidgets.QLabel(
            f"{initial_manifest.sample_rate_hz / 1000.0:.1f} kHz", self
        )
        self._telemetry_sr_pill.setObjectName("TelemetryPill")
        sb = self.statusBar()
        sb.addPermanentWidget(self._status_progress_bar)
        sb.addPermanentWidget(self._telemetry_loop_pill)
        sb.addPermanentWidget(self._telemetry_models_btn)
        sb.addPermanentWidget(self._telemetry_audio_btn)
        sb.addPermanentWidget(self._telemetry_clips_pill)
        sb.addPermanentWidget(self._telemetry_sr_pill)
        sb.showMessage("Mashup Studio ready (Licensing Track B).")

        # Wire all internal signals
        self._connect_signals()

        # Populate library from SQLite store (if present) and sync initial UI state
        if self._store is not None and not self._store.is_closed:
            self._library_dock.load_from_store(self._store)

        if initial_manifest.clips:
            first_clip_id = initial_manifest.clips[0].clip_id
            self._timeline_widget.controller.set_selected_clip(first_clip_id)
            self._bind_cached_mipmaps_for_manifest(initial_manifest)
        if project_path is not None and initial_manifest.tracks:
            missing_audio = self._rehydrate_manifest_audio(initial_manifest)
            if missing_audio:
                self._startup_notices.append(
                    f"Missing source audio for {len(missing_audio)} track(s): "
                    f"{', '.join(missing_audio[:3])} (use File \u2192 Relink Missing Audio...)."
                )

        self._refresh_all_views(initial_manifest)
        self._suppress_dirty = False
        self._is_dirty = False
        self._update_window_title()
        if self._startup_notices:
            self.statusBar().showMessage(" | ".join(self._startup_notices), 8000)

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
    def is_dirty(self) -> bool:
        return self._is_dirty

    @property
    def auto_sync_bpm(self) -> bool:
        return self._auto_sync_bpm

    def set_auto_sync_bpm(self, enabled: bool) -> None:
        self._auto_sync_bpm = bool(enabled)
        if hasattr(self, "_act_auto_sync_bpm"):
            self._act_auto_sync_bpm.blockSignals(True)
            self._act_auto_sync_bpm.setChecked(self._auto_sync_bpm)
            self._act_auto_sync_bpm.blockSignals(False)

    @property
    def export_action(self) -> QtGui.QAction:
        return self._act_export

    @property
    def separate_stems_action(self) -> QtGui.QAction:
        return self._act_separate_stems

    @property
    def status_progress_bar(self) -> QtWidgets.QProgressBar:
        return self._status_progress_bar

    def register_owned_mipmap(self, mipmap: MemoryMappedMipmap) -> None:
        """Register a ``MemoryMappedMipmap`` to be closed cleanly during :meth:`dispose`."""
        if mipmap not in self._owned_mipmaps:
            self._owned_mipmaps.append(mipmap)

    def _bind_owned_track_stem_mipmap(
        self,
        track_id: str,
        stem_kind: StemKind,
        mipmap: MemoryMappedMipmap,
    ) -> None:
        """Bind ``mipmap`` to ``(track_id, stem_kind)``, closing any superseded owned handle."""
        key = (track_id, stem_kind)
        prev = self._bound_mipmaps.get(key)
        self._bound_mipmaps[key] = mipmap
        self.register_owned_mipmap(mipmap)
        self._timeline_widget.bind_track_stem_mipmap(track_id, stem_kind, mipmap)
        if prev is not None and prev is not mipmap and prev not in self._bound_mipmaps.values():
            if prev in self._owned_mipmaps:
                self._owned_mipmaps.remove(prev)
            with contextlib.suppress(Exception):
                prev.close()

    def register_clip_audio(self, clip_id: str, audio: NDArray[np.float32]) -> None:
        """Attach a decoded/rendered audio buffer to ``clip_id`` for live playback & export."""
        buf = _to_stereo_export_f32(audio, label=clip_id)
        prev = self._clip_audio_buffers.get(clip_id)
        self._clip_audio_buffers[clip_id] = buf
        clip = self._timeline_widget.state.clip_by_id(clip_id)
        if clip is not None:
            if (
                prev is not None
                and prev is not buf
                and self._mixer is not None
                and not self._mixer.is_closed
                and clip_id in self._mixer.lane_ids
            ):
                with contextlib.suppress(KeyError, MashupStudioError):
                    self._mixer.remove_lane(clip_id)
                self._synced_mixer_stretch.pop(clip_id, None)
                self._synced_mixer_geometry.pop(clip_id, None)
            self._ensure_clip_in_mixer(clip, buf)

    def register_track_stem_audio(
        self,
        track_id: str,
        stem_kind: StemKind,
        audio: NDArray[np.float32],
    ) -> None:
        """Attach a stereo float32 audio buffer to ``(track_id, stem_kind)`` for live & export."""
        buf = _to_stereo_export_f32(audio, label=f"{track_id}:{stem_kind.value}")
        prev = self._track_stem_audio_buffers.get((track_id, stem_kind))
        self._track_stem_audio_buffers[(track_id, stem_kind)] = buf
        for clip in self._timeline_widget.manifest.clips:
            if clip.track_id == track_id and clip.stem_kind is stem_kind:
                if (
                    prev is not None
                    and prev is not buf
                    and self._mixer is not None
                    and not self._mixer.is_closed
                    and clip.clip_id in self._mixer.lane_ids
                ):
                    with contextlib.suppress(KeyError, MashupStudioError):
                        self._mixer.remove_lane(clip.clip_id)
                    self._synced_mixer_stretch.pop(clip.clip_id, None)
                    self._synced_mixer_geometry.pop(clip.clip_id, None)
                self._ensure_clip_in_mixer(clip, buf)

    def _ensure_clip_in_mixer(self, clip: StemClip, audio: NDArray[np.float32]) -> None:
        """Register ``clip`` as an active real-time mixer lane if not already attached."""
        mixer = self._mixer
        if mixer is None or mixer.is_closed:
            return
        if clip.clip_id in mixer.lane_ids:
            return
        try:
            mixer.add_clip(
                clip,
                audio,
                auto_vocal_hpf=False,
                auto_offline_render=not self._no_audio,
            )
            self._synced_mixer_stretch[clip.clip_id] = (clip.time_map, clip.pitch_shift)
            self._synced_mixer_geometry[clip.clip_id] = (
                clip.timeline_offset_frames,
                clip.source_in_frame,
                clip.source_out_frame,
            )
        except (AudioProcessingError, ContractValidationError) as err:
            self.statusBar().showMessage(
                f"Mixer lane unavailable for {clip.clip_id} "
                f"(max {mixer.max_lanes} real-time lanes): {err}",
                6000,
            )
        except KeyError:
            pass

    def _ensure_mixer_sample_rate(self, sample_rate_hz: int) -> None:
        """Recreate owned ``MashupMixer`` whenever project sample rate changes (44.1 <-> 48 kHz)."""
        mixer = self._mixer
        if mixer is None or mixer.is_closed:
            return
        if mixer.sample_rate_hz == sample_rate_hz:
            return
        if not self._owns_mixer:
            self.statusBar().showMessage(
                f"Warning: Project sample rate ({sample_rate_hz} Hz) differs from external mixer "
                f"({mixer.sample_rate_hz} Hz).",
                6000,
            )
            return
        if self._mixer_stream_active:
            with contextlib.suppress(Exception):
                mixer.stop_audio_stream()
            with contextlib.suppress(Exception):
                mixer.stop_feeder()
            self._mixer_stream_active = False
        with contextlib.suppress(Exception):
            mixer.close()
        self._synced_mixer_stretch.clear()
        self._synced_mixer_geometry.clear()
        try:
            self._mixer = MashupMixer(sample_rate_hz=sample_rate_hz)
        except MashupStudioError as err:
            self._mixer = None
            self._owns_mixer = False
            self.statusBar().showMessage(
                f"Failed to reinitialize real-time mixer at {sample_rate_hz} Hz: {err}", 5000
            )

    def _clear_mixer_lanes(self) -> None:
        mixer = self._mixer
        if mixer is None or mixer.is_closed:
            return
        for lid in list(mixer.lane_ids):
            with contextlib.suppress(MashupStudioError, KeyError):
                mixer.remove_lane(lid)
        self._synced_mixer_stretch.clear()
        self._synced_mixer_geometry.clear()

    def _release_project_mipmaps(self) -> None:
        """Detach timeline mipmap bindings and close previously owned ``.msmp`` handles."""
        with contextlib.suppress(Exception):
            self._timeline_widget.clear_mipmaps()
        self._bound_mipmaps.clear()
        for mm in self._owned_mipmaps:
            with contextlib.suppress(Exception):
                mm.close()
        self._owned_mipmaps.clear()

    def _try_bind_cached_mipmap(
        self,
        track: SourceTrackRef,
        stem_kind: StemKind,
    ) -> MemoryMappedMipmap | None:
        """Open and bind a sample-rate-validated ``.msmp`` pyramid via ``MipmapCacheStore``."""
        try:
            cache_dir = self._directory_provider.resolve().mipmaps_cache_dir
        except (OSError, MashupStudioError):
            return None
        store = MipmapCacheStore(mipmaps_dir=cache_dir)
        keys = (
            MipmapCacheKey(
                source_digest=track.audio_sha256,
                stem_kind=stem_kind,
                sample_rate_hz=track.sample_rate_hz,
                dtype=MipmapDType.FLOAT32,
            ),
            MipmapCacheKey(
                source_digest=track.audio_sha256,
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=track.sample_rate_hz,
                dtype=MipmapDType.FLOAT32,
            ),
        )
        for key in keys:
            if not store.contains(key):
                continue
            try:
                mm = store.open(key)
            except (MashupStudioError, OSError):
                continue
            self._bind_owned_track_stem_mipmap(track.track_id, stem_kind, mm)
            return mm
        return None

    def _bind_cached_mipmaps_for_manifest(self, manifest: MashupProjectManifest) -> int:
        """Re-attach any on-disk cached RGB mipmaps matching clips in ``manifest``."""
        tracks_by_id = {t.track_id: t for t in manifest.tracks}
        seen: set[tuple[str, StemKind]] = set()
        bound = 0
        for clip in manifest.clips:
            key = (clip.track_id, clip.stem_kind)
            if key in seen:
                continue
            seen.add(key)
            track = tracks_by_id.get(clip.track_id)
            if (
                track is not None
                and self._try_bind_cached_mipmap(track, clip.stem_kind) is not None
            ):
                bound += 1
        return bound

    def load_demo_showcase(self, cache_dir: Path) -> DemoShowcaseWorkspace:
        """Populate this window with the Track-B demo showcase (mipmaps + export audio)."""
        workspace = build_demo_showcase_workspace(cache_dir)
        self._project_generation += 1
        self._suppress_dirty = True
        try:
            self.stop_playback()
            self._transport_dock.finish_active_slider_transactions()
            self._timeline_widget.set_loop_region(0, 0, enabled=False)
            self._timeline_workspace.toast_overlay.dismiss()
            self._pending_loop_seek_target = None
            self._pending_loop_seek_end = None
            self._clear_mixer_lanes()
            self._ensure_mixer_sample_rate(workspace.manifest.sample_rate_hz)
            self._release_project_mipmaps()
            self._project_path = None
            self._clip_audio_buffers.clear()
            self._track_stem_audio_buffers.clear()
            self._track_source_paths.clear()
            self._timeline_widget.set_manifest(
                workspace.manifest, reset_undo=True, record_undo=False
            )
            self._library_dock.set_records(workspace.records)
            for (tid, stem_kind), mm in workspace.mipmaps.items():
                self._bind_owned_track_stem_mipmap(tid, stem_kind, mm)
            for (tid, stem_kind), audio in workspace.audio_buffers.items():
                self.register_track_stem_audio(tid, stem_kind, audio)
            self._timeline_widget.set_track_lane_mode(
                "track-inst", LaneDisplayMode.EXPANDED_STACKED, record_undo=False
            )
            self._timeline_widget.controller.set_selected_clip("clip-vox-lead")
            self._timeline_widget.clip_selected.emit("clip-vox-lead")
            self._timeline_widget.zoom_to_fit()
            self._refresh_all_views(workspace.manifest)
        finally:
            self._suppress_dirty = False
        self._is_dirty = False
        self._update_window_title()
        self.statusBar().showMessage(
            "Loaded Midnight Neon Club Mashup demo showcase (4 stems + RGB mipmaps).", 4000
        )
        return workspace

    def load_demo_showcase_interactive(self) -> DemoShowcaseWorkspace:
        """Load the built-in Track-B multi-stem demo, cleaning up any prior demo temp dir."""
        prev_demo_tmp = self._demo_temp_dir
        new_tmp = tempfile.TemporaryDirectory(prefix="mashup_demo_ui_")
        self._demo_temp_dir = new_tmp
        try:
            workspace = self.load_demo_showcase(Path(new_tmp.name) / "mipmaps")
        except Exception:
            self._demo_temp_dir = prev_demo_tmp
            with contextlib.suppress(Exception):
                new_tmp.cleanup()
            raise
        if prev_demo_tmp is not None:
            with contextlib.suppress(Exception):
                prev_demo_tmp.cleanup()
        return workspace

    def _lookup_source_audio_for_clip(
        self,
        clip: StemClip,
        manifest: MashupProjectManifest | None = None,
    ) -> NDArray[np.float32] | None:
        """Resolve registered stereo source audio for ``clip`` (direct, track/stem, or sibling)."""
        direct = self._clip_audio_buffers.get(clip.clip_id)
        if direct is not None:
            return direct
        by_stem = self._track_stem_audio_buffers.get((clip.track_id, clip.stem_kind))
        if by_stem is not None:
            return by_stem
        active_manifest = self._timeline_widget.manifest if manifest is None else manifest
        for sibling in active_manifest.clips:
            if (
                sibling.clip_id != clip.clip_id
                and sibling.track_id == clip.track_id
                and sibling.stem_kind is clip.stem_kind
            ):
                sib_buf = self._clip_audio_buffers.get(sibling.clip_id)
                if sib_buf is not None:
                    return sib_buf
        return None

    def _resolve_clip_audio_slice(
        self,
        clip: StemClip,
        manifest: MashupProjectManifest | None = None,
    ) -> tuple[NDArray[np.float32], bool] | None:
        """Resolve ``(stereo_f32_slice, already_stretched)`` from mixer or registered buffers."""
        active_manifest = self._timeline_widget.manifest if manifest is None else manifest
        has_tempo_auto = bool(active_manifest.tempo_automation)
        if not has_tempo_auto and self._mixer is not None and not self._mixer.is_closed:
            matched = self._mixer.get_lane_audio_slice_for_clip(clip)
            if matched is not None and matched[0].shape[0] > 0:
                return matched

        raw_buf = self._lookup_source_audio_for_clip(clip, manifest)
        if raw_buf is None:
            if self._mixer is not None and not self._mixer.is_closed:
                mixer_raw = self._mixer.get_lane_source_slice(
                    clip.clip_id,
                    source_in_frame=clip.source_in_frame,
                    source_out_frame=clip.source_out_frame,
                )
                if mixer_raw is not None and mixer_raw.shape[0] > 0:
                    return (mixer_raw, False)
            return None

        in_frame = max(0, min(int(clip.source_in_frame), int(raw_buf.shape[0])))
        out_frame = max(in_frame, min(int(clip.source_out_frame), int(raw_buf.shape[0])))
        if out_frame <= in_frame:
            return None
        return (np.ascontiguousarray(raw_buf[in_frame:out_frame], dtype=np.float32), False)

    @staticmethod
    def _render_snapshot_for_export(
        active_manifest: MashupProjectManifest,
        resolved_slices: Mapping[str, tuple[NDArray[np.float32], bool]],
    ) -> tuple[NDArray[np.float32], dict[StemKind, NDArray[np.float32]]]:
        """Pure thread-safe two-pass offline bounce (vocal sidechain + automation + stereo mix)."""
        if not active_manifest.clips:
            raise AudioProcessingError("No audio clips loaded on the timeline to export.")

        tracks_by_id = {t.track_id: t for t in active_manifest.tracks}
        any_solo = any(clip.solo for clip in active_manifest.clips)
        loaded_count = 0
        audible_vocal_inputs: list[tuple[StemClip, NDArray[np.float32], bool]] = []
        audible_non_vocal_inputs: list[tuple[StemClip, NDArray[np.float32], bool]] = []

        for clip in active_manifest.clips:
            resolved = resolved_slices.get(clip.clip_id)
            if resolved is None:
                continue
            loaded_count += 1
            is_audible = (not clip.muted) and (not any_solo or clip.solo)
            if not is_audible:
                continue
            raw_slice, from_mixer = resolved
            if clip.stem_kind in VOCAL_SIDECHAIN_KINDS:
                audible_vocal_inputs.append((clip, raw_slice, from_mixer))
            else:
                audible_non_vocal_inputs.append((clip, raw_slice, from_mixer))

        if loaded_count == 0:
            raise AudioProcessingError("No audio clips loaded on the timeline to export.")
        if not audible_vocal_inputs and not audible_non_vocal_inputs:
            raise AudioProcessingError(
                "All loaded timeline clips are muted; unmute at least one clip to export."
            )

        def _clip_source_bpm(clip: StemClip) -> float:
            trk = tracks_by_id.get(clip.track_id)
            if trk is not None and trk.beat_grid is not None:
                return float(trk.beat_grid.nominal_bpm)
            return float(active_manifest.master_bpm)

        # Pass 1: Process audible vocal sidechain clips first to build real vocal sidechain bus
        rendered_vocals: list[tuple[StemClip, NDArray[np.float32]]] = []
        for clip, raw_slice, from_mixer in audible_vocal_inputs:
            processed = _apply_offline_clip_dsp(
                raw_slice,
                clip,
                active_manifest.sample_rate_hz,
                already_stretched=from_mixer,
                vocal_sidechain_audio=None,
                master_bpm=active_manifest.master_bpm,
                tempo_automation=active_manifest.tempo_automation,
                source_bpm=_clip_source_bpm(clip),
            )
            rendered_vocals.append((clip, processed))

        # Build time-aligned vocal sidechain bus (post-fader, matching C++ _rt_audio.cpp Pass 1)
        vocal_end_frames = max(
            (int(c.timeline_offset_frames) + int(b.shape[0]) for c, b in rendered_vocals),
            default=0,
        )
        vocal_bus_acc = (
            np.zeros((vocal_end_frames, 2), dtype=np.float64)
            if vocal_end_frames > 0
            else np.zeros((0, 2), dtype=np.float64)
        )
        for clip, buf in rendered_vocals:
            start = max(0, int(clip.timeline_offset_frames))
            end = start + int(buf.shape[0])
            linear_gain = _db_to_linear_gain(float(clip.gain_db))
            vocal_bus_acc[start:end] += buf.astype(np.float64) * linear_gain

        # Pass 2: Process non-vocal clips passing the aligned vocal sidechain slice so
        # VocalPocketCarveEQ dynamically ducks ONLY when vocals are present (0 dB when silent).
        rendered_non_vocals: list[tuple[StemClip, NDArray[np.float32]]] = []
        for clip, raw_slice, from_mixer in audible_non_vocal_inputs:
            start = max(0, int(clip.timeline_offset_frames))
            # Estimate stretched length for sidechain slicing (or pass full tail from start)
            sc_slice = (
                vocal_bus_acc[start:]
                if start < vocal_bus_acc.shape[0]
                else np.zeros((0, 2), dtype=np.float64)
            )
            processed = _apply_offline_clip_dsp(
                raw_slice,
                clip,
                active_manifest.sample_rate_hz,
                already_stretched=from_mixer,
                vocal_sidechain_audio=sc_slice,
                master_bpm=active_manifest.master_bpm,
                tempo_automation=active_manifest.tempo_automation,
                source_bpm=_clip_source_bpm(clip),
            )
            rendered_non_vocals.append((clip, processed))

        all_audible = [*rendered_vocals, *rendered_non_vocals]
        total_frames = max(
            int(clip.timeline_offset_frames) + int(buf.shape[0]) for clip, buf in all_audible
        )
        master_acc = np.zeros((total_frames, 2), dtype=np.float64)
        stem_accs: dict[StemKind, NDArray[np.float64]] = {
            StemKind.DRUMS: np.zeros((total_frames, 2), dtype=np.float64),
            StemKind.BASS: np.zeros((total_frames, 2), dtype=np.float64),
            StemKind.OTHER: np.zeros((total_frames, 2), dtype=np.float64),
            StemKind.VOCALS: np.zeros((total_frames, 2), dtype=np.float64),
        }

        for clip, buf in all_audible:
            start = max(0, int(clip.timeline_offset_frames))
            end = start + int(buf.shape[0])
            linear_gain = _db_to_linear_gain(float(clip.gain_db))
            scaled = buf.astype(np.float64) * linear_gain
            master_acc[start:end] += scaled
            stem_accs[_ni_stem_group_for_kind(clip.stem_kind)][start:end] += scaled

        # NOTE: manifest.mono_club_check is strictly a live monitoring check and MUST NEVER
        # destructively collapse the exported stereo master mix to mono!
        master_f32 = np.ascontiguousarray(master_acc, dtype=np.float32)
        stems_f32: dict[StemKind, NDArray[np.float32]] = {
            group: np.ascontiguousarray(acc, dtype=np.float32) for group, acc in stem_accs.items()
        }
        return master_f32, stems_f32

    def _snapshot_export_inputs(
        self,
        manifest: MashupProjectManifest,
    ) -> Callable[[], tuple[NDArray[np.float32], dict[StemKind, NDArray[np.float32]]]]:
        """Capture immutable clip audio copies on the GUI thread for thread-safe export."""
        resolved_slices: dict[str, tuple[NDArray[np.float32], bool]] = {}
        for clip in manifest.clips:
            resolved = self._resolve_clip_audio_slice(clip, manifest)
            if resolved is not None:
                arr, from_mixer = resolved
                resolved_slices[clip.clip_id] = (arr.copy(), bool(from_mixer))
        return lambda: self._render_snapshot_for_export(manifest, resolved_slices)

    def render_project_for_export(
        self,
        manifest: MashupProjectManifest | None = None,
    ) -> tuple[NDArray[np.float32], dict[StemKind, NDArray[np.float32]]]:
        """Offline-bounce active timeline clips into stereo master and 4 NI stem groups."""
        active_manifest = self._timeline_widget.manifest if manifest is None else manifest
        return self._snapshot_export_inputs(active_manifest)()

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
        self._act_new = QtGui.QAction(_make_studio_icon("new"), "&New Project", self)
        self._act_new.setShortcut(QtGui.QKeySequence.StandardKey.New)
        self._act_new.triggered.connect(lambda: self._interactive_new_project())
        file_menu.addAction(self._act_new)

        self._act_open = QtGui.QAction(_make_studio_icon("open"), "&Open .mashup...", self)
        self._act_open.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        self._act_open.triggered.connect(lambda: self.open_project_dialog())
        file_menu.addAction(self._act_open)

        self._act_relink_audio = QtGui.QAction("&Relink Missing Audio...", self)
        self._act_relink_audio.setToolTip(
            "Locate moved or missing source audio files for tracks in this project"
        )
        self._act_relink_audio.triggered.connect(lambda: self.relink_missing_audio_dialog())
        file_menu.addAction(self._act_relink_audio)

        self._act_import_audio = QtGui.QAction(
            _make_studio_icon("import", color="#7DD3FC"), "&Import Audio...", self
        )
        self._act_import_audio.setShortcut(QtGui.QKeySequence("Ctrl+I"))
        self._act_import_audio.setToolTip(
            "Decode, analyze BPM/Key/LUFS, build RGB mipmap, and add audio file (Ctrl+I)"
        )
        self._act_import_audio.triggered.connect(lambda: self.import_audio_dialog())
        file_menu.addAction(self._act_import_audio)

        self._act_load_demo = QtGui.QAction(
            _make_studio_icon("demo", color="#34D399"), "Load &Demo Mashup", self
        )
        self._act_load_demo.setToolTip("Load the Track-B multi-stem DJ mashup showcase")
        self._act_load_demo.triggered.connect(lambda: self.load_demo_showcase_interactive())
        file_menu.addAction(self._act_load_demo)

        file_menu.addSeparator()
        self._act_save = QtGui.QAction(_make_studio_icon("save"), "&Save", self)
        self._act_save.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        self._act_save.triggered.connect(lambda: self.save_project())
        file_menu.addAction(self._act_save)

        self._act_save_as = QtGui.QAction("Save &As...", self)
        self._act_save_as.setShortcut(QtGui.QKeySequence("Ctrl+Shift+S"))
        self._act_save_as.triggered.connect(lambda: self.save_project_as_dialog())
        file_menu.addAction(self._act_save_as)

        file_menu.addSeparator()
        self._act_export = QtGui.QAction(
            _make_studio_icon("export", color="#E0F2FE"), "&Export Mashup...", self
        )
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
        self._act_undo = QtGui.QAction(_make_studio_icon("undo"), "&Undo", self)
        self._act_undo.setShortcut(QtGui.QKeySequence.StandardKey.Undo)
        self._act_undo.triggered.connect(self._on_undo_triggered)
        edit_menu.addAction(self._act_undo)

        self._act_redo = QtGui.QAction(_make_studio_icon("redo"), "&Redo", self)
        self._act_redo.setShortcut(QtGui.QKeySequence.StandardKey.Redo)
        self._act_redo.triggered.connect(self._on_redo_triggered)
        edit_menu.addAction(self._act_redo)

        edit_menu.addSeparator()
        self._act_dup_clip = QtGui.QAction(
            _make_studio_icon("duplicate"), "&Duplicate Selected Clip", self
        )
        self._act_dup_clip.setShortcut(QtGui.QKeySequence("Ctrl+D"))
        self._act_dup_clip.triggered.connect(
            lambda: self._timeline_widget.duplicate_selected_clip()
        )
        edit_menu.addAction(self._act_dup_clip)

        self._act_remove_clip = QtGui.QAction(
            _make_studio_icon("trash"), "&Remove Selected Clip", self
        )
        self._act_remove_clip.triggered.connect(
            lambda: self._timeline_widget.remove_selected_clip()
        )
        edit_menu.addAction(self._act_remove_clip)

        # View Menu
        view_menu = menu_bar.addMenu("&View")
        view_menu.addAction(self._library_dock.toggleViewAction())
        view_menu.addAction(self._harmonic_dock.toggleViewAction())
        view_menu.addAction(self._transport_dock.toggleViewAction())
        view_menu.addSeparator()

        self._act_focus_mode = QtGui.QAction("Timeline &Focus Mode", self)
        self._act_focus_mode.setCheckable(True)
        self._act_focus_mode.setToolTip(
            "Hide Track Library & Harmonic docks for panoramic waveform editing (Tab)"
        )
        self._act_focus_mode.triggered.connect(lambda checked: self.set_focus_mode(bool(checked)))
        view_menu.addAction(self._act_focus_mode)

        act_reset_layout = QtGui.QAction("Reset Studio &Layout", self)
        act_reset_layout.triggered.connect(self.reset_studio_layout)
        view_menu.addAction(act_reset_layout)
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
        self._act_command_palette = QtGui.QAction("&Command Palette...", self)
        self._act_command_palette.setShortcuts(
            [QtGui.QKeySequence("Ctrl+K"), QtGui.QKeySequence("Ctrl+Shift+P")]
        )
        self._act_command_palette.setToolTip(
            "Open keyboard-first fuzzy Studio Command Palette (Ctrl+K)"
        )
        self._act_command_palette.triggered.connect(lambda: self.open_command_palette())
        tools_menu.addAction(self._act_command_palette)
        tools_menu.addSeparator()
        self._act_analyze_track = QtGui.QAction("&Analyze Selected Track (BPM / Key / LUFS)", self)
        self._act_analyze_track.triggered.connect(lambda: self.analyze_active_track_async())
        tools_menu.addAction(self._act_analyze_track)

        self._act_sync_bpm = QtGui.QAction("Sync Clips to &Master BPM", self)
        self._act_sync_bpm.setToolTip(
            "Warp all BPM-analyzed clips on the timeline to lock onto the Master BPM"
        )
        self._act_sync_bpm.triggered.connect(lambda: self.sync_clips_to_master_bpm())
        tools_menu.addAction(self._act_sync_bpm)

        self._act_auto_sync_bpm = QtGui.QAction("Auto-Sync Clips on Master BPM Change", self)
        self._act_auto_sync_bpm.setCheckable(True)
        self._act_auto_sync_bpm.setChecked(False)
        self._act_auto_sync_bpm.toggled.connect(self.set_auto_sync_bpm)
        tools_menu.addAction(self._act_auto_sync_bpm)

        self._act_cue_markers = QtGui.QAction("&Cue Markers && Hot Cues...", self)
        self._act_cue_markers.setToolTip("Add, edit, or delete CueMarkers for Rekordbox XML export")
        self._act_cue_markers.triggered.connect(lambda: self.open_cue_markers_dialog())
        tools_menu.addAction(self._act_cue_markers)

        tools_menu.addSeparator()
        self._act_separate_stems = QtGui.QAction(
            _make_studio_icon("stems"), "Separate S&tems...", self
        )
        self._act_separate_stems.setShortcut(QtGui.QKeySequence("Ctrl+Shift+T"))
        self._act_separate_stems.setToolTip(
            "Isolate vocals, drums, bass, & other stems via Track-B ONNX worker (Ctrl+Shift+T)"
        )
        self._act_separate_stems.triggered.connect(lambda: self.open_stem_separation_dialog())
        tools_menu.addAction(self._act_separate_stems)

        self._act_model_manager = QtGui.QAction(
            _make_studio_icon("models"), "&Model Manager...", self
        )
        self._act_model_manager.triggered.connect(lambda: self.open_model_manager())
        tools_menu.addAction(self._act_model_manager)

        tools_menu.addSeparator()
        self._act_shortcuts = QtGui.QAction(
            _make_studio_icon("help"), "&Keyboard Shortcuts && Controls...", self
        )
        self._act_shortcuts.setShortcut(QtGui.QKeySequence("F1"))
        self._act_shortcuts.triggered.connect(lambda: self.open_shortcuts_dialog())
        tools_menu.addAction(self._act_shortcuts)

        # Top Main Studio Toolbar with Brand Emblem & Clean Visual Hierarchy
        main_tb = self.addToolBar("Studio Tools")
        main_tb.setObjectName("MainStudioToolbar")
        main_tb.setMovable(False)
        main_tb.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        main_tb.setIconSize(QtCore.QSize(14, 14))

        brand_badge = QtWidgets.QFrame(main_tb)
        brand_badge.setObjectName("BrandBadge")
        bb_lay = QtWidgets.QHBoxLayout(brand_badge)
        bb_lay.setContentsMargins(4, 2, 4, 2)
        bb_lay.setSpacing(4)
        brand_icon = QtWidgets.QLabel(brand_badge)
        brand_icon.setPixmap(_make_studio_icon("brand", size=15).pixmap(15, 15))
        bb_lay.addWidget(brand_icon)
        brand_title = QtWidgets.QLabel("MASHUP STUDIO", brand_badge)
        brand_title.setObjectName("BrandTitle")
        bb_lay.addWidget(brand_title)
        track_b_pill = QtWidgets.QLabel("TRACK B", brand_badge)
        track_b_pill.setObjectName("TrackBPill")
        bb_lay.addWidget(track_b_pill)
        main_tb.addWidget(brand_badge)
        main_tb.addSeparator()

        self._act_new.setIconText("New")
        self._act_open.setIconText("Open")
        self._act_import_audio.setIconText("Import")
        self._act_save.setIconText("Save")
        self._act_separate_stems.setIconText("Stems")
        self._act_export.setIconText("Export")
        self._act_model_manager.setIconText("Models")
        self._act_load_demo.setIconText("Demo")
        self._act_command_palette.setIconText("Ctrl+K")
        self._act_shortcuts.setIconText("Keys")

        main_tb.addAction(self._act_new)
        main_tb.addAction(self._act_open)
        main_tb.addAction(self._act_import_audio)
        main_tb.addAction(self._act_save)
        main_tb.addAction(self._act_separate_stems)
        stems_btn_w = main_tb.widgetForAction(self._act_separate_stems)
        if stems_btn_w is not None:
            stems_btn_w.setObjectName("StemsToolButton")
        main_tb.addAction(self._act_export)
        export_btn_w = main_tb.widgetForAction(self._act_export)
        if export_btn_w is not None:
            export_btn_w.setObjectName("ExportToolButton")
        main_tb.addAction(self._act_model_manager)
        main_tb.addAction(self._act_load_demo)

        spacer = QtWidgets.QWidget(main_tb)
        spacer.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        main_tb.addWidget(spacer)
        main_tb.addAction(self._act_command_palette)
        cmd_btn_w = main_tb.widgetForAction(self._act_command_palette)
        if cmd_btn_w is not None:
            cmd_btn_w.setObjectName("CommandPaletteButton")
        main_tb.addAction(self._act_shortcuts)

    # -- Signal Wiring --

    def _connect_signals(self) -> None:
        tw = self._timeline_widget
        tw.manifest_changed.connect(self._on_timeline_manifest_changed)
        tw.clip_selected.connect(self._on_clip_selected)
        tw.clip_removed.connect(self._on_clip_removed)
        tw.isolator_changed.connect(self._on_timeline_isolator_changed)
        tw.lane_mode_changed.connect(self._on_timeline_lane_mode_changed)
        tw.playhead_scrubbed.connect(self._on_playhead_scrubbed)
        tw.undo_state_changed.connect(self._on_undo_state_changed)
        tw.context_menu_requested.connect(self._on_timeline_context_menu)
        tw.loop_region_changed.connect(self._on_loop_region_changed)
        tw.phrase_loop_requested.connect(self._on_phrase_loop_requested)
        tw.lane_clips_mix_toggle_requested.connect(self._on_lane_clips_mix_toggle_requested)
        tw.drag_finished.connect(self._on_timeline_drag_finished)

        # Timeline drop + Space pan/play + Tab focus-mode arbitration
        self._timeline_filter.library_drop_received.connect(self._on_library_tracks_dropped)
        self._timeline_filter.file_drop_received.connect(self._on_os_files_dropped)
        self._timeline_filter.space_play_pause_triggered.connect(self.toggle_play_pause)
        self._timeline_filter.tab_focus_mode_triggered.connect(self.toggle_focus_mode)

        # Timeline workspace toolbar & empty-workspace onboarding overlay
        ws = self._timeline_workspace
        ws.grid_multiplier_requested.connect(self.apply_beatgrid_multiplier)
        ws.bpm_preset_requested.connect(self.apply_bpm_range_preset)
        ws.beatgrid_slip_requested.connect(self.nudge_beatgrid_slip_ms)
        ws.beatgrid_slip_reset_requested.connect(self.reset_beatgrid_slip)
        ws.lane_mode_requested.connect(self.set_active_lane_mode)
        ws.empty_state_overlay.import_audio_requested.connect(self.import_audio_dialog)
        ws.empty_state_overlay.load_demo_requested.connect(self.load_demo_showcase_interactive)
        ws.empty_state_overlay.open_project_requested.connect(self.open_project_dialog)

        # Library dock
        self._library_dock.track_add_requested.connect(self._on_library_track_add)
        self._library_dock.import_audio_requested.connect(self.import_audio_dialog)
        self._library_dock.master_key_selected.connect(self.set_master_key)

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
        hb.master_key_selected.connect(self.set_master_key)

        # Transport & Isolator dock
        td = self._transport_dock
        td.play_pause_toggled.connect(self.toggle_play_pause)
        td.stop_requested.connect(self.stop_playback)
        td.rtz_requested.connect(self.return_to_zero)
        td.loop_toggled.connect(self.set_loop_enabled)
        td.master_bpm_changed.connect(self.set_master_bpm)
        td.sync_bpm_requested.connect(self.sync_clips_to_master_bpm)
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
        td.eq_preset_requested.connect(self.apply_eq_preset)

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
        dirty_prefix = "*" if self._is_dirty else ""
        suffix = f" — {self._project_path.name}" if self._project_path is not None else ""
        self.setWindowTitle(f"Mashup Studio — {dirty_prefix}{m.title}{suffix}")

    def _mark_dirty(self) -> None:
        if self._suppress_dirty or self._is_dirty:
            return
        self._is_dirty = True
        self._update_window_title()

    def _confirm_discard_unsaved_changes(self, action_label: str) -> bool:
        """Prompt user before discarding unsaved edits (no-op in headless/non-visible tests)."""
        if not self._is_dirty or not self._prompt_unsaved_changes or not self.isVisible():
            return True
        if os.environ.get("QT_QPA_PLATFORM", "").lower() in {"offscreen", "minimal"}:
            return True
        choice = QtWidgets.QMessageBox.question(
            self,
            "Unsaved Changes",
            f"Save changes to '{self._timeline_widget.manifest.title}' before {action_label}?",
            QtWidgets.QMessageBox.StandardButton.Save
            | QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Save,
        )
        if choice == QtWidgets.QMessageBox.StandardButton.Cancel:
            return False
        if choice == QtWidgets.QMessageBox.StandardButton.Save:
            return self.save_project()
        return True

    def _interactive_new_project(self) -> None:
        if not self._confirm_discard_unsaved_changes("starting a new project"):
            return
        self.new_project()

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

        active_phrase: PhraseLabel | None = None
        if ref_track is not None and ref_track.phrases:
            ref_shift = state.reference_clip_offset_frames(ref_track.track_id) + (
                ref_track.beat_grid.slip_offset_frames if ref_track.beat_grid is not None else 0
            )
            ph_frame = state.playhead_frame
            for phrase in ref_track.phrases:
                if phrase.start_frame + ref_shift <= ph_frame < phrase.end_frame + ref_shift:
                    active_phrase = phrase.label
                    break
        self._timeline_workspace.set_active_phrase(active_phrase)
        self._timeline_workspace.sync_minimap()

    def _refresh_status_telemetry(self, manifest: MashupProjectManifest) -> None:
        state = self._timeline_widget.state
        n_clips = len(manifest.clips)
        n_cues = len(manifest.cue_markers)
        clip_txt = f"{n_clips} clip{'s' if n_clips != 1 else ''}"
        if n_cues > 0:
            clip_txt = f"{clip_txt} \u00b7 {n_cues} cue{'s' if n_cues != 1 else ''}"
        self._telemetry_clips_pill.setText(clip_txt)
        self._telemetry_sr_pill.setText(f"{manifest.sample_rate_hz / 1000.0:.1f} kHz")
        self._telemetry_loop_pill.setVisible(
            state.loop_enabled and state.loop_end_frame > state.loop_start_frame
        )

        # Studio AI Models & Audio Backend live readiness telemetry
        installed_models = sum(
            1
            for entry in self._model_manager.list_models()
            if self._model_manager.is_installed(entry.model_id)
        )
        self._telemetry_models_btn.setText(
            f"\u25cf {installed_models} AI Models" if installed_models > 0 else "\u25cb 0 AI Models"
        )
        self._telemetry_models_btn.setProperty("ready", installed_models > 0)
        mst = self._telemetry_models_btn.style()
        if mst is not None:
            mst.unpolish(self._telemetry_models_btn)
            mst.polish(self._telemetry_models_btn)

        audio_ready = (not self._no_audio) and (self._selected_audio_device_index is not None)
        dev_txt = self._transport_dock.audio_device_combo.currentText()
        if not audio_ready:
            audio_short = "Headless"
        elif "PulseAudio" in dev_txt or "PipeWire" in dev_txt:
            audio_short = "PulseAudio"
        else:
            audio_short = "Audio Out"
        self._telemetry_audio_btn.setText(
            f"\u25cf {audio_short}" if audio_ready else f"\u25cb {audio_short}"
        )
        self._telemetry_audio_btn.setProperty("ready", audio_ready)
        ast = self._telemetry_audio_btn.style()
        if ast is not None:
            ast.unpolish(self._telemetry_audio_btn)
            ast.polish(self._telemetry_audio_btn)

        self._timeline_workspace.empty_state_overlay.set_readiness_status(
            installed_models=installed_models,
            audio_label=f"{audio_short} Ready" if audio_ready else "Headless Preview",
            audio_ready=audio_ready,
        )

    def _refresh_all_views(self, manifest: MashupProjectManifest) -> None:
        state = self._timeline_widget.state
        selected_clip = (
            state.clip_by_id(state.selected_clip_id) if state.selected_clip_id is not None else None
        )
        self._transport_dock.sync_master_state(manifest)
        self._transport_dock.set_loop_enabled(state.loop_enabled)
        self._transport_dock.set_selected_clip(selected_clip)
        self._timeline_workspace.set_has_selected_clip(selected_clip is not None)
        self._timeline_workspace.set_empty_workspace(not manifest.tracks and not manifest.clips)
        self._library_dock.set_master_key(manifest.master_key)
        self._library_dock.set_master_bpm(manifest.master_bpm)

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
        self._refresh_status_telemetry(manifest)
        self._sync_mixer_from_manifest(manifest)
        self._update_window_title()

    def _sync_mixer_from_manifest(self, manifest: MashupProjectManifest) -> None:
        """Sync Mono Club Check, lane geometry/offset, DSP, and stretch to ``MashupMixer``."""
        mixer = self._mixer
        if mixer is None or mixer.is_closed:
            return
        with contextlib.suppress(MashupStudioError):
            mixer.set_mono_club_check(manifest.mono_club_check)

        active_ids: set[str] = {clip.clip_id for clip in manifest.clips}

        # Prune mixer lanes & sync tracking for clips removed via Delete or Undo
        stale_ids = (
            set(self._synced_mixer_stretch) | set(self._synced_mixer_geometry) | set(mixer.lane_ids)
        ) - active_ids
        for stale_id in stale_ids:
            with contextlib.suppress(KeyError, MashupStudioError):
                mixer.remove_lane(stale_id)
            self._synced_mixer_stretch.pop(stale_id, None)
            self._synced_mixer_geometry.pop(stale_id, None)

        existing_lanes = set(mixer.lane_ids)
        is_trim_dragging = self._timeline_widget.state.interaction_mode in (
            TimelineInteractionMode.DRAGGING_CLIP_IN,
            TimelineInteractionMode.DRAGGING_CLIP_OUT,
        )
        tracks_by_id = {t.track_id: t for t in manifest.tracks}
        for clip in manifest.clips:
            geom_sig = (clip.timeline_offset_frames, clip.source_in_frame, clip.source_out_frame)
            prev_geom = self._synced_mixer_geometry.get(clip.clip_id)

            if clip.clip_id not in existing_lanes:
                src_buf = self._lookup_source_audio_for_clip(clip, manifest)
                if src_buf is not None:
                    self._ensure_clip_in_mixer(clip, src_buf)
                    existing_lanes = set(mixer.lane_ids)
            elif prev_geom is not None and prev_geom != geom_sig:
                if prev_geom[1] != geom_sig[1] or prev_geom[2] != geom_sig[2]:
                    # Source trim changed: defer expensive lane rebuild while interactively dragging
                    if not is_trim_dragging:
                        src_buf = self._lookup_source_audio_for_clip(clip, manifest)
                        if src_buf is None:
                            trk = tracks_by_id.get(clip.track_id)
                            full_end = max(
                                clip.source_out_frame,
                                prev_geom[2],
                                trk.duration_frames if trk is not None else 0,
                            )
                            src_buf = mixer.get_lane_source_slice(
                                clip.clip_id,
                                source_in_frame=0,
                                source_out_frame=full_end,
                            )
                        if src_buf is not None:
                            with contextlib.suppress(KeyError, MashupStudioError):
                                mixer.remove_lane(clip.clip_id)
                            self._synced_mixer_stretch.pop(clip.clip_id, None)
                            self._synced_mixer_geometry.pop(clip.clip_id, None)
                            self._ensure_clip_in_mixer(clip, src_buf)
                            existing_lanes = set(mixer.lane_ids)
                else:
                    # Timeline move only: reposition atomically without re-rendering offline stretch
                    with contextlib.suppress(KeyError, MashupStudioError):
                        mixer.update_lane_offset(clip.clip_id, clip.timeline_offset_frames)
                        self._synced_mixer_geometry[clip.clip_id] = geom_sig
            else:
                self._synced_mixer_geometry[clip.clip_id] = geom_sig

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
            elif prev_sig != stretch_sig and not is_trim_dragging:
                with contextlib.suppress(KeyError, MashupStudioError):
                    mixer.update_lane_stretch(
                        clip.clip_id,
                        time_map=clip.time_map,
                        pitch_shift=clip.pitch_shift,
                        trigger_offline_render=not self._no_audio,
                    )
                    self._synced_mixer_stretch[clip.clip_id] = stretch_sig

    def _on_timeline_drag_finished(self) -> None:
        """Flush any mixer lane rebuilds deferred during interactive clip trim drags (H9)."""
        if not self._disposed:
            self._sync_mixer_from_manifest(self._timeline_widget.manifest)

    # -- Timeline Signal Slots --

    def _on_timeline_manifest_changed(self, manifest: object) -> None:
        if (
            self._disposed
            or self._fast_path_clip_edit
            or not isinstance(manifest, MashupProjectManifest)
        ):
            return
        self._mark_dirty()
        self._refresh_all_views(manifest)

    def _on_clip_selected(self, clip_id: object) -> None:
        if self._disposed:
            return
        cid = clip_id if isinstance(clip_id, str) else None
        self._transport_dock.finish_active_slider_transactions()
        clip = self._timeline_widget.state.clip_by_id(cid) if cid is not None else None
        self._transport_dock.set_selected_clip(clip)
        self._timeline_workspace.set_has_selected_clip(clip is not None)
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

    def _on_lane_mix_toggle_requested(self, clip_id: str, action: str) -> None:
        self._on_lane_clips_mix_toggle_requested((clip_id,), action)

    def _on_lane_clips_mix_toggle_requested(self, clip_ids_obj: object, action: str) -> None:
        if self._disposed or not isinstance(clip_ids_obj, (tuple, list)):
            return
        state = self._timeline_widget.state
        clips: list[StemClip] = []
        seen: set[str] = set()
        for cid in clip_ids_obj:
            if isinstance(cid, str) and cid not in seen:
                clip = state.clip_by_id(cid)
                if clip is not None:
                    seen.add(cid)
                    clips.append(clip)
        if not clips:
            return
        target_ids = frozenset(c.clip_id for c in clips)
        if action == "mute":
            next_muted = not all(c.muted for c in clips)
            if len(clips) == 1:
                self._apply_context_mix_change(clips[0].clip_id, muted=next_muted)
                label = clips[0].stem_kind.value.upper()
            else:
                updated_clips = tuple(
                    replace(c, muted=next_muted) if c.clip_id in target_ids else c
                    for c in state.manifest.clips
                )
                updated_manifest = replace(state.manifest, clips=updated_clips)
                self._commit_manifest_edit(
                    updated_manifest,
                    f"{'Mute' if next_muted else 'Unmute'} lane ({len(clips)} clips)",
                )
                label = f"{len(clips)} CLIPS"
            self._timeline_workspace.show_toast(
                f"{'Muted' if next_muted else 'Unmuted'} {label}",
                severity="info",
            )
        elif action == "solo":
            next_solo = not any(c.solo for c in clips)
            if len(clips) == 1:
                self._apply_context_mix_change(clips[0].clip_id, solo=next_solo)
                label = clips[0].stem_kind.value.upper()
            else:
                updated_clips = tuple(
                    replace(c, solo=next_solo) if c.clip_id in target_ids else c
                    for c in state.manifest.clips
                )
                updated_manifest = replace(state.manifest, clips=updated_clips)
                self._commit_manifest_edit(
                    updated_manifest,
                    f"{'Solo' if next_solo else 'Unsolo'} lane ({len(clips)} clips)",
                )
                label = f"{len(clips)} CLIPS"
            self._timeline_workspace.show_toast(
                f"{'Soloed' if next_solo else 'Unsoloed'} {label}",
                severity="info",
            )

    def _on_playhead_scrubbed(self, frame: int) -> None:
        if self._disposed:
            return
        clamped = max(0, int(frame))
        self._pending_loop_seek_target = None
        self._pending_loop_seek_end = None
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
        focused = QtWidgets.QApplication.focusWidget()
        if isinstance(
            focused, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)
        ):
            focused.undo()
            return
        if isinstance(focused, QtWidgets.QAbstractSpinBox):
            le = focused.lineEdit()
            if le is not None:
                le.undo()
                return
        self._transport_dock.finish_active_slider_transactions()
        self._timeline_widget.undo()

    def _on_redo_triggered(self) -> None:
        focused = QtWidgets.QApplication.focusWidget()
        if isinstance(
            focused, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)
        ):
            focused.redo()
            return
        if isinstance(focused, QtWidgets.QAbstractSpinBox):
            le = focused.lineEdit()
            if le is not None:
                le.redo()
                return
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
        self._mark_dirty()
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
        self._mark_dirty()
        if m_val is not None or s_val is not None:
            self._timeline_workspace.sync_minimap()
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
        state = self._timeline_widget.state
        project_end = self._project_end_frame(state.manifest)
        if project_end > 0 and state.playhead_frame >= project_end:
            restart_frame = (
                state.loop_start_frame
                if (
                    state.loop_enabled
                    and state.loop_end_frame > state.loop_start_frame
                    and state.loop_start_frame < project_end
                )
                else 0
            )
            self._timeline_widget.set_playhead_frame(restart_frame)
            self._refresh_playhead_readout()
        self._pending_loop_seek_target = None
        self._pending_loop_seek_end = None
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
        if self._is_playing:
            self._is_playing = False
            self._pending_loop_seek_target = None
            self._pending_loop_seek_end = None
            self._playhead_timer.stop()
            if self._mixer is not None and not self._mixer.is_closed:
                with contextlib.suppress(MashupStudioError):
                    self._mixer.pause()
            self._transport_dock.set_playing(False)
            self._transport_dock.set_level_meter(0.0, 0.0)

    def stop_playback(self) -> None:
        if self._disposed:
            return
        self._is_playing = False
        self._pending_loop_seek_target = None
        self._pending_loop_seek_end = None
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
        self._transport_dock.set_level_meter(0.0, 0.0)
        self._refresh_playhead_readout()

    def return_to_zero(self) -> None:
        self.set_playhead_frame(0)

    def set_playhead_frame(self, frame: int) -> None:
        """Set playhead frame across timeline, mixer, and LCD readout cleanly."""
        if self._disposed:
            return
        clamped = max(0, int(frame))
        self._pending_loop_seek_target = None
        self._pending_loop_seek_end = None
        self._playback_anchor_frame = clamped
        self._playback_anchor_mono = time.monotonic()
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(MashupStudioError):
                self._mixer.seek(clamped)
        self._timeline_widget.set_playhead_frame(clamped)
        self._refresh_playhead_readout()

    def _on_clip_removed(self, clip_id: str) -> None:
        if self._disposed:
            return
        # Retain `_clip_audio_buffers[clip_id]` until project reset/dispose so Ctrl+Z Undo
        # immediately restores both clip playback audio and its live MashupMixer lane!
        self._synced_mixer_stretch.pop(clip_id, None)
        self._synced_mixer_geometry.pop(clip_id, None)
        if self._mixer is not None and not self._mixer.is_closed:
            with contextlib.suppress(MashupStudioError, KeyError):
                self._mixer.remove_lane(clip_id)
        self.statusBar().showMessage(f"Removed clip {clip_id} (Ctrl+Z to undo).", 3000)

    def _apply_context_mix_change(
        self,
        clip_id: str,
        *,
        muted: bool | None = None,
        solo: bool | None = None,
    ) -> None:
        """Apply mute/solo from timeline context menu while syncing both mixer and dock UI."""
        if self._disposed:
            return
        with contextlib.suppress(ContractValidationError):
            self._timeline_widget.set_clip_mix_state(
                clip_id,
                muted=muted,
                solo=solo,
                record_undo=True,
            )

    def _apply_context_reset_eq(self, clip_id: str) -> None:
        """Reset 3-band EQ/kills/pocket carve from context menu and sync both mixer and dock UI."""
        if self._disposed:
            return
        clip = self._timeline_widget.state.clip_by_id(clip_id)
        if clip is None:
            return
        reset_iso = replace(
            clip.isolator,
            low_gain_db=0.0,
            mid_gain_db=0.0,
            high_gain_db=0.0,
            low_kill=False,
            mid_kill=False,
            high_kill=False,
            vocal_pocket_carve_db=0.0,
        )
        with contextlib.suppress(ContractValidationError):
            self._timeline_widget.set_clip_isolator(clip_id, reset_iso, record_undo=True)

    def _build_timeline_context_menu(self, clip_id: object) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self)
        cid = clip_id if isinstance(clip_id, str) else None
        clip = self._timeline_widget.state.clip_by_id(cid) if cid is not None else None

        if clip is not None:
            act_mute = menu.addAction("Unmute Clip" if clip.muted else "Mute Clip")
            act_mute.triggered.connect(
                lambda _checked=False, cid_val=clip.clip_id, muted_val=not clip.muted: (
                    self._apply_context_mix_change(cid_val, muted=muted_val)
                )
            )
            act_solo = menu.addAction("Unsolo Clip" if clip.solo else "Solo Clip")
            act_solo.triggered.connect(
                lambda _checked=False, cid_val=clip.clip_id, solo_val=not clip.solo: (
                    self._apply_context_mix_change(cid_val, solo=solo_val)
                )
            )
            menu.addSeparator()
            act_reset_eq = menu.addAction("Reset 3-Band EQ to 0.0 dB")
            act_reset_eq.triggered.connect(
                lambda _checked=False, cid_val=clip.clip_id: self._apply_context_reset_eq(cid_val)
            )
            act_reset_pitch = menu.addAction("Reset Pitch Shift (0 st)")
            act_reset_pitch.triggered.connect(
                lambda _checked=False, cid_val=clip.clip_id: self.apply_clip_pitch_shift(
                    cid_val, 0, None, "Reset clip pitch"
                )
            )
            menu.addSeparator()
            act_dup = menu.addAction("Duplicate Clip")
            act_dup.triggered.connect(
                lambda _checked=False: self._timeline_widget.duplicate_selected_clip()
            )
            act_rem = menu.addAction("Remove Clip")
            act_rem.triggered.connect(
                lambda _checked=False: self._timeline_widget.remove_selected_clip()
            )
            menu.addSeparator()
            act_sep = menu.addAction(_make_studio_icon("stems"), "Separate Stems...")
            act_sep.triggered.connect(
                lambda _checked=False, tid=clip.track_id: self.open_stem_separation_dialog(tid)
            )
            act_cycle = menu.addAction("Cycle Stem Lane Display Mode")
            act_cycle.triggered.connect(
                lambda _checked=False, tid=clip.track_id: (
                    self._timeline_widget.cycle_track_lane_mode(tid)
                )
            )
        else:
            ctx_tid = self._timeline_widget.last_context_track_id
            if ctx_tid is not None:
                act_sep = menu.addAction(_make_studio_icon("stems"), "Separate Stems...")
                act_sep.triggered.connect(
                    lambda _checked=False, tid=ctx_tid: self.open_stem_separation_dialog(tid)
                )
                act_cycle = menu.addAction("Cycle Stem Lane Display Mode")
                act_cycle.triggered.connect(
                    lambda _checked=False, tid=ctx_tid: self._timeline_widget.cycle_track_lane_mode(
                        tid
                    )
                )
                menu.addSeparator()
            act_import = menu.addAction("Import Audio File...")
            act_import.triggered.connect(lambda _checked=False: self.import_audio_dialog())
            act_fit = menu.addAction("Zoom to Fit Project")
            act_fit.triggered.connect(lambda _checked=False: self._timeline_widget.zoom_to_fit())
        return menu

    def _exec_context_menu(
        self, menu: QtWidgets.QMenu, global_pos: QtCore.QPoint
    ) -> QtGui.QAction | None:
        try:
            return menu.exec(global_pos)
        finally:
            menu.deleteLater()

    def _on_timeline_context_menu(self, clip_id: object, global_pos: object) -> None:
        if self._disposed or not isinstance(global_pos, QtCore.QPoint):
            return
        menu = self._build_timeline_context_menu(clip_id)
        self._exec_context_menu(menu, global_pos)

    @staticmethod
    def _project_end_frame(manifest: MashupProjectManifest) -> int:
        end_frame = 0
        for clip in manifest.clips:
            end_frame = max(end_frame, ClipTimeMap.from_clip(clip).active_timeline_end_frame)
        return end_frame

    def _on_playhead_tick(self) -> None:
        if self._disposed or not self._is_playing:
            return
        manifest = self._timeline_widget.manifest
        sr = manifest.sample_rate_hz
        using_live_mixer = (
            self._mixer is not None and not self._mixer.is_closed and self._mixer_stream_active
        )
        if using_live_mixer:
            assert self._mixer is not None
            next_frame = int(self._mixer.stats.playhead_frame)
            if (
                self._pending_loop_seek_target is not None
                and self._pending_loop_seek_end is not None
            ):
                if next_frame >= self._pending_loop_seek_end:
                    # Wait for PortAudio callback to apply staged seek instead of re-seeking (H7)
                    self._timeline_widget.set_playhead_frame(self._pending_loop_seek_target)
                    self._refresh_playhead_readout()
                    return
                self._pending_loop_seek_target = None
                self._pending_loop_seek_end = None
        else:
            elapsed = max(0.0, time.monotonic() - self._playback_anchor_mono)
            next_frame = self._playback_anchor_frame + round(elapsed * float(sr))

        state = self._timeline_widget.state
        project_end = self._project_end_frame(manifest)
        if state.loop_enabled and state.loop_end_frame > state.loop_start_frame:
            effective_loop_end = (
                min(state.loop_end_frame, project_end)
                if project_end > state.loop_start_frame
                else state.loop_end_frame
            )
            if next_frame >= effective_loop_end:
                loop_start = state.loop_start_frame
                self._playback_anchor_frame = loop_start
                self._playback_anchor_mono = time.monotonic()
                if using_live_mixer:
                    self._pending_loop_seek_target = loop_start
                    self._pending_loop_seek_end = effective_loop_end
                if self._mixer is not None and not self._mixer.is_closed:
                    with contextlib.suppress(MashupStudioError):
                        self._mixer.seek(loop_start)
                self._timeline_widget.set_playhead_frame(loop_start)
                self._refresh_playhead_readout()
                self._update_live_level_meter(loop_start)
                return

        if project_end > 0 and next_frame >= project_end:
            self._timeline_widget.set_playhead_frame(project_end)
            self._playback_anchor_frame = project_end
            self._playback_anchor_mono = time.monotonic()
            self._refresh_playhead_readout()
            self._transport_dock.set_level_meter(0.0, 0.0)
            self._is_playing = False
            self._pending_loop_seek_target = None
            self._pending_loop_seek_end = None
            self._playhead_timer.stop()
            if self._mixer is not None and not self._mixer.is_closed:
                with contextlib.suppress(MashupStudioError):
                    self._mixer.pause()
                    self._mixer.seek(project_end)
            self._transport_dock.set_playing(False)
            return

        self._timeline_widget.set_playhead_frame(next_frame)
        self._refresh_playhead_readout()
        self._update_live_level_meter(next_frame)

    def _update_live_level_meter(self, frame: int) -> None:
        """Compute instantaneous stereo peak level at ``frame`` for the transport LED meter."""
        manifest = self._timeline_widget.manifest
        if not manifest.clips:
            self._transport_dock.set_level_meter(0.0, 0.0)
            return
        any_solo = any(c.solo for c in manifest.clips)
        peak_l = 0.0
        peak_r = 0.0
        window = 256
        vocal_presence = 0.0
        if self._mixer is not None and not self._mixer.is_closed and self._mixer_stream_active:
            with contextlib.suppress(Exception):
                vocal_presence = max(0.0, min(1.0, float(self._mixer.stats.vocal_presence)))
        else:
            # Estimate vocal presence from active vocal clips when running visual preview
            for vclip in manifest.clips:
                if vclip.stem_kind not in VOCAL_SIDECHAIN_KINDS:
                    continue
                if vclip.muted or (any_solo and not vclip.solo):
                    continue
                vbuf = self._lookup_source_audio_for_clip(vclip, manifest)
                if vbuf is None:
                    continue
                v_rel = frame - vclip.timeline_offset_frames
                v_tmap = ClipTimeMap.from_clip(vclip)
                if v_rel < 0 or v_rel >= v_tmap.total_output_frames:
                    continue
                v_src = round(v_tmap.timeline_to_source_frame(float(frame)))
                if v_src < vclip.source_in_frame or v_src >= vclip.source_out_frame:
                    continue
                v_end = min(int(vbuf.shape[0]), vclip.source_out_frame, v_src + window)
                if v_end > v_src:
                    v_seg = vbuf[v_src:v_end]
                    if v_seg.size > 0:
                        v_rms = float(np.sqrt(np.mean(v_seg.astype(np.float64) ** 2)))
                        v_rms *= _db_to_linear_gain(vclip.gain_db)
                        if math.isfinite(v_rms) and v_rms > 0.01:
                            vocal_presence = max(vocal_presence, min(1.0, (v_rms - 0.01) / 0.14))

        for clip in manifest.clips:
            if clip.muted or (any_solo and not clip.solo):
                continue
            rel_out = frame - clip.timeline_offset_frames
            if rel_out < 0:
                continue
            seg: NDArray[np.float32] | None = None
            if self._mixer is not None and not self._mixer.is_closed:
                seg = self._mixer.peek_lane_window(clip.clip_id, frame, window)
            if seg is None:
                buf = self._lookup_source_audio_for_clip(clip, manifest)
                if buf is None:
                    continue
                tmap = ClipTimeMap.from_clip(clip)
                if rel_out >= tmap.total_output_frames:
                    continue
                local_start = round(tmap.timeline_to_source_frame(float(frame)))
                if local_start < clip.source_in_frame or local_start >= clip.source_out_frame:
                    continue
                local_end = min(int(buf.shape[0]), clip.source_out_frame, local_start + window)
                if local_end <= local_start:
                    continue
                seg = buf[local_start:local_end]

            iso = clip.isolator
            g_lo = 0.0 if iso.low_kill else float(10.0 ** (iso.low_gain_db / 20.0))
            g_mi = 0.0 if iso.mid_kill else float(10.0 ** (iso.mid_gain_db / 20.0))
            g_hi = 0.0 if iso.high_kill else float(10.0 ** (iso.high_gain_db / 20.0))
            if (
                clip.stem_kind not in VOCAL_SIDECHAIN_KINDS
                and iso.vocal_pocket_carve_db < 0.0
                and vocal_presence > 0.0
            ):
                g_mi *= float(10.0 ** ((iso.vocal_pocket_carve_db * vocal_presence) / 20.0))
            iso_scale = (g_lo + g_mi + g_hi) / 3.0
            if iso_scale <= 1e-6:
                continue
            gain = float(10.0 ** (clip.gain_db / 20.0)) * iso_scale
            peak_l += float(np.max(np.abs(seg[:, 0]))) * gain
            peak_r += float(np.max(np.abs(seg[:, 1]))) * gain
        if manifest.mono_club_check:
            avg = 0.5 * (peak_l + peak_r)
            peak_l = avg
            peak_r = avg
        self._transport_dock.set_level_meter(min(1.0, peak_l), min(1.0, peak_r))

    def _on_audio_device_selected(self, device_index: object) -> None:
        next_dev = (
            device_index
            if isinstance(device_index, int) and not isinstance(device_index, bool)
            else None
        )
        if next_dev == self._selected_audio_device_index:
            return
        self._selected_audio_device_index = next_dev

        # Clear any pending loop-wrap seek and prefer its target over stale mixer stats
        pending_target = self._pending_loop_seek_target
        self._pending_loop_seek_target = None
        self._pending_loop_seek_end = None

        # Refresh visual playback anchor cleanly so visual fallback never jumps backwards
        cur_frame = (
            pending_target
            if pending_target is not None
            else self._timeline_widget.state.playhead_frame
        )
        if self._mixer_stream_active and self._mixer is not None and not self._mixer.is_closed:
            if pending_target is None:
                with contextlib.suppress(Exception):
                    cur_frame = int(self._mixer.stats.playhead_frame)
            with contextlib.suppress(Exception):
                self._mixer.stop_audio_stream()
            with contextlib.suppress(Exception):
                self._mixer.stop_feeder()
            self._mixer_stream_active = False

        self._playback_anchor_frame = max(0, int(cur_frame))
        self._playback_anchor_mono = time.monotonic()

        if next_dev is not None and self._is_playing and not self._no_audio:
            if self._mixer is None or self._mixer.is_closed:
                with contextlib.suppress(MashupStudioError):
                    self._mixer = MashupMixer(
                        sample_rate_hz=self._timeline_widget.manifest.sample_rate_hz
                    )
                    self._owns_mixer = True
                    self._sync_mixer_from_manifest(self._timeline_widget.manifest)
            if self._mixer is not None and not self._mixer.is_closed:
                try:
                    self._mixer.seek(self._playback_anchor_frame)
                    self._mixer.play()
                    self._mixer.start_feeder()
                    self._mixer.start_audio_stream(device_index=next_dev)
                    self._mixer_stream_active = True
                except AudioProcessingError as err:
                    with contextlib.suppress(Exception):
                        self._mixer.stop_feeder()
                    self._mixer_stream_active = False
                    self.statusBar().showMessage(f"Audio device switch failed: {err}", 4000)
        self._refresh_status_telemetry(self._timeline_widget.manifest)

    # -- Master BPM, Tempo Sync, Master Key, Mono Club Check, & Cue Markers --

    @staticmethod
    def _build_tempo_synced_clips(
        manifest: MashupProjectManifest,
        target_bpm: float,
    ) -> tuple[tuple[StemClip, ...], int]:
        tracks_by_id = {t.track_id: t for t in manifest.tracks}
        updated_clips: list[StemClip] = []
        changed = 0
        for clip in manifest.clips:
            trk = tracks_by_id.get(clip.track_id)
            if trk is None or trk.beat_grid is None:
                updated_clips.append(clip)
                continue
            src_bpm = float(trk.beat_grid.nominal_bpm)
            span = clip.source_out_frame - clip.source_in_frame
            if span <= 0:
                updated_clips.append(clip)
                continue
            if abs(src_bpm - target_bpm) < 0.05:
                new_anchors: tuple[WarpAnchor, ...] = ()
            else:
                new_anchors = build_constant_tempo_time_map(span, src_bpm, target_bpm)
            if new_anchors != clip.time_map:
                updated_clips.append(replace(clip, time_map=new_anchors))
                changed += 1
            else:
                updated_clips.append(clip)
        return (tuple(updated_clips), changed)

    def sync_clips_to_master_bpm(
        self,
        *,
        target_bpm: float | None = None,
        record_undo: bool = True,
    ) -> int:
        """Warp all BPM-analyzed timeline clips to lock onto ``master_bpm`` via WarpAnchors."""
        if self._disposed:
            return 0
        manifest = self._timeline_widget.manifest
        bpm = float(manifest.master_bpm if target_bpm is None else target_bpm)
        new_clips, changed = self._build_tempo_synced_clips(manifest, bpm)
        if changed == 0:
            self.statusBar().showMessage(
                f"All BPM-analyzed clips are already locked to {bpm:.1f} BPM.", 3000
            )
            return 0
        updated = replace(manifest, clips=new_clips)
        if record_undo:
            self._commit_manifest_edit(updated, f"Sync {changed} clip(s) to {bpm:.1f} BPM")
        else:
            self._timeline_widget.set_manifest(updated, reset_undo=False, record_undo=False)
        self.statusBar().showMessage(
            f"Synced {changed} clip(s) to Master BPM ({bpm:.1f} BPM).", 4000
        )
        self._timeline_workspace.show_toast(
            f"Synced {changed} clip(s) to {bpm:.1f} BPM",
            severity="ok",
            action_label="Undo",
            action_callback=self._on_undo_triggered,
        )
        return changed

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
        if self._auto_sync_bpm and updated.clips:
            synced_clips, _ = self._build_tempo_synced_clips(updated, float(bpm))
            updated = replace(updated, clips=synced_clips)
        self._commit_manifest_edit(updated, f"Set master BPM ({bpm:.1f})")

    def set_cue_markers(
        self,
        cue_markers: Sequence[CueMarker],
        *,
        description: str = "Update cue markers",
    ) -> bool:
        """Replace manifest ``cue_markers`` as a single undoable edit."""
        if self._disposed:
            return False
        manifest = self._timeline_widget.manifest
        new_cues = tuple(cue_markers)
        if new_cues == manifest.cue_markers:
            return False
        try:
            updated = replace(manifest, cue_markers=new_cues)
        except ContractValidationError as err:
            self.statusBar().showMessage(f"Invalid cue markers: {err}", 4000)
            return False
        self._commit_manifest_edit(updated, description)
        self.statusBar().showMessage(f"Updated project cue markers ({len(new_cues)} total).", 3500)
        return True

    def create_cue_markers_dialog(self) -> CueMarkersDialog:
        """Construct a :class:`CueMarkersDialog` seeded with the active manifest cues."""
        manifest = self._timeline_widget.manifest
        playhead_beats = timeline_frames_to_master_beats(
            float(self._timeline_widget.state.playhead_frame),
            sample_rate_hz=manifest.sample_rate_hz,
            master_bpm=manifest.master_bpm,
            tempo_automation=manifest.tempo_automation,
        )
        phrase_presets: list[tuple[str, float, str]] = []
        ref_track = self._timeline_widget.state.reference_track()
        if ref_track is not None and ref_track.phrases:
            ref_shift = self._timeline_widget.state.reference_clip_offset_frames(
                ref_track.track_id
            ) + (ref_track.beat_grid.slip_offset_frames if ref_track.beat_grid is not None else 0)
            phrase_hex: dict[PhraseLabel, str] = {
                PhraseLabel.INTRO: "#38BDF8",
                PhraseLabel.VERSE: "#34D399",
                PhraseLabel.CHORUS: "#F59E0B",
                PhraseLabel.DROP: "#F43F5E",
                PhraseLabel.BRIDGE: "#A855F7",
                PhraseLabel.BREAKDOWN: "#FB923C",
                PhraseLabel.OUTRO: "#60A5FA",
            }
            for ph in ref_track.phrases:
                if ph.end_frame + ref_shift <= 0:
                    continue
                beat_pos = timeline_frames_to_master_beats(
                    float(max(0, ph.start_frame + ref_shift)),
                    sample_rate_hz=manifest.sample_rate_hz,
                    master_bpm=manifest.master_bpm,
                    tempo_automation=manifest.tempo_automation,
                )
                phrase_presets.append(
                    (
                        ph.label.value.title(),
                        round(beat_pos, 2),
                        phrase_hex.get(ph.label, "#38BDF8"),
                    )
                )
        dlg = CueMarkersDialog(
            manifest.cue_markers,
            playhead_beats=playhead_beats,
            phrase_presets=phrase_presets,
            parent=self,
        )
        dlg.cue_jump_requested.connect(
            lambda beats: self.set_playhead_frame(
                round(
                    master_beat_to_timeline_frame(
                        beats,
                        sample_rate_hz=self._timeline_widget.manifest.sample_rate_hz,
                        master_bpm=self._timeline_widget.manifest.master_bpm,
                        tempo_automation=self._timeline_widget.manifest.tempo_automation,
                    )
                )
            )
        )
        return dlg

    def drop_cue_at_playhead(self, label: str | None = None) -> CueMarker | None:
        """Drop a hot cue marker at the current playhead frame as a single undoable edit."""
        if self._disposed:
            return None
        manifest = self._timeline_widget.manifest
        beat_pos = round(
            timeline_frames_to_master_beats(
                float(self._timeline_widget.state.playhead_frame),
                sample_rate_hz=manifest.sample_rate_hz,
                master_bpm=manifest.master_bpm,
                tempo_automation=manifest.tempo_automation,
            ),
            2,
        )
        idx = len(manifest.cue_markers) + 1
        cue_label = label or f"Cue {idx}"
        color = _CUE_SWATCH_PALETTE[(idx - 1) % len(_CUE_SWATCH_PALETTE)]
        new_cue = CueMarker(
            cue_id=f"cue-hot-{uuid.uuid4().hex[:8]}",
            label=cue_label,
            position_beats=max(0.0, beat_pos),
            kind=CueKind.HOT_CUE,
            color_hex=color,
        )
        merged = sorted((*manifest.cue_markers, new_cue), key=lambda c: c.position_beats)
        if self.set_cue_markers(merged, description=f"Add cue '{cue_label}'"):
            self._timeline_workspace.show_toast(
                f"Dropped hot cue '{cue_label}' at beat {beat_pos:.2f}",
                severity="ok",
                action_label="Undo",
                action_callback=self._on_undo_triggered,
            )
            return new_cue
        return None

    def open_cue_markers_dialog(self) -> int:
        dlg = self.create_cue_markers_dialog()
        try:
            code = int(dlg.exec())
            if code == int(QtWidgets.QDialog.DialogCode.Accepted):
                self.set_cue_markers(dlg.cue_markers)
            return code
        finally:
            dlg.deleteLater()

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
        existing_clip = self._timeline_widget.state.clip_by_id(clip_id)
        if (
            existing_clip is not None
            and existing_clip.stem_kind is StemKind.DRUMS
            and semitones != 0
        ):
            self.statusBar().showMessage(
                "Unpitched DRUMS stem cannot be harmonically transposed.", 4000
            )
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
        self._timeline_workspace.show_toast(
            f"Split locked at {plan.vocal_landed_key.code} "
            f"(Voc {plan.vocal_semitone_shift:+d} / Inst {plan.instrumental_semitone_shift:+d} st)",
            severity="ok",
            action_label="Undo",
            action_callback=self._on_undo_triggered,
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
        gain_db: float = 0.0,
        bind_cached_mipmap: bool = True,
        rehydrate_from_disk: bool = True,
    ) -> StemClip:
        """Add ``track`` (reusing existing track_id if already present) and create a clip."""
        manifest = self._timeline_widget.manifest
        project_sr = manifest.sample_rate_hz

        # If library track sample rate differs from project SR (44.1 <-> 48 kHz), decode
        # at project_sr first when on disk so duration_frames/BeatGrid/phrases match exactly (H11).
        predecoded_stereo: NDArray[np.float32] | None = None
        predecoded_path: Path | None = None
        audio_missing_warning: str | None = None
        resolved_input_track = track
        if track.sample_rate_hz != project_sr:
            actual_frames: int | None = None
            if rehydrate_from_disk and track.source_path:
                cand_path = Path(track.source_path)
                if cand_path.is_file():
                    try:
                        decoded_sr = decode_audio_file(
                            cand_path,
                            target_sample_rate_hz=project_sr,
                        )
                        predecoded_stereo = _to_stereo_export_f32(
                            decoded_sr.audio, label=cand_path.name
                        )
                        predecoded_path = cand_path
                        actual_frames = int(predecoded_stereo.shape[0])
                    except (MashupStudioError, OSError) as err:
                        audio_missing_warning = (
                            f"Added {track.original_filename}, but could not load "
                            f"audio from disk ({err})."
                        )
            resolved_input_track = _resample_track_metadata_to_sample_rate(
                track,
                project_sr,
                actual_duration_frames=actual_frames,
            )

        existing_track = next(
            (
                t
                for t in manifest.tracks
                if t.audio_sha256 == resolved_input_track.audio_sha256
                or t.track_id == resolved_input_track.track_id
            ),
            None,
        )
        base_clips = manifest.clips
        if existing_track is not None:
            target_track = existing_track
            if existing_track.sample_rate_hz != project_sr or (
                predecoded_stereo is not None
                and int(predecoded_stereo.shape[0]) != existing_track.duration_frames
            ):
                target_track = _resample_track_metadata_to_sample_rate(
                    existing_track,
                    project_sr,
                    actual_duration_frames=(
                        int(predecoded_stereo.shape[0]) if predecoded_stereo is not None else None
                    ),
                )
            if target_track.source_path is None and resolved_input_track.source_path is not None:
                target_track = replace(target_track, source_path=resolved_input_track.source_path)
            if target_track.duration_frames < existing_track.duration_frames:
                base_clips = _clamp_clips_to_track_duration(
                    manifest.clips,
                    target_track.track_id,
                    target_track.duration_frames,
                )
            next_tracks = (
                tuple(
                    target_track if t.track_id == existing_track.track_id else t
                    for t in manifest.tracks
                )
                if target_track != existing_track
                else manifest.tracks
            )
        else:
            # Ensure unique track_id if another track somehow collides
            existing_tids = {t.track_id for t in manifest.tracks}
            resolved_tid = resolved_input_track.track_id
            suffix = 2
            while resolved_tid in existing_tids:
                resolved_tid = f"{resolved_input_track.track_id}-{suffix}"
                suffix += 1
            target_track = (
                resolved_input_track
                if resolved_tid == resolved_input_track.track_id
                else replace(resolved_input_track, track_id=resolved_tid)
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
            existing_clip_ids={c.clip_id for c in base_clips},
            gain_db=gain_db,
        )
        if (
            self._auto_sync_bpm
            and target_track.beat_grid is not None
            and abs(target_track.beat_grid.nominal_bpm - manifest.master_bpm) >= 0.05
        ):
            span = clip.source_out_frame - clip.source_in_frame
            if span > 0:
                anchors = build_constant_tempo_time_map(
                    span,
                    float(target_track.beat_grid.nominal_bpm),
                    float(manifest.master_bpm),
                )
                clip = replace(clip, time_map=anchors)
        updated_manifest = replace(
            manifest,
            tracks=next_tracks,
            clips=(*base_clips, clip),
        )
        self._commit_manifest_edit(
            updated_manifest,
            f"Add {target_track.original_filename} ({stem_kind.value})",
        )
        self._timeline_widget.controller.set_selected_clip(clip.clip_id)
        self._timeline_widget.clip_selected.emit(clip.clip_id)

        if predecoded_stereo is not None and predecoded_path is not None:
            self._track_source_paths[target_track.track_id] = predecoded_path
            self.register_track_stem_audio(target_track.track_id, stem_kind, predecoded_stereo)
            self.register_clip_audio(clip.clip_id, predecoded_stereo)
            if bind_cached_mipmap:
                if self._try_bind_cached_mipmap(target_track, clip.stem_kind) is None:
                    self._build_and_bind_track_mipmap(
                        target_track, clip.stem_kind, predecoded_stereo
                    )
                bind_cached_mipmap = False
        elif (
            rehydrate_from_disk
            and audio_missing_warning is None
            and self._lookup_source_audio_for_clip(clip) is None
        ):
            src_path_str = target_track.source_path
            if src_path_str:
                src_path = Path(src_path_str)
                if src_path.is_file():
                    try:
                        decoded = decode_audio_file(
                            src_path,
                            target_sample_rate_hz=self._timeline_widget.manifest.sample_rate_hz,
                        )
                        stereo = _to_stereo_export_f32(decoded.audio, label=src_path.name)
                        # Clamp track + all sibling clips if decoded audio is shorter than metadata
                        actual_n = max(1, int(stereo.shape[0]))
                        if (
                            actual_n < target_track.duration_frames
                            or actual_n < clip.source_out_frame
                        ):
                            cur_m = self._timeline_widget.manifest
                            reconciled_track = _resample_track_metadata_to_sample_rate(
                                target_track,
                                cur_m.sample_rate_hz,
                                actual_duration_frames=actual_n,
                            )
                            reconciled_clips = _clamp_clips_to_track_duration(
                                cur_m.clips,
                                target_track.track_id,
                                actual_n,
                            )
                            clip = next(
                                (c for c in reconciled_clips if c.clip_id == clip.clip_id),
                                clip,
                            )
                            target_track = reconciled_track
                            self._timeline_widget.set_manifest(
                                replace(
                                    cur_m,
                                    tracks=tuple(
                                        reconciled_track
                                        if t.track_id == target_track.track_id
                                        else t
                                        for t in cur_m.tracks
                                    ),
                                    clips=reconciled_clips,
                                ),
                                reset_undo=False,
                                record_undo=False,
                            )
                        self._track_source_paths[target_track.track_id] = src_path
                        self.register_track_stem_audio(target_track.track_id, stem_kind, stereo)
                        self.register_clip_audio(clip.clip_id, stereo)
                        if bind_cached_mipmap:
                            if self._try_bind_cached_mipmap(target_track, clip.stem_kind) is None:
                                self._build_and_bind_track_mipmap(
                                    target_track, clip.stem_kind, stereo
                                )
                            bind_cached_mipmap = False
                    except (MashupStudioError, OSError) as err:
                        audio_missing_warning = (
                            f"Added {target_track.original_filename}, but could not load "
                            f"audio from disk ({err})."
                        )
                else:
                    audio_missing_warning = (
                        f"Added {target_track.original_filename}, but source file is missing: "
                        f"{src_path} (use File \u2192 Relink Missing Audio...)."
                    )

        if bind_cached_mipmap:
            self._try_bind_cached_mipmap(target_track, clip.stem_kind)
        self._timeline_widget.request_draw()
        if audio_missing_warning is not None:
            self.statusBar().showMessage(audio_missing_warning, 6000)
        else:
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
        audio_paths: list[Path] = []
        for raw_path in paths:
            if not isinstance(raw_path, Path) or not raw_path.is_file():
                continue
            if raw_path.suffix.lower() == PROJECT_FILE_EXTENSION:
                self.open_project(raw_path)
                return
            if raw_path.suffix.lower() in SUPPORTED_AUDIO_DROP_EXTENSIONS:
                audio_paths.append(raw_path)
        if audio_paths:
            self.import_audio_files_async(
                audio_paths,
                timeline_offset_frames=drop_frame,
                zoom_to_fit=False,
            )

    def _resolve_beat_this_onnx_path(self) -> Path | None:
        """Resolve an installed Track-B BeatThis ONNX path synchronously on the GUI thread."""
        candidates: list[str] = ["cpjku-beat-this-small0"]
        for entry in self._model_manager.list_models(task=ModelTask.BEAT_TRACKING):
            if entry.is_onnx_runtime_ready and entry.model_id not in candidates:
                candidates.append(entry.model_id)
        for model_id in candidates:
            with contextlib.suppress(KeyError, MashupStudioError, OSError, ValueError):
                if not self._model_manager.is_installed(model_id):
                    continue
                installed = self._model_manager.activate_model(model_id)
                return installed.path
        return None

    def _select_beat_tracker(
        self,
        *,
        beat_model_path: Path | None = None,
        resolve_from_manager: bool = True,
    ) -> BeatThisTracker:
        """Prefer an installed Track-B BeatThis ONNX model when available, else DSP fallback."""
        model_path = (
            beat_model_path
            if beat_model_path is not None
            else (self._resolve_beat_this_onnx_path() if resolve_from_manager else None)
        )
        if model_path is not None:
            return BeatThisTracker(
                backend=BeatThisBackend.ONNX,
                model_path=model_path,
                allow_dsp_fallback=True,
            )
        return BeatThisTracker(backend=BeatThisBackend.DSP_FALLBACK)

    def _analyze_audio_metadata(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        beat_model_path: Path | None = None,
        resolve_beat_model_from_manager: bool = True,
    ) -> tuple[float, float, BeatGrid | None, KeyAnalysis | None, tuple[PhraseSegment, ...]]:
        """Measure BS.1770-4 loudness and detect BeatGrid, Camelot Key, & Phrases safely."""
        n_frames = int(audio.shape[0])
        peak = float(np.max(np.abs(audio))) if n_frames > 0 else 0.0
        integrated_lufs = -math.inf if peak <= 1e-7 else -16.0
        lra_lu = 0.0
        beat_grid: BeatGrid | None = None
        key_analysis: KeyAnalysis | None = None
        phrases: tuple[PhraseSegment, ...] = ()

        with contextlib.suppress(MashupStudioError, ValueError):
            meas = PyloudnormMasterer().measure_loudness(audio, sample_rate_hz)
            if math.isfinite(meas.integrated_lufs):
                integrated_lufs = max(-70.0, min(48.0, float(meas.integrated_lufs)))
            elif math.isinf(meas.integrated_lufs) and meas.integrated_lufs < 0.0:
                integrated_lufs = -math.inf
            if math.isfinite(meas.loudness_range_lu):
                lra_lu = max(0.0, float(meas.loudness_range_lu))

        if peak > 1e-4 and n_frames >= sample_rate_hz // 2:
            tracker = self._select_beat_tracker(
                beat_model_path=beat_model_path,
                resolve_from_manager=resolve_beat_model_from_manager,
            )
            try:
                beat_grid = tracker.analyze_beats(audio, sample_rate_hz)
            except (MashupStudioError, ValueError):
                if tracker.backend is not BeatThisBackend.DSP_FALLBACK:
                    with contextlib.suppress(MashupStudioError, ValueError):
                        beat_grid = BeatThisTracker(
                            backend=BeatThisBackend.DSP_FALLBACK
                        ).analyze_beats(audio, sample_rate_hz)
            with contextlib.suppress(MashupStudioError, ValueError):
                key_analysis = HpcpKeyDetector().analyze_key(audio, sample_rate_hz)
            if beat_grid is not None and n_frames >= sample_rate_hz * 4:
                with contextlib.suppress(MashupStudioError, ValueError):
                    mono_or_stereo = _to_stereo_export_f32(audio, label="phrase_analysis")
                    spec_1 = _extract_single_stem_100fps_spec(mono_or_stereo, sample_rate_hz)
                    specs_4 = np.repeat(spec_1[np.newaxis, :, :], 4, axis=0)
                    raw_phrases = _predict_dsp_phrases(specs_4, beat_grid)
                    phrases = snap_phrases_to_downbeats(raw_phrases, beat_grid)

        return (integrated_lufs, lra_lu, beat_grid, key_analysis, phrases)

    def _resolve_mipmap_cache_dir(self) -> Path:
        with contextlib.suppress(OSError, MashupStudioError):
            layout = self._directory_provider.resolve()
            layout.mipmaps_cache_dir.mkdir(parents=True, exist_ok=True)
            return layout.mipmaps_cache_dir
        tmp = tempfile.TemporaryDirectory(prefix="mashup_mm_")
        self._temp_dirs.append(tmp)
        return Path(tmp.name)

    def _build_and_bind_track_mipmap(
        self,
        track: SourceTrackRef,
        stem_kind: StemKind,
        audio: NDArray[np.float32],
        *,
        force_rebuild: bool = False,
        source_digest: str | None = None,
    ) -> MemoryMappedMipmap | None:
        """Build or load a validated 10-level Bessel RGB ``.msmp`` via ``MipmapCacheStore``."""
        cache_dir = self._resolve_mipmap_cache_dir()
        store = MipmapCacheStore(mipmaps_dir=cache_dir)
        digest = track.audio_sha256 if source_digest is None else source_digest
        key = MipmapCacheKey(
            source_digest=digest,
            stem_kind=stem_kind,
            sample_rate_hz=track.sample_rate_hz,
            dtype=MipmapDType.FLOAT32,
        )
        try:
            if not force_rebuild and store.contains(key):
                try:
                    mm = store.open(key)
                    self._bind_owned_track_stem_mipmap(track.track_id, stem_kind, mm)
                    return mm
                except (CacheIntegrityError, MashupStudioError, OSError):
                    pass
            builder = BesselRgbMipmapBuilder()
            acc = builder.create_accumulator(sample_rate_hz=track.sample_rate_hz)
            acc.feed(audio)
            _hdr, _written_path = store.put_from_accumulator(key, acc)
            mm = store.open(key)
        except (MashupStudioError, OSError):
            return None

        self._bind_owned_track_stem_mipmap(track.track_id, stem_kind, mm)
        return mm

    def _prepare_audio_import_payload(
        self,
        audio_path: Path,
        *,
        target_sr: int,
        stem_kind: StemKind,
        cache_dir: Path,
        beat_model_path: Path | None = None,
    ) -> tuple[SourceTrackRef, NDArray[np.float32], Path, Path | None]:
        """Pure worker-safe decode + MIR analysis + RGB mipmap build off the GUI thread."""
        decoded = decode_audio_file(audio_path, target_sample_rate_hz=target_sr)
        stereo_audio = _to_stereo_export_f32(decoded.audio, label=audio_path.name)
        lufs, lra, beat_grid, key_analysis, phrases = self._analyze_audio_metadata(
            stereo_audio,
            decoded.sample_rate_hz,
            beat_model_path=beat_model_path,
            resolve_beat_model_from_manager=False,
        )
        track = SourceTrackRef(
            track_id=f"track-{decoded.source_sha256[:8]}",
            audio_sha256=decoded.source_sha256,
            original_filename=audio_path.name,
            duration_frames=int(stereo_audio.shape[0]),
            sample_rate_hz=decoded.sample_rate_hz,
            channels=2,
            integrated_lufs=lufs,
            loudness_range_lu=lra,
            beat_grid=beat_grid,
            key_analysis=key_analysis,
            phrases=phrases,
            source_path=str(audio_path.resolve()),
        )
        msmp_path: Path | None = None
        try:
            store = MipmapCacheStore(mipmaps_dir=cache_dir)
            key = MipmapCacheKey(
                source_digest=track.audio_sha256,
                stem_kind=stem_kind,
                sample_rate_hz=track.sample_rate_hz,
                dtype=MipmapDType.FLOAT32,
            )
            if store.contains(key):
                msmp_path = store.resolve_path(key)
            else:
                acc = BesselRgbMipmapBuilder().create_accumulator(
                    sample_rate_hz=track.sample_rate_hz
                )
                acc.feed(stereo_audio)
                _hdr, msmp_path = store.put_from_accumulator(key, acc)
        except (MashupStudioError, OSError):
            msmp_path = None
        return (track, stereo_audio, audio_path, msmp_path)

    def _commit_prepared_audio_import(
        self,
        track: SourceTrackRef,
        audio: NDArray[np.float32],
        audio_path: Path,
        msmp_path: Path | None,
        *,
        stem_kind: StemKind = StemKind.FULL_MIX,
        timeline_offset_frames: int | None = None,
    ) -> StemClip:
        """Persist track metadata, add timeline clip, and bind RGB mipmap on Qt GUI thread."""
        stereo_audio = _to_stereo_export_f32(audio, label=audio_path.name)
        if self._store is not None and not self._store.is_closed:
            with contextlib.suppress(MashupStudioError):
                rec = self._store.upsert_track(track)
                self._library_dock.model.upsert_record(rec)
                self._library_dock.update_count_label()
        else:
            self._library_dock.model.upsert_record(track)
            self._library_dock.update_count_label()

        import_gain_db = _compute_import_gain_db(
            track.integrated_lufs,
            self._timeline_widget.manifest.mixing_reference_lufs,
        )
        clip = self.add_track_to_timeline(
            track,
            stem_kind=stem_kind,
            timeline_offset_frames=timeline_offset_frames,
            gain_db=import_gain_db,
            bind_cached_mipmap=False,
            rehydrate_from_disk=False,
        )
        self._track_source_paths[clip.track_id] = audio_path
        self.register_track_stem_audio(clip.track_id, clip.stem_kind, stereo_audio)
        self.register_clip_audio(clip.clip_id, stereo_audio)
        if msmp_path is not None and msmp_path.is_file():
            with contextlib.suppress(MashupStudioError, OSError):
                mm = MemoryMappedMipmap.open(msmp_path)
                self._bind_owned_track_stem_mipmap(clip.track_id, clip.stem_kind, mm)
        else:
            resolved_track = self._timeline_widget.state.track_by_id(clip.track_id) or track
            self._build_and_bind_track_mipmap(resolved_track, clip.stem_kind, stereo_audio)

        bpm_s = (
            f"{track.beat_grid.nominal_bpm:.1f} BPM"
            if track.beat_grid is not None
            else "Unanalyzed BPM"
        )
        key_s = track.key_analysis.camelot.code if track.key_analysis is not None else "No Key"
        lufs_s = _format_lufs_display(track.integrated_lufs)
        self.statusBar().showMessage(
            f"Imported {audio_path.name} ({bpm_s} · {key_s} · {lufs_s} · "
            f"Trim {import_gain_db:+.1f} dB).",
            4500,
        )
        return clip

    def import_audio_files_async(
        self,
        paths: Sequence[Path],
        *,
        stem_kind: StemKind = StemKind.FULL_MIX,
        timeline_offset_frames: int | None = None,
        zoom_to_fit: bool = True,
    ) -> bool:
        """Non-blocking background audio import with visible status-bar progress indicator."""
        if self._disposed:
            return False
        valid_paths = [p for p in paths if p.is_file()]
        if not valid_paths:
            return False

        project_gen = self._project_generation
        target_sr = self._timeline_widget.manifest.sample_rate_hz
        cache_dir = self._resolve_mipmap_cache_dir()
        # Snapshot BeatThis ONNX model path synchronously on the GUI thread (H13)
        beat_model_path = self._resolve_beat_this_onnx_path()
        label = valid_paths[0].name if len(valid_paths) == 1 else f"{len(valid_paths)} audio tracks"
        self._status_progress_bar.setRange(0, 0)
        self._status_progress_bar.setVisible(True)
        self.statusBar().showMessage(f"Importing {label} (decoding, BPM/Key MIR, RGB mipmap)...")

        def _work() -> tuple[
            list[tuple[SourceTrackRef, NDArray[np.float32], Path, Path | None]],
            list[str],
        ]:
            results: list[tuple[SourceTrackRef, NDArray[np.float32], Path, Path | None]] = []
            errors: list[str] = []
            for path in valid_paths:
                try:
                    if beat_model_path is not None:
                        prepared = self._prepare_audio_import_payload(
                            path,
                            target_sr=target_sr,
                            stem_kind=stem_kind,
                            cache_dir=cache_dir,
                            beat_model_path=beat_model_path,
                        )
                    else:
                        prepared = self._prepare_audio_import_payload(
                            path,
                            target_sr=target_sr,
                            stem_kind=stem_kind,
                            cache_dir=cache_dir,
                        )
                    results.append(prepared)
                except (MashupStudioError, OSError, ValueError) as err:
                    errors.append(f"{path.name}: {err}")
            return (results, errors)

        handle_box: list[_ActiveBackgroundHandle] = []

        def _on_ok(payload: object) -> None:
            if (
                self._disposed
                or not _qobject_alive(self)
                or self._project_generation != project_gen
            ):
                return
            added: list[StemClip] = []
            errors: list[str] = []
            if isinstance(payload, tuple) and len(payload) == 2:
                raw_results, raw_errors = payload
                for track, audio, audio_path, msmp_path in raw_results:
                    try:
                        clip = self._commit_prepared_audio_import(
                            track,
                            audio,
                            audio_path,
                            msmp_path,
                            stem_kind=stem_kind,
                            timeline_offset_frames=timeline_offset_frames,
                        )
                        added.append(clip)
                    except (MashupStudioError, OSError, ValueError) as err:
                        errors.append(f"{audio_path.name}: {err}")
                errors.extend(raw_errors)
            if added and zoom_to_fit:
                self._timeline_widget.zoom_to_fit()
            if errors and not added:
                self.statusBar().showMessage(f"Audio import failed: {'; '.join(errors)}", 5500)
            self.audio_import_finished.emit(added)

        def _on_err(err_obj: object) -> None:
            if (
                not self._disposed
                and _qobject_alive(self)
                and self._project_generation == project_gen
            ):
                self.statusBar().showMessage(f"Audio import failed: {err_obj}", 5500)
                self.audio_import_finished.emit([])

        def _on_thread_done() -> None:
            if handle_box and handle_box[0] in self._active_import_handles:
                self._active_import_handles.remove(handle_box[0])
            if not self._active_import_handles and not self._disposed and _qobject_alive(self):
                self._status_progress_bar.setVisible(False)

        handle = _launch_background_task(
            _work,
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_thread_done,
            name="mashup-audio-import",
        )
        handle_box.append(handle)
        self._active_import_handles.append(handle)
        return True

    def import_audio_dialog(self) -> list[StemClip]:
        """Open an OS file dialog to import one or more audio tracks non-blockingly."""
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Import Audio Track(s)",
            str(self._project_path.parent) if self._project_path else "",
            "Audio Files (*.wav *.flac *.aiff *.aif *.ogg *.mp3 *.m4a *.aac *.mp4);;All Files (*)",
        )
        selected = [Path(raw_p) for raw_p in paths if raw_p]
        if selected:
            self.import_audio_files_async(selected, zoom_to_fit=True)
        return []

    def _apply_track_analysis_result(
        self,
        tid: str,
        lufs: float,
        lra: float,
        grid: BeatGrid | None,
        key_an: KeyAnalysis | None,
        phrases: tuple[PhraseSegment, ...],
    ) -> bool:
        track = self._timeline_widget.state.track_by_id(tid)
        if track is None:
            return False
        updated_track = replace(
            track,
            integrated_lufs=lufs,
            loudness_range_lu=lra,
            beat_grid=grid if grid is not None else track.beat_grid,
            key_analysis=key_an if key_an is not None else track.key_analysis,
            phrases=phrases if phrases else track.phrases,
        )
        manifest = self._timeline_widget.manifest
        new_tracks = tuple(updated_track if t.track_id == tid else t for t in manifest.tracks)
        self._commit_manifest_edit(
            replace(manifest, tracks=new_tracks),
            f"Analyze track ({track.original_filename})",
        )
        if self._store is not None and not self._store.is_closed:
            with contextlib.suppress(MashupStudioError):
                rec = self._store.upsert_track(updated_track)
                self._library_dock.model.upsert_record(rec)
        bpm_s = f"{updated_track.beat_grid.nominal_bpm:.1f} BPM" if updated_track.beat_grid else "—"
        key_s = updated_track.key_analysis.camelot.code if updated_track.key_analysis else "—"
        self.statusBar().showMessage(
            f"Analyzed {track.original_filename}: "
            f"{bpm_s} · {key_s} · {_format_lufs_display(lufs)}.",
            5000,
        )
        return True

    def analyze_active_track(self) -> bool:
        """Re-run Track-B BPM, Camelot Key/Tuning, and BS.1770-4 LUFS on active track mix."""
        if self._disposed:
            return False
        tid = self._active_track_id()
        if tid is None:
            self.statusBar().showMessage("Select a track or clip to analyze.", 3000)
            return False
        track = self._timeline_widget.state.track_by_id(tid)
        if track is None:
            return False

        audio = self._resolve_track_mix_audio(tid)
        if audio is None:
            self.statusBar().showMessage(
                f"No audio buffer loaded in memory for {track.original_filename}.", 4000
            )
            return False

        lufs, lra, grid, key_an, phrases = self._analyze_audio_metadata(audio, track.sample_rate_hz)
        return self._apply_track_analysis_result(tid, lufs, lra, grid, key_an, phrases)

    def analyze_active_track_async(self) -> bool:
        """Run active track MIR analysis asynchronously off the Qt GUI thread."""
        if self._disposed:
            return False
        tid = self._active_track_id()
        if tid is None:
            self.statusBar().showMessage("Select a track or clip to analyze.", 3000)
            return False
        track = self._timeline_widget.state.track_by_id(tid)
        if track is None:
            return False
        audio = self._resolve_track_mix_audio(tid)
        if audio is None:
            self.statusBar().showMessage(
                f"No audio buffer loaded in memory for {track.original_filename}.", 4000
            )
            return False

        audio_copy = audio.copy()
        sr = track.sample_rate_hz
        project_gen = self._project_generation
        # Snapshot BeatThis ONNX model path synchronously on the GUI thread (H13)
        beat_model_path = self._resolve_beat_this_onnx_path()
        self._status_progress_bar.setRange(0, 0)
        self._status_progress_bar.setVisible(True)
        self.statusBar().showMessage(
            f"Analyzing {track.original_filename} (BPM, Camelot Key, BS.1770-4 LUFS)..."
        )

        handle_box: list[_ActiveBackgroundHandle] = []

        def _work() -> tuple[
            float, float, BeatGrid | None, KeyAnalysis | None, tuple[PhraseSegment, ...]
        ]:
            return self._analyze_audio_metadata(
                audio_copy,
                sr,
                beat_model_path=beat_model_path,
                resolve_beat_model_from_manager=False,
            )

        def _on_ok(payload: object) -> None:
            if (
                self._disposed
                or not _qobject_alive(self)
                or self._project_generation != project_gen
            ):
                return
            if isinstance(payload, tuple) and len(payload) == 5:
                lufs, lra, grid, key_an, phrases = payload
                self._apply_track_analysis_result(tid, lufs, lra, grid, key_an, phrases)

        def _on_err(err_obj: object) -> None:
            if (
                not self._disposed
                and _qobject_alive(self)
                and self._project_generation == project_gen
            ):
                self.statusBar().showMessage(f"Track analysis failed: {err_obj}", 5000)

        def _on_done() -> None:
            if handle_box and handle_box[0] in self._active_import_handles:
                self._active_import_handles.remove(handle_box[0])
            if not self._active_import_handles and not self._disposed and _qobject_alive(self):
                self._status_progress_bar.setVisible(False)

        handle = _launch_background_task(
            _work,
            on_ok=_on_ok,
            on_err=_on_err,
            on_done=_on_done,
            name="mashup-track-analyze",
        )
        handle_box.append(handle)
        self._active_import_handles.append(handle)
        return True

    def import_audio_file_to_timeline(
        self,
        audio_path: Path,
        *,
        stem_kind: StemKind = StemKind.FULL_MIX,
        timeline_offset_frames: int | None = None,
    ) -> StemClip | None:
        """Decode audio, run MIR analysis + RGB mipmap build, persist in store, and add clip."""
        if self._disposed:
            return None
        target_sr = self._timeline_widget.manifest.sample_rate_hz
        try:
            decoded = decode_audio_file(audio_path, target_sample_rate_hz=target_sr)
            stereo_audio = _to_stereo_export_f32(decoded.audio, label=audio_path.name)
        except (MashupStudioError, OSError, ValueError) as err:
            self.statusBar().showMessage(f"Audio import failed: {err}", 5000)
            return None

        lufs, lra, beat_grid, key_analysis, phrases = self._analyze_audio_metadata(
            stereo_audio, decoded.sample_rate_hz
        )

        track = SourceTrackRef(
            track_id=f"track-{decoded.source_sha256[:8]}",
            audio_sha256=decoded.source_sha256,
            original_filename=audio_path.name,
            duration_frames=int(stereo_audio.shape[0]),
            sample_rate_hz=decoded.sample_rate_hz,
            channels=2,
            integrated_lufs=lufs,
            loudness_range_lu=lra,
            beat_grid=beat_grid,
            key_analysis=key_analysis,
            phrases=phrases,
            source_path=str(audio_path.resolve()),
        )
        if self._store is not None and not self._store.is_closed:
            with contextlib.suppress(MashupStudioError):
                rec = self._store.upsert_track(track)
                self._library_dock.model.upsert_record(rec)
                self._library_dock.update_count_label()
        else:
            self._library_dock.model.upsert_record(track)
            self._library_dock.update_count_label()

        import_gain_db = _compute_import_gain_db(
            track.integrated_lufs,
            self._timeline_widget.manifest.mixing_reference_lufs,
        )
        clip = self.add_track_to_timeline(
            track,
            stem_kind=stem_kind,
            timeline_offset_frames=timeline_offset_frames,
            gain_db=import_gain_db,
            bind_cached_mipmap=False,
            rehydrate_from_disk=False,
        )
        self._track_source_paths[clip.track_id] = audio_path
        self.register_track_stem_audio(clip.track_id, clip.stem_kind, stereo_audio)
        self.register_clip_audio(clip.clip_id, stereo_audio)
        resolved_track = self._timeline_widget.state.track_by_id(clip.track_id) or track
        self._build_and_bind_track_mipmap(resolved_track, clip.stem_kind, stereo_audio)
        bpm_s = f"{beat_grid.nominal_bpm:.1f} BPM" if beat_grid is not None else "Unanalyzed BPM"
        key_s = key_analysis.camelot.code if key_analysis is not None else "No Key"
        self.statusBar().showMessage(
            f"Imported {audio_path.name} ({bpm_s} · {key_s} · {_format_lufs_display(lufs)} · "
            f"Trim {import_gain_db:+.1f} dB).",
            4500,
        )
        return clip

    # -- Audio Rehydration & Relinking for Saved Projects --

    def _rehydrate_manifest_audio(self, manifest: MashupProjectManifest) -> list[str]:
        """Reload audio buffers from ``track.source_path`` and cached stems for ``manifest``."""
        missing_tracks: list[str] = []
        tracks_by_id = {t.track_id: t for t in manifest.tracks}
        store_by_sha: dict[str, SourceTrackRef] = {}
        if self._store is not None and not self._store.is_closed:
            for trk in manifest.tracks:
                with contextlib.suppress(MashupStudioError):
                    rec = self._store.get_track(trk.audio_sha256)
                    if rec is not None:
                        store_by_sha[trk.audio_sha256] = rec

        # 1. Reload any cached separated stems referenced by clip.stem_cache_key
        stem_cache_store: DiskStemCacheStore | None = None
        with contextlib.suppress(OSError, MashupStudioError):
            layout = self._directory_provider.resolve()
            if layout.cache_dir.is_dir():
                stem_cache_store = DiskStemCacheStore(cache_dir=layout.cache_dir)

        for clip in manifest.clips:
            if clip.stem_cache_key is None or stem_cache_store is None:
                continue
            if not stem_cache_store.contains(clip.stem_cache_key):
                continue
            try:
                mm = stem_cache_store.open_memmap(clip.stem_cache_key)
                try:
                    arr = _to_stereo_export_f32(np.array(mm, copy=True), label=clip.stem_kind.value)
                finally:
                    mm_obj = getattr(mm, "_mmap", None)
                    del mm
                    if mm_obj is not None:
                        with contextlib.suppress(Exception):
                            mm_obj.close()
                self.register_track_stem_audio(clip.track_id, clip.stem_kind, arr)
                self.register_clip_audio(clip.clip_id, arr)
                clip_trk = tracks_by_id.get(clip.track_id)
                if (
                    clip_trk is not None
                    and (clip.track_id, clip.stem_kind) not in self._bound_mipmaps
                ):
                    self._build_and_bind_track_mipmap(clip_trk, clip.stem_kind, arr)
            except (OSError, ValueError, MashupStudioError):
                continue

        # 2. Reload source audio from track.source_path (or SQLite fallback source_path)
        for trk in manifest.tracks:
            candidate_str = trk.source_path
            if candidate_str is None:
                stored = store_by_sha.get(trk.audio_sha256)
                if stored is not None:
                    candidate_str = stored.source_path
            src_path = Path(candidate_str) if candidate_str else None
            track_clips = [c for c in manifest.clips if c.track_id == trk.track_id]

            if src_path is not None and src_path.is_file():
                try:
                    decoded = decode_audio_file(
                        src_path,
                        target_sample_rate_hz=manifest.sample_rate_hz,
                    )
                    stereo = _to_stereo_export_f32(decoded.audio, label=src_path.name)
                    self._track_source_paths[trk.track_id] = src_path
                    missing_cached_stems = False
                    for clip in track_clips:
                        existing = self._lookup_source_audio_for_clip(clip, manifest)
                        if clip.stem_cache_key is not None:
                            if existing is None:
                                # Separated stem cache evicted: do NOT bind FULL_MIX onto each
                                # stem lane (which would stack +12 dB duplicate mix!). FULL_MIX
                                # is loaded below so user can immediately re-run Separate Stems.
                                missing_cached_stems = True
                                continue
                            if clip.clip_id not in self._clip_audio_buffers:
                                self.register_clip_audio(clip.clip_id, existing)
                            if (clip.track_id, clip.stem_kind) not in self._bound_mipmaps:
                                self._build_and_bind_track_mipmap(trk, clip.stem_kind, existing)
                            continue
                        clip_audio = stereo if existing is None else existing
                        if (clip.track_id, clip.stem_kind) not in self._track_stem_audio_buffers:
                            self.register_track_stem_audio(
                                clip.track_id, clip.stem_kind, clip_audio
                            )
                        if clip.clip_id not in self._clip_audio_buffers:
                            self.register_clip_audio(clip.clip_id, clip_audio)
                        if (clip.track_id, clip.stem_kind) not in self._bound_mipmaps:
                            self._build_and_bind_track_mipmap(trk, clip.stem_kind, clip_audio)
                    if (trk.track_id, StemKind.FULL_MIX) not in self._track_stem_audio_buffers:
                        self.register_track_stem_audio(trk.track_id, StemKind.FULL_MIX, stereo)
                    if missing_cached_stems:
                        missing_tracks.append(
                            f"{trk.original_filename} "
                            "(cached stems missing — re-run Separate Stems)"
                        )
                except (MashupStudioError, OSError, ValueError):
                    if any(
                        self._lookup_source_audio_for_clip(c, manifest) is None for c in track_clips
                    ):
                        missing_tracks.append(trk.original_filename)
            else:
                if any(
                    self._lookup_source_audio_for_clip(c, manifest) is None for c in track_clips
                ):
                    missing_tracks.append(trk.original_filename)

        return missing_tracks

    def relink_track_audio(self, track_id: str, new_path: Path) -> bool:
        """Relink ``track_id`` to a moved/relocated media file on disk and reload audio/mipmaps."""
        if self._disposed:
            return False
        manifest = self._timeline_widget.manifest
        track = self._timeline_widget.state.track_by_id(track_id)
        if track is None or not new_path.is_file():
            self.statusBar().showMessage(f"Cannot relink {track_id}: file not found.", 4000)
            return False

        try:
            decoded = decode_audio_file(new_path, target_sample_rate_hz=manifest.sample_rate_hz)
            stereo = _to_stereo_export_f32(decoded.audio, label=new_path.name)
        except (MashupStudioError, OSError, ValueError) as err:
            self.statusBar().showMessage(f"Failed to decode {new_path.name}: {err}", 5000)
            return False

        sha_mismatch = decoded.source_sha256 != track.audio_sha256
        resolved_str = str(new_path.resolve())
        actual_frames = max(1, int(stereo.shape[0]))
        resampled_track = _resample_track_metadata_to_sample_rate(
            track,
            manifest.sample_rate_hz,
            actual_duration_frames=actual_frames,
        )
        updated_track = replace(resampled_track, source_path=resolved_str)
        new_tracks = tuple(updated_track if t.track_id == track_id else t for t in manifest.tracks)
        new_clips = _clamp_clips_to_track_duration(manifest.clips, track_id, actual_frames)

        updated_manifest = replace(manifest, tracks=new_tracks, clips=new_clips)
        self._commit_manifest_edit(updated_manifest, f"Relink audio ({new_path.name})")
        if self._store is not None and not self._store.is_closed:
            with contextlib.suppress(MashupStudioError):
                rec = self._store.upsert_track(updated_track)
                self._library_dock.model.upsert_record(rec)

        self._track_source_paths[track_id] = new_path.resolve()
        self.register_track_stem_audio(track_id, StemKind.FULL_MIX, stereo)
        missing_cached_stems = False
        for clip in updated_manifest.clips:
            if clip.track_id != track_id:
                continue
            if clip.stem_cache_key is not None:
                if self._lookup_source_audio_for_clip(clip, updated_manifest) is None:
                    missing_cached_stems = True
                continue
            self.register_track_stem_audio(clip.track_id, clip.stem_kind, stereo)
            self.register_clip_audio(clip.clip_id, stereo)
            self._build_and_bind_track_mipmap(
                updated_track,
                clip.stem_kind,
                stereo,
                force_rebuild=sha_mismatch,
                source_digest=(
                    decoded.source_sha256 if sha_mismatch else updated_track.audio_sha256
                ),
            )

        self._timeline_widget.request_draw()
        warn_parts: list[str] = []
        if sha_mismatch:
            warn_parts.append("file checksum differs from original track")
        if missing_cached_stems:
            warn_parts.append("cached separated stems missing — re-run Separate Stems")
        warn_suffix = f" (warning: {'; '.join(warn_parts)})" if warn_parts else ""
        self.statusBar().showMessage(
            f"Relinked {track.original_filename} \u2192 {new_path.name}{warn_suffix}.",
            5500,
        )
        return True

    def relink_missing_audio_dialog(self, track_id: str | None = None) -> int:
        """Interactively prompt to locate missing source audio files for project tracks."""
        manifest = self._timeline_widget.manifest
        candidates: list[SourceTrackRef] = []
        if track_id is not None:
            trk = self._timeline_widget.state.track_by_id(track_id)
            if trk is not None:
                candidates.append(trk)
        else:
            for trk in manifest.tracks:
                clips = [c for c in manifest.clips if c.track_id == trk.track_id]
                missing_mem = any(
                    self._lookup_source_audio_for_clip(c, manifest) is None for c in clips
                )
                missing_disk = trk.source_path is None or not Path(trk.source_path).is_file()
                if missing_mem or (clips and missing_disk):
                    candidates.append(trk)

        if not candidates:
            self.statusBar().showMessage("All project tracks already have audio loaded.", 3500)
            return 0

        relinked = 0
        for trk in candidates:
            start_dir = (
                str(Path(trk.source_path).parent)
                if trk.source_path
                else (str(self._project_path.parent) if self._project_path else "")
            )
            picked, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                f"Locate Audio File for '{trk.original_filename}'",
                start_dir,
                "Audio Files (*.wav *.flac *.aiff *.aif *.ogg *.mp3 *.m4a *.aac *.mp4);;"
                "All Files (*)",
            )
            if not picked:
                continue
            if self.relink_track_audio(trk.track_id, Path(picked)):
                relinked += 1
        return relinked

    # -- .mashup Project File Operations --

    def new_project(self, *, title: str = "Untitled Mashup") -> MashupProjectManifest:
        """Reset workspace to a clean Track-B empty project."""
        self._project_generation += 1
        self._suppress_dirty = True
        try:
            self.stop_playback()
            self._transport_dock.finish_active_slider_transactions()
            self._timeline_widget.set_loop_region(0, 0, enabled=False)
            self._timeline_workspace.toast_overlay.dismiss()
            self._pending_loop_seek_target = None
            self._pending_loop_seek_end = None
            self._clear_mixer_lanes()
            manifest = create_default_project_manifest(title=title)
            self._ensure_mixer_sample_rate(manifest.sample_rate_hz)
            self._release_project_mipmaps()
            self._project_path = None
            self._clip_audio_buffers.clear()
            self._track_stem_audio_buffers.clear()
            self._track_source_paths.clear()
            self._timeline_widget.controller.set_selected_clip(None)
            self._timeline_widget.set_manifest(manifest, reset_undo=True, record_undo=False)
            self._timeline_widget.zoom_to_fit()
        finally:
            self._suppress_dirty = False
        self._is_dirty = False
        self._update_window_title()
        self.statusBar().showMessage("Created new mashup project.", 3000)
        return manifest

    def open_project(self, path: Path) -> bool:
        """Load a non-destructive ``.mashup`` manifest and rehydrate source audio/mipmaps."""
        try:
            loaded = self._manifest_store.load(path)
        except ManifestSerializationError as err:
            self.statusBar().showMessage(f"Failed to open {path.name}: {err}", 6000)
            return False

        self._project_generation += 1
        self._suppress_dirty = True
        try:
            self.stop_playback()
            self._transport_dock.finish_active_slider_transactions()
            self._timeline_widget.set_loop_region(0, 0, enabled=False)
            self._timeline_workspace.toast_overlay.dismiss()
            self._pending_loop_seek_target = None
            self._pending_loop_seek_end = None
            self._clear_mixer_lanes()
            self._ensure_mixer_sample_rate(loaded.sample_rate_hz)
            self._release_project_mipmaps()
            self._project_path = path
            self._clip_audio_buffers.clear()
            self._track_stem_audio_buffers.clear()
            self._track_source_paths.clear()
            self._timeline_widget.controller.set_selected_clip(None)
            self._timeline_widget.set_manifest(loaded, reset_undo=True, record_undo=False)
            self._bind_cached_mipmaps_for_manifest(loaded)
            missing_audio = self._rehydrate_manifest_audio(loaded)
            if loaded.clips:
                first_cid = loaded.clips[0].clip_id
                self._timeline_widget.controller.set_selected_clip(first_cid)
                self._timeline_widget.clip_selected.emit(first_cid)
            self._timeline_widget.zoom_to_fit()
            self._refresh_all_views(loaded)
        finally:
            self._suppress_dirty = False
        self._is_dirty = False
        self._update_window_title()
        if missing_audio:
            self.statusBar().showMessage(
                f"Opened {path.name} — missing audio for {len(missing_audio)} track(s): "
                f"{', '.join(missing_audio[:3])} (use File \u2192 Relink Missing Audio...).",
                7000,
            )
        else:
            self.statusBar().showMessage(f"Opened project: {path.name}", 4000)
        return True

    def open_project_dialog(self) -> bool:
        if not self._confirm_discard_unsaved_changes("opening another project"):
            return False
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
        manifest_to_save = self._timeline_widget.manifest
        # Ensure any in-memory resolved source paths are embedded before saving
        if self._track_source_paths:
            patched_tracks = tuple(
                (
                    replace(t, source_path=str(self._track_source_paths[t.track_id].resolve()))
                    if t.source_path is None and t.track_id in self._track_source_paths
                    else t
                )
                for t in manifest_to_save.tracks
            )
            if patched_tracks != manifest_to_save.tracks:
                manifest_to_save = replace(manifest_to_save, tracks=patched_tracks)
                self._suppress_dirty = True
                try:
                    self._timeline_widget.set_manifest(
                        manifest_to_save, reset_undo=False, record_undo=False
                    )
                finally:
                    self._suppress_dirty = False
        try:
            self._manifest_store.save(manifest_to_save, target)
        except ManifestSerializationError as err:
            self.statusBar().showMessage(f"Failed to save {target.name}: {err}", 6000)
            return False
        self._project_path = target
        self._is_dirty = False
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

    # -- Stem Separation Dialog & 4-Stem Lane Integration --

    def _resolve_track_mix_audio(self, track_id: str) -> NDArray[np.float32] | None:
        """Resolve stereo mix audio in memory for ``track_id`` (Full Mix or summed stems)."""
        full = self._track_stem_audio_buffers.get((track_id, StemKind.FULL_MIX))
        if full is not None:
            return _to_stereo_export_f32(full, label="full_mix")

        manifest = self._timeline_widget.manifest
        track_clips = [c for c in manifest.clips if c.track_id == track_id]
        for clip in track_clips:
            if clip.stem_kind is StemKind.FULL_MIX:
                buf = self._clip_audio_buffers.get(clip.clip_id)
                if buf is not None:
                    return _to_stereo_export_f32(buf, label="clip_full_mix")

        # Sum available stem buffers on this track (e.g. demo showcase tracks)
        stem_arrays: list[NDArray[np.float32]] = []
        seen_kinds: set[StemKind] = set()
        for clip in track_clips:
            if clip.stem_kind in seen_kinds:
                continue
            buf = self._lookup_source_audio_for_clip(clip, manifest)
            if buf is not None:
                seen_kinds.add(clip.stem_kind)
                stem_arrays.append(_to_stereo_export_f32(buf, label=clip.stem_kind.value))
        if not stem_arrays:
            return None
        max_len = max(int(a.shape[0]) for a in stem_arrays)
        acc = np.zeros((max_len, 2), dtype=np.float64)
        for arr in stem_arrays:
            acc[: int(arr.shape[0])] += arr.astype(np.float64)
        return np.ascontiguousarray(acc, dtype=np.float32)

    def _apply_separated_stems_to_track(
        self,
        track_id: str,
        stems: Mapping[StemKind, NDArray[np.float32]],
        model_id: str = "",
        stem_cache_keys: Mapping[StemKind, StemCacheKey] | None = None,
        *,
        precomputed_mipmap_paths: Mapping[StemKind, Path] | None = None,
        precomputed_phrases: tuple[PhraseSegment, ...] | None = None,
    ) -> list[StemClip]:
        """Replace/update ``track_id`` clips with separated stem lanes and bind RGB mipmaps."""
        if self._disposed or not stems:
            return []
        manifest = self._timeline_widget.manifest
        track = self._timeline_widget.state.track_by_id(track_id)
        if track is None:
            return []

        existing_for_track = [c for c in manifest.clips if c.track_id == track_id]
        template_clip = existing_for_track[0] if existing_for_track else None
        pitch_template = (
            next(
                (
                    c
                    for c in existing_for_track
                    if c.stem_kind is not StemKind.DRUMS and c.pitch_shift != PitchShiftSpec()
                ),
                None,
            )
            or next((c for c in existing_for_track if c.pitch_shift != PitchShiftSpec()), None)
            or next((c for c in existing_for_track if c.stem_kind is not StemKind.DRUMS), None)
            or template_clip
        )
        base_offset = template_clip.timeline_offset_frames if template_clip is not None else 0
        base_gain_db = template_clip.gain_db if template_clip is not None else 0.0
        base_pitch = pitch_template.pitch_shift if pitch_template is not None else PitchShiftSpec()
        base_time_map = template_clip.time_map if template_clip is not None else ()
        base_in = template_clip.source_in_frame if template_clip is not None else 0
        base_out = template_clip.source_out_frame if template_clip is not None else None

        # Replace FULL_MIX and any prior conflicting stem partition on this track so
        # re-separating (e.g. 4-stem <-> 2-stem or LEAD_VOCALS -> VOCALS+INST) never
        # leaves duplicate instrumental or vocal clips stacking at +6 dB.
        superseded_kinds: set[StemKind] = set(stems.keys()) | {StemKind.FULL_MIX}
        if StemKind.INSTRUMENTAL in stems:
            superseded_kinds |= {
                StemKind.DRUMS,
                StemKind.BASS,
                StemKind.OTHER,
                StemKind.GUITAR,
                StemKind.KEYS,
            }
        if any(
            k in stems
            for k in (StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.GUITAR, StemKind.KEYS)
        ):
            superseded_kinds.add(StemKind.INSTRUMENTAL)
        if any(k in stems for k in VOCAL_STEM_KINDS):
            superseded_kinds |= set(VOCAL_STEM_KINDS)

        kept_clips = [
            c
            for c in manifest.clips
            if not (c.track_id == track_id and c.stem_kind in superseded_kinds)
        ]
        used_ids: set[str] = {c.clip_id for c in kept_clips}

        stem_order = [k for k in FOUR_STEM_ORDER if k in stems] + [
            k for k in stems if k not in FOUR_STEM_ORDER
        ]
        created_clips: list[StemClip] = []
        for skind in stem_order:
            arr = _to_stereo_export_f32(stems[skind], label=skind.value)
            max_frames = min(track.duration_frames, int(arr.shape[0]))
            if max_frames <= 0:
                continue
            resolved_in = base_in if 0 <= base_in < max_frames else 0
            resolved_out = (
                min(base_out, max_frames)
                if base_out is not None and base_out > resolved_in
                else max_frames
            )
            clip_span = resolved_out - resolved_in
            valid_time_map = (
                base_time_map
                if (
                    base_time_map
                    and all(0 <= anchor.source_frame <= clip_span for anchor in base_time_map)
                )
                else ()
            )
            # DRUMS must NEVER inherit melodic pitch transposition (P1-1)!
            clip_pitch = PitchShiftSpec() if skind is StemKind.DRUMS else base_pitch
            # Only attach stem_cache_key when source_audio_sha256 matches track.audio_sha256 (C5)
            raw_key = stem_cache_keys.get(skind) if stem_cache_keys is not None else None
            valid_key = (
                raw_key
                if (raw_key is not None and raw_key.source_audio_sha256 == track.audio_sha256)
                else None
            )
            new_clip = create_clip_for_track(
                track,
                stem_kind=skind,
                timeline_offset_frames=base_offset,
                existing_clip_ids=used_ids,
            )
            new_clip = replace(
                new_clip,
                source_in_frame=resolved_in,
                source_out_frame=resolved_out,
                gain_db=base_gain_db,
                pitch_shift=clip_pitch,
                time_map=valid_time_map,
                stem_cache_key=valid_key,
            )
            used_ids.add(new_clip.clip_id)
            created_clips.append(new_clip)
            self.register_track_stem_audio(track_id, skind, arr)
            self.register_clip_audio(new_clip.clip_id, arr)
            pre_path = (
                precomputed_mipmap_paths.get(skind)
                if precomputed_mipmap_paths is not None
                else None
            )
            bound_pre = False
            if pre_path is not None and pre_path.is_file():
                with contextlib.suppress(MashupStudioError, OSError):
                    mm = MemoryMappedMipmap.open(pre_path)
                    self._bind_owned_track_stem_mipmap(track.track_id, skind, mm)
                    bound_pre = True
            if not bound_pre:
                self._build_and_bind_track_mipmap(track, skind, arr)

        if not created_clips:
            return []

        # Use off-thread precomputed 4-stem phrases when supplied (M9); otherwise compute
        updated_tracks = manifest.tracks
        new_phrases = (
            precomputed_phrases
            if precomputed_phrases is not None
            else _segment_four_stem_phrases_off_thread(track, stems)
        )
        if new_phrases:
            updated_track = replace(track, phrases=new_phrases)
            updated_tracks = tuple(
                updated_track if t.track_id == track_id else t for t in manifest.tracks
            )
            if self._store is not None and not self._store.is_closed:
                with contextlib.suppress(MashupStudioError):
                    rec = self._store.upsert_track(updated_track)
                    self._library_dock.model.upsert_record(rec)

        updated_manifest = replace(
            manifest,
            tracks=updated_tracks,
            clips=(*kept_clips, *created_clips),
        )
        label = (
            f"Separate stems ({track.original_filename}, {model_id})"
            if model_id
            else f"Separate stems ({track.original_filename})"
        )
        self._transport_dock.finish_active_slider_transactions()
        ctrl = self._timeline_widget.controller
        if ctrl.undo_stack.in_transaction:
            self._timeline_widget.commit_edit_transaction()
        self._timeline_widget.begin_edit_transaction(label)
        self._timeline_widget.set_manifest(updated_manifest, reset_undo=False, record_undo=False)
        self._timeline_widget.set_track_lane_mode(
            track_id, LaneDisplayMode.EXPANDED_STACKED, record_undo=False
        )
        self._timeline_widget.commit_edit_transaction()
        self._timeline_widget.controller.set_selected_clip(created_clips[0].clip_id)
        self._timeline_widget.clip_selected.emit(created_clips[0].clip_id)
        self._timeline_widget.request_draw()
        self.statusBar().showMessage(
            f"Separated {len(created_clips)} stem lanes for {track.original_filename}.",
            5000,
        )
        return created_clips

    def create_stem_separation_dialog(
        self,
        track_id: str | None = None,
        *,
        separator: SubprocessStemSeparator | None = None,
    ) -> StemSeparationDialog | None:
        """Construct a :class:`StemSeparationDialog` for ``track_id`` (or active track)."""
        resolved_tid = track_id if track_id is not None else self._active_track_id()
        if resolved_tid is None:
            self.statusBar().showMessage(
                "Load or select a track before running stem separation.", 4000
            )
            return None
        track = self._timeline_widget.state.track_by_id(resolved_tid)
        if track is None:
            self.statusBar().showMessage("Selected track not found in manifest.", 4000)
            return None
        mix_audio = self._resolve_track_mix_audio(resolved_tid)
        if mix_audio is None:
            self.statusBar().showMessage(
                f"No audio buffer loaded in memory for {track.original_filename}.", 4000
            )
            return None

        cache_dir: Path | None = None
        mipmap_cache_dir: Path | None = None
        with contextlib.suppress(OSError, MashupStudioError):
            layout = self._directory_provider.resolve()
            layout.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_dir = layout.cache_dir
            layout.mipmaps_cache_dir.mkdir(parents=True, exist_ok=True)
            mipmap_cache_dir = layout.mipmaps_cache_dir

        def _open_mm() -> ModelManager:
            self.open_model_manager()
            return self._model_manager

        project_gen = self._project_generation
        dlg = StemSeparationDialog(
            track,
            mix_audio,
            self._model_manager,
            source_file_path=self._track_source_paths.get(resolved_tid),
            cache_dir=cache_dir,
            mipmap_cache_dir=mipmap_cache_dir,
            separator=separator,
            open_model_manager_callback=_open_mm,
            parent=self,
        )

        def _on_sep_completed(tid: str, stems_obj: object, mid: str) -> None:
            if self._disposed or self._project_generation != project_gen:
                return
            if not isinstance(stems_obj, dict):
                return
            self._apply_separated_stems_to_track(
                tid,
                stems_obj,
                mid,
                stem_cache_keys=dlg._last_stem_keys,
                precomputed_mipmap_paths=dlg._last_mipmap_paths,
                precomputed_phrases=dlg._last_phrases,
            )

        dlg.separation_completed.connect(_on_sep_completed)
        return dlg

    def open_stem_separation_dialog(
        self,
        track_id: str | None = None,
        *,
        separator: SubprocessStemSeparator | None = None,
    ) -> int:
        """Open the modal :class:`StemSeparationDialog` and clean up with ``deleteLater()``."""
        dlg = self.create_stem_separation_dialog(track_id, separator=separator)
        if dlg is None:
            return int(QtWidgets.QDialog.DialogCode.Rejected)
        try:
            return int(dlg.exec())
        finally:
            dlg.deleteLater()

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
        async_export: bool = False,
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
            snapshot_provider=(self._snapshot_export_inputs if audio_provider is None else None),
            masterer=masterer,
            stem_muxer=stem_muxer,
            export_runner=export_runner,
            file_picker=file_picker,
            async_export=async_export,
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
            async_export=True,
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
        try:
            result = dlg.exec()
            self._model_manager = dlg.model_manager
            self._refresh_status_telemetry(self._timeline_widget.manifest)
            return int(result)
        finally:
            dlg.deleteLater()

    def create_shortcuts_dialog(self) -> StudioShortcutsDialog:
        """Construct the studio keyboard shortcuts & timeline gestures reference dialog."""
        return StudioShortcutsDialog(parent=self)

    def open_shortcuts_dialog(self) -> int:
        dlg = self.create_shortcuts_dialog()
        try:
            return int(dlg.exec())
        finally:
            dlg.deleteLater()

    # -- Loop Playback, Focus Mode, Quick EQ Presets, & Studio Command Palette (Ctrl+K) --

    @property
    def is_focus_mode(self) -> bool:
        return self._focus_mode

    def set_loop_enabled(self, enabled: bool) -> bool:
        if self._disposed:
            return False
        self._pending_loop_seek_target = None
        self._pending_loop_seek_end = None
        flag = self._timeline_widget.set_loop_enabled(bool(enabled))
        self._transport_dock.set_loop_enabled(flag)
        self._refresh_status_telemetry(self._timeline_widget.manifest)
        self._timeline_workspace.sync_minimap()
        return flag

    def _on_loop_region_changed(self, enabled: bool, _start_frame: int, _end_frame: int) -> None:
        self._pending_loop_seek_target = None
        self._pending_loop_seek_end = None
        self._transport_dock.set_loop_enabled(bool(enabled))
        self._refresh_status_telemetry(self._timeline_widget.manifest)

    def _on_phrase_loop_requested(self, start_frame: int, end_frame: int) -> None:
        # playhead_scrubbed(start_frame) already seeks the mixer & updates anchors (L9)
        sr = max(1, self._timeline_widget.manifest.sample_rate_hz)
        dur_s = float(max(0, end_frame - start_frame)) / float(sr)
        self._timeline_workspace.show_toast(
            f"Looping phrase ({dur_s:.1f}s) · press L to toggle",
            severity="info",
        )

    def set_focus_mode(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag == self._focus_mode:
            return
        self._focus_mode = flag
        if flag:
            self._pre_focus_dock_visibility = (
                self._library_dock.isVisible(),
                self._harmonic_dock.isVisible(),
            )
            self._library_dock.setVisible(False)
            self._harmonic_dock.setVisible(False)
        else:
            lib_vis, harm_vis = self._pre_focus_dock_visibility
            self._library_dock.setVisible(lib_vis)
            self._harmonic_dock.setVisible(harm_vis)
        if hasattr(self, "_act_focus_mode"):
            with QtCore.QSignalBlocker(self._act_focus_mode):
                self._act_focus_mode.setChecked(flag)

    def toggle_focus_mode(self) -> bool:
        self.set_focus_mode(not self._focus_mode)
        return self._focus_mode

    def reset_studio_layout(self) -> None:
        self._focus_mode = False
        self._library_dock.setVisible(True)
        self._harmonic_dock.setVisible(True)
        self._transport_dock.setVisible(True)
        self.resizeDocks(
            [self._library_dock, self._harmonic_dock],
            [336, 304],
            QtCore.Qt.Orientation.Horizontal,
        )
        self.resizeDocks([self._transport_dock], [192], QtCore.Qt.Orientation.Vertical)
        if hasattr(self, "_act_focus_mode"):
            with QtCore.QSignalBlocker(self._act_focus_mode):
                self._act_focus_mode.setChecked(False)

    def apply_eq_preset(self, preset_name: str) -> bool:
        """Apply a one-click DJ isolator macro to the currently selected clip (undoable)."""
        sel_id = self._timeline_widget.state.selected_clip_id
        if sel_id is None:
            return False
        clip = self._timeline_widget.state.clip_by_id(sel_id)
        if clip is None:
            return False
        iso = clip.isolator
        if preset_name == "bass_swap":
            new_iso = replace(iso, low_kill=not iso.low_kill)
            msg = f"Bass Swap ({'LOW KILL ON' if new_iso.low_kill else 'LOW KILL OFF'})"
        elif preset_name == "vocal_clean":
            new_iso = replace(
                iso,
                high_pass_enabled=True,
                high_pass_hz=DEFAULT_VOCAL_HPF_HZ,
                low_gain_db=min(iso.low_gain_db, -3.0),
                low_kill=False,
            )
            msg = "Applied Vocal Clean (100 Hz HPF + -3 dB Low)"
        elif preset_name == "pocket_carve":
            new_iso = replace(iso, vocal_pocket_carve_db=-4.0)
            msg = "Applied Vocal Pocket Carve (-4.0 dB)"
        elif preset_name == "vocal_air":
            new_iso = replace(
                iso,
                high_pass_enabled=True,
                high_pass_hz=DEFAULT_VOCAL_HPF_HZ,
                high_gain_db=3.0,
                high_kill=False,
            )
            msg = "Applied Vocal Air (100 Hz HPF + +3.0 dB High)"
        elif preset_name == "reset_eq":
            new_iso = replace(
                iso,
                low_gain_db=0.0,
                mid_gain_db=0.0,
                high_gain_db=0.0,
                low_kill=False,
                mid_kill=False,
                high_kill=False,
                vocal_pocket_carve_db=0.0,
            )
            msg = "Reset Clip EQ to 0.0 dB"
        else:
            return False
        self._timeline_widget.set_clip_isolator(sel_id, new_iso, record_undo=True)
        self._timeline_workspace.show_toast(msg, severity="info")
        return True

    def build_command_palette_items(self) -> tuple[CommandPaletteItem, ...]:
        """Build full ranked list of static studio commands + dynamic phrase/cue jumps."""
        state = self._timeline_widget.state
        manifest = state.manifest
        sel_id = state.selected_clip_id
        sel_clip = state.clip_by_id(sel_id) if sel_id is not None else None
        has_clip = sel_clip is not None
        badge = self._harmonic_dock.badge_widget.badge_state

        def _run_live_compat_match() -> None:
            live_state = self._timeline_widget.state
            live_badge = HarmonicMatchViewModel.compute_for_manifest(
                live_state.manifest,
                live_state.selected_clip_id,
            )
            if (
                live_badge.has_keys
                and not live_badge.is_unpitched
                and live_badge.selected_clip_id is not None
            ):
                self.apply_clip_pitch_shift(
                    live_badge.selected_clip_id,
                    live_badge.recommended_compatible_shift,
                    None,
                    "Apply Compatible Match",
                )

        items: list[CommandPaletteItem] = [
            CommandPaletteItem(
                "transport.play",
                "Pause Playback" if self._is_playing else "Play Mashup",
                "Transport",
                self.toggle_play_pause,
                shortcut="Space",
                keywords="start stop audio audition",
            ),
            CommandPaletteItem(
                "transport.rtz",
                "Return to Zero (Bar 1)",
                "Transport",
                self.return_to_zero,
                keywords="rewind start beginning",
            ),
            CommandPaletteItem(
                "transport.loop",
                "Disable Loop Brace" if state.loop_enabled else "Enable Loop Brace",
                "Transport",
                lambda: self.set_loop_enabled(not self._timeline_widget.state.loop_enabled),
                shortcut="L",
                keywords="cycle repeat audition region",
            ),
            CommandPaletteItem(
                "transport.mono",
                "Toggle Mono Club Check",
                "Transport",
                lambda: self.set_mono_club_check(
                    not self._timeline_widget.manifest.mono_club_check
                ),
                subtitle="Sum master bus L+R to check PA phase compatibility",
                keywords="phase stereo sum pa club",
            ),
            CommandPaletteItem(
                "timeline.fit",
                "Zoom Timeline to Fit Project",
                "Timeline",
                lambda: self._timeline_widget.zoom_to_fit(),
                shortcut="F",
                keywords="zoom overview frame all",
            ),
            CommandPaletteItem(
                "timeline.sync_bpm",
                f"Sync All Clips to Master BPM ({manifest.master_bpm:.1f} BPM)",
                "Timeline",
                self.sync_clips_to_master_bpm,
                enabled=bool(manifest.clips),
                keywords="tempo warp match beatgrid lock",
            ),
            CommandPaletteItem(
                "timeline.drop_cue",
                "Drop Hot Cue Marker at Playhead",
                "Timeline",
                self.drop_cue_at_playhead,
                shortcut="C",
                keywords="hotcue bookmark rekordbox marker",
            ),
            CommandPaletteItem(
                "timeline.cues",
                "Manage Cue Markers & Rekordbox Hot Cues...",
                "Timeline",
                self.open_cue_markers_dialog,
                keywords="edit cues hotcue loop",
            ),
            CommandPaletteItem(
                "timeline.duplicate",
                "Duplicate Selected Clip",
                "Timeline",
                lambda: self._timeline_widget.duplicate_selected_clip(),
                shortcut="Ctrl+D",
                enabled=has_clip,
                keywords="clone copy stem",
            ),
            CommandPaletteItem(
                "timeline.delete",
                "Remove Selected Clip",
                "Timeline",
                lambda: self._timeline_widget.remove_selected_clip(),
                shortcut="Del",
                enabled=has_clip,
                keywords="delete trash clip",
            ),
            CommandPaletteItem(
                "harmony.compat",
                "Apply Compatible Harmonic Match",
                "Harmony",
                _run_live_compat_match,
                enabled=bool(
                    badge and badge.has_keys and not badge.is_unpitched and badge.selected_clip_id
                ),
                keywords="camelot key pitch shift transpose",
            ),
            CommandPaletteItem(
                "harmony.split",
                "Apply Split-Transposition (Protect Vocal Timbre)",
                "Harmony",
                self.apply_split_transposition,
                enabled=bool(badge and badge.can_apply_split),
                keywords="camelot vocal instrumental split key",
            ),
            CommandPaletteItem(
                "isolator.bass_swap",
                "Toggle Bass Swap (LOW KILL on Selected Clip)",
                "Isolator",
                lambda: self.apply_eq_preset("bass_swap"),
                enabled=has_clip,
                keywords="eq dj kill low sub",
            ),
            CommandPaletteItem(
                "isolator.vocal_clean",
                "Preset: Vocal Clean (100 Hz HPF + -3 dB Low)",
                "Isolator",
                lambda: self.apply_eq_preset("vocal_clean"),
                enabled=has_clip,
                keywords="eq hpf rumble acapella",
            ),
            CommandPaletteItem(
                "isolator.pocket_carve",
                "Preset: Vocal Pocket Carve (-4.0 dB)",
                "Isolator",
                lambda: self.apply_eq_preset("pocket_carve"),
                enabled=has_clip,
                keywords="eq sidechain duck presence mid",
            ),
            CommandPaletteItem(
                "isolator.reset",
                "Reset Selected Clip EQ to 0.0 dB",
                "Isolator",
                lambda: self.apply_eq_preset("reset_eq"),
                enabled=has_clip,
                keywords="flat clear isolator",
            ),
            CommandPaletteItem(
                "stems.separate",
                "Separate Selected Track into ONNX Stems...",
                "Stems",
                self.open_stem_separation_dialog,
                shortcut="Ctrl+Shift+T",
                enabled=bool(manifest.tracks),
                keywords="ai vocals drums bass instrumental demix",
            ),
            CommandPaletteItem(
                "stems.models",
                "Open Track-B SHA-256 Model Manager...",
                "Stems",
                self.open_model_manager,
                keywords="onnx checkpoints download uvr",
            ),
            CommandPaletteItem(
                "project.import",
                "Import Audio File(s)...",
                "Project",
                self.import_audio_dialog,
                shortcut="Ctrl+I",
                keywords="add wav flac mp3 load",
            ),
            CommandPaletteItem(
                "project.export",
                "Export Mastered Mashup & DJ Stems...",
                "Project",
                self.open_export_dialog,
                shortcut="Ctrl+E",
                keywords="render bounce lufs rekordbox xml stem.mp4",
            ),
            CommandPaletteItem(
                "project.save",
                "Save .mashup Project",
                "Project",
                self.save_project,
                shortcut="Ctrl+S",
                keywords="write manifest",
            ),
            CommandPaletteItem(
                "project.demo",
                "Load 4-Stem DJ Mashup Demo Showcase",
                "Project",
                self.load_demo_showcase_interactive,
                keywords="example sample showcase",
            ),
            CommandPaletteItem(
                "view.focus",
                "Exit Timeline Focus Mode" if self._focus_mode else "Enter Timeline Focus Mode",
                "View",
                self.toggle_focus_mode,
                shortcut="Tab",
                subtitle="Hide or restore Track Library & Harmonic Assistant docks",
                keywords="zen panoramic hide panels",
            ),
            CommandPaletteItem(
                "view.reset",
                "Reset Default Studio Dock Layout",
                "View",
                self.reset_studio_layout,
                keywords="restore panels docks",
            ),
            CommandPaletteItem(
                "view.shortcuts",
                "Show Keyboard Shortcuts & Gestures",
                "View",
                self.open_shortcuts_dialog,
                shortcut="F1",
                keywords="help keys cheatsheet",
            ),
        ]

        # Dynamic Jump-to-Phrase commands
        def _make_phrase_jump(start_f: int, end_f: int) -> Callable[[], None]:
            def _jump() -> None:
                self._timeline_widget.set_loop_region(start_f, end_f, enabled=True)
                self.set_playhead_frame(start_f)

            return _jump

        def _make_cue_jump(frame_f: int) -> Callable[[], None]:
            def _jump() -> None:
                self.set_playhead_frame(frame_f)

            return _jump

        ref_track = state.reference_track()
        if ref_track is not None and ref_track.phrases:
            ref_shift = state.reference_clip_offset_frames(ref_track.track_id) + (
                ref_track.beat_grid.slip_offset_frames if ref_track.beat_grid is not None else 0
            )
            for idx, ph in enumerate(ref_track.phrases):
                if ph.end_frame + ref_shift <= 0:
                    continue
                p_start = max(0, ph.start_frame + ref_shift)
                p_end = max(p_start + 1, ph.end_frame + ref_shift)
                lbl = ph.label.value.title()
                items.append(
                    CommandPaletteItem(
                        f"jump.phrase.{idx}",
                        f"Jump & Loop Phrase: {lbl} (Bar {ph.start_bar + 1})",
                        "Jump",
                        _make_phrase_jump(p_start, p_end),
                        subtitle=f"{ph.bar_count} bars · {ph.duration_seconds:.1f}s",
                        keywords=f"phrase section goto {lbl.lower()}",
                    )
                )

        # Dynamic Jump-to-Cue commands (tempo_automation-aware, H14)
        if manifest.cue_markers:
            for cue in manifest.cue_markers:
                target_f = max(
                    0,
                    round(
                        master_beat_to_timeline_frame(
                            cue.position_beats,
                            sample_rate_hz=manifest.sample_rate_hz,
                            master_bpm=manifest.master_bpm,
                            tempo_automation=manifest.tempo_automation,
                        )
                    ),
                )
                items.append(
                    CommandPaletteItem(
                        f"jump.cue.{cue.cue_id}",
                        f"Jump to Cue: {cue.label} (Beat {cue.position_beats:.1f})",
                        "Jump",
                        _make_cue_jump(target_f),
                        keywords=f"hotcue marker {cue.label.lower()}",
                    )
                )

        return tuple(items)

    def create_command_palette_dialog(self) -> StudioCommandPaletteDialog:
        """Construct the ``Ctrl+K`` :class:`StudioCommandPaletteDialog` for this window."""
        dlg = StudioCommandPaletteDialog(self.build_command_palette_items(), parent=self)
        dlg.setStyleSheet(STUDIO_DARK_QSS)
        return dlg

    def open_command_palette(self) -> int:
        dlg = self.create_command_palette_dialog()
        try:
            return int(dlg.exec())
        finally:
            dlg.deleteLater()

    # -- Keyboard Handling & Bullet-Proof Resource Teardown --

    def event(self, event: QtCore.QEvent) -> bool:
        # Intercept bare Tab before Qt focusNextPrevChild() steals it from Focus Mode (M8)
        if (
            event.type() == QtCore.QEvent.Type.KeyPress
            and not getattr(self, "_disposed", True)
            and isinstance(event, QtGui.QKeyEvent)
            and event.key() == QtCore.Qt.Key.Key_Tab
            and event.modifiers() == QtCore.Qt.KeyboardModifier.NoModifier
            and not event.isAutoRepeat()
        ):
            focused = QtWidgets.QApplication.focusWidget()
            is_input = _is_text_or_value_input(focused) or isinstance(
                focused,
                (QtWidgets.QAbstractItemView, QtWidgets.QAbstractButton),
            )
            if not is_input:
                self.toggle_focus_mode()
                event.accept()
                return True
        return super().event(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if not self._disposed:
            key = event.key()
            mods = event.modifiers()
            if key == QtCore.Qt.Key.Key_Escape and (
                self._transport_dock.has_active_slider_transaction()
                or self._timeline_widget.controller.undo_stack.in_transaction
            ):
                self._on_slider_txn_cancelled()
                event.accept()
                return

            focused = QtWidgets.QApplication.focusWidget()
            is_input = _is_text_or_value_input(focused) or isinstance(
                focused,
                (QtWidgets.QAbstractItemView, QtWidgets.QAbstractButton),
            )
            if (
                not is_input
                and mods == QtCore.Qt.KeyboardModifier.NoModifier
                and not event.isAutoRepeat()
            ):
                if key == QtCore.Qt.Key.Key_Space and focused is not self._timeline_widget:
                    self.toggle_play_pause()
                    event.accept()
                    return
                if key == QtCore.Qt.Key.Key_L:
                    self.set_loop_enabled(not self._timeline_widget.state.loop_enabled)
                    event.accept()
                    return
                if key == QtCore.Qt.Key.Key_C:
                    self.drop_cue_at_playhead()
                    event.accept()
                    return
                if key == QtCore.Qt.Key.Key_F:
                    self._timeline_widget.zoom_to_fit()
                    event.accept()
                    return
                if key == QtCore.Qt.Key.Key_Tab:
                    self.toggle_focus_mode()
                    event.accept()
                    return
                if key in (QtCore.Qt.Key.Key_M, QtCore.Qt.Key.Key_S):
                    sel_id = self._timeline_widget.state.selected_clip_id
                    sel_clip = (
                        self._timeline_widget.state.clip_by_id(sel_id)
                        if sel_id is not None
                        else None
                    )
                    if sel_clip is not None:
                        if key == QtCore.Qt.Key.Key_M:
                            self._timeline_widget.set_clip_mix_state(
                                sel_clip.clip_id, muted=not sel_clip.muted, record_undo=True
                            )
                        else:
                            self._timeline_widget.set_clip_mix_state(
                                sel_clip.clip_id, solo=not sel_clip.solo, record_undo=True
                            )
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
        with contextlib.suppress(Exception):
            self._timeline_workspace.toast_overlay.dismiss()

        # 1b. Wait briefly for active daemon import workers; never blocks or SIGABRTs on teardown
        for handle in list(self._active_import_handles):
            handle.join_briefly(0.25)
        self._active_import_handles.clear()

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

        # 5. Close owned MemoryMappedMipmap file handles, temp dirs, and cached export buffers
        self._bound_mipmaps.clear()
        self._track_source_paths.clear()
        for mm in self._owned_mipmaps:
            with contextlib.suppress(Exception):
                mm.close()
        self._owned_mipmaps.clear()
        if self._demo_temp_dir is not None:
            with contextlib.suppress(Exception):
                self._demo_temp_dir.cleanup()
            self._demo_temp_dir = None
        for tmp_dir in self._temp_dirs:
            with contextlib.suppress(Exception):
                tmp_dir.cleanup()
        self._temp_dirs.clear()
        self._clip_audio_buffers.clear()
        self._track_stem_audio_buffers.clear()

        # 6. Close owned SQLite TrackAnalysisStore
        if self._owns_store and self._store is not None:
            with contextlib.suppress(Exception):
                self._store.close()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if not self._confirm_discard_unsaved_changes("closing Mashup Studio"):
            event.ignore()
            return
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
        overlay = window.timeline_workspace.empty_state_overlay
        if overlay.isVisible():
            overlay_pos = overlay.mapTo(window, QtCore.QPoint(0, 0))
            overlay.render(
                painter,
                overlay_pos,
                QtGui.QRegion(),
                QtWidgets.QWidget.RenderFlag.DrawChildren,
            )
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
    "CueMarkersDialog",
    "DemoShowcaseWorkspace",
    "EmptyWorkspaceOverlay",
    "ExportMashupDialog",
    "HarmonicMatchBadgeWidget",
    "HarmonicMatchDock",
    "MashupMainWindow",
    "ModelManagerDialog",
    "StemSeparationDialog",
    "StudioProxyStyle",
    "StudioShortcutsDialog",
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
