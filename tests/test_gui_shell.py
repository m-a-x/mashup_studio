"""Comprehensive headless-Qt + real-WebGPU tests for Phase 5 Step 3 GUI shell.

Zero mocks replacing PySide6 widgets, Qt models, or WebGPU shaders: tests run
against a real ``QApplication`` (``QT_QPA_PLATFORM=offscreen``), real
``TrackAnalysisStore`` SQLite databases, real ``ModelManager`` SHA-256 verification,
real ``MashupMixer`` C++ DSP state, real ``BesselRgbMipmapBuilder`` pyramids, and
real ``WaveformTimelineWidget`` / ``wgpu`` rendering.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile
from PySide6 import QtCore, QtGui, QtWidgets

from mashup_studio.app import main as app_main
from mashup_studio.contracts import (
    DEFAULT_SAMPLE_RATE_HZ,
    DEFAULT_VOCAL_HPF_HZ,
    AppDirectoryLayout,
    BeatGrid,
    BeatMarker,
    BpmRangePreset,
    CamelotKey,
    CamelotRing,
    CueKind,
    ExportAudioFormat,
    GainEnvelopePoint,
    IsolatorEnvelopePoint,
    IsolatorSettings,
    KeyAnalysis,
    KeyCandidate,
    KeyProfile,
    LicenseTrack,
    MashupProjectManifest,
    ModelCheckpointRef,
    ModelLicenseTier,
    PhraseLabel,
    PhraseSegment,
    PitchShiftSpec,
    SourceTrackRef,
    StemCacheKey,
    StemClip,
    StemKind,
    StemSeparationParams,
    StretchQualityMode,
    TempoAutomationPoint,
    VocalShiftTier,
    WarpAnchor,
    net_semitone_shift,
    tuning_offset_cents,
)
from mashup_studio.gui_main import (
    AtomicProjectManifestStore,
    EmptyWorkspaceOverlay,
    ExportMashupDialog,
    MashupMainWindow,
    ModelManagerDialog,
    StemSeparationDialog,
    StudioProxyStyle,
    StudioShortcutsDialog,
    _apply_offline_clip_dsp,
    _ElidingLabel,
    _format_camelot_pill,
    _post_process_separated_stems,
    _rebase_clip_time_map_for_slice,
    apply_studio_dark_palette,
    capture_window_screenshot,
    create_clip_for_track,
    create_demo_showcase_workspace,
    format_playhead_readout,
)
from mashup_studio.gui_models import (
    TRACK_MIME_TYPE,
    HarmonicMatchViewModel,
    ModelCatalogColumn,
    ModelCatalogRole,
    ModelStatusKind,
    TrackLibraryColumn,
    TrackLibraryFilterProxyModel,
    TrackLibraryTableModel,
    decode_track_mime_payload,
    decompose_semitone_and_micro_tuning,
)
from mashup_studio.mipmap import BackgroundMipmapWorker, BesselRgbMipmapBuilder, MemoryMappedMipmap
from mashup_studio.mir_rhythm import GridMultiplier
from mashup_studio.mixer import MashupMixer
from mashup_studio.model_manager import (
    BEAT_THIS_TRAINING_DATA_NOTE,
    GPL_EXTERNAL_DATA_NOTICE,
    UNSTATED_COMMERCIAL_VERIFY_NOTICE,
    UVR_MANDATORY_CREDIT,
    ModelCatalogEntry,
    ModelManager,
    ModelTask,
)
from mashup_studio.sep_worker import (
    DiskStemCacheStore,
    JobState,
    ModelInputDomain,
    OverlapMode,
    SeparationCancelledError,
    SeparationInferenceTelemetry,
    SeparationJobResult,
    SeparationSessionTelemetry,
    SubprocessStemSeparator,
)
from mashup_studio.storage import TrackAnalysisRecord, TrackAnalysisStore
from mashup_studio.timeline_state import LaneDisplayMode, compute_eq_rgb_multipliers
from mashup_studio.timeline_wgpu import create_wgpu_device

if TYPE_CHECKING:
    from collections.abc import Generator

    import wgpu


SR = DEFAULT_SAMPLE_RATE_HZ


# ---------------------------------------------------------------------------
# Shared Real-Qt, Real-WebGPU, & Synthetic Fixtures (Zero Mocks)
# ---------------------------------------------------------------------------


class _TmpDirectoryProvider:
    def __init__(self, root: Path) -> None:
        self._root = root

    def resolve(self) -> AppDirectoryLayout:
        return AppDirectoryLayout(
            data_dir=self._root / "data",
            cache_dir=self._root / "cache",
            config_dir=self._root / "config",
        )


@pytest.fixture(scope="module")
def qt_app() -> QtWidgets.QApplication:
    existing = QtWidgets.QApplication.instance()
    if isinstance(existing, QtWidgets.QApplication):
        return existing
    return QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def wgpu_device() -> tuple[wgpu.GPUAdapter, wgpu.GPUDevice]:
    return create_wgpu_device()


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _make_beat_grid(total_frames: int, bpm: float = 128.0, sr: int = SR) -> BeatGrid:
    beat_frames = (60.0 / bpm) * float(sr)
    beats: list[BeatMarker] = []
    idx = 0
    while True:
        frame = round(idx * beat_frames)
        if frame >= total_frames:
            break
        beats.append(
            BeatMarker(
                time_seconds=frame / float(sr),
                sample_frame=frame,
                beat_in_bar=(idx % 4) + 1,
                bar_index=idx // 4,
                is_downbeat=(idx % 4) == 0,
                confidence=0.95,
            )
        )
        idx += 1
    return BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=tuple(beats),
        beats_per_bar=4,
        first_downbeat_frame=0,
        range_preset=BpmRangePreset.BPM_70_140,
    )


def _make_key(
    camelot_code: str,
    *,
    tuning_hz: float = 440.0,
) -> KeyAnalysis:
    ckey = CamelotKey.parse(camelot_code)
    return KeyAnalysis(
        primary=KeyCandidate(ckey.canonical_tonic, ckey.mode, ckey, 0.91),
        tuning_frequency_hz=tuning_hz,
        detuning_cents=tuning_offset_cents(tuning_hz, 440.0),
        confidence=0.91,
        first_to_second_relative_strength=0.42,
        profile=KeyProfile.EDMA,
    )


def _make_track(
    track_id: str,
    filename: str,
    *,
    bpm: float | None = 128.0,
    camelot: str | None = "8A",
    tuning_hz: float = 440.0,
    duration_seconds: float = 16.0,
    with_phrases: bool = False,
) -> SourceTrackRef:
    total_frames = round(duration_seconds * SR)
    grid = _make_beat_grid(total_frames, bpm=bpm) if bpm is not None else None
    phrases: tuple[PhraseSegment, ...] = ()
    if with_phrases and grid is not None and len(grid.downbeats) >= 5:
        db4 = grid.downbeats[4].sample_frame
        phrases = (
            PhraseSegment(
                label=PhraseLabel.INTRO,
                start_seconds=0.0,
                end_seconds=db4 / float(SR),
                start_frame=0,
                end_frame=db4,
                start_bar=0,
                end_bar=4,
            ),
            PhraseSegment(
                label=PhraseLabel.CHORUS,
                start_seconds=db4 / float(SR),
                end_seconds=total_frames / float(SR),
                start_frame=db4,
                end_frame=total_frames,
                start_bar=4,
                end_bar=8,
            ),
        )
    return SourceTrackRef(
        track_id=track_id,
        audio_sha256=_sha(f"{track_id}:{filename}"),
        original_filename=filename,
        duration_frames=total_frames,
        sample_rate_hz=SR,
        channels=2,
        integrated_lufs=-14.5,
        loudness_range_lu=5.0,
        beat_grid=grid,
        phrases=phrases,
        key_analysis=_make_key(camelot, tuning_hz=tuning_hz) if camelot is not None else None,
    )


def _make_two_track_manifest(
    *,
    inst_camelot: str = "8A",
    vox_camelot: str = "2A",
    vox_tuning_hz: float = 432.0,
    master_camelot: str = "8A",
    multi_stem_inst: bool = False,
) -> MashupProjectManifest:
    track_inst = _make_track(
        "track-inst",
        "club_inst_128bpm.flac",
        bpm=128.0,
        camelot=inst_camelot,
        duration_seconds=16.0,
        with_phrases=True,
    )
    track_vox = _make_track(
        "track-vox",
        "lead_vocal_124bpm.wav",
        bpm=124.0,
        camelot=vox_camelot,
        tuning_hz=vox_tuning_hz,
        duration_seconds=12.0,
    )
    inst_clips: list[StemClip] = []
    if multi_stem_inst:
        for sk in (StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.INSTRUMENTAL):
            inst_clips.append(
                StemClip(
                    clip_id=f"clip-inst-{sk.value}",
                    track_id="track-inst",
                    stem_kind=sk,
                    source_out_frame=track_inst.duration_frames,
                )
            )
    else:
        inst_clips.append(
            StemClip(
                clip_id="clip-inst",
                track_id="track-inst",
                stem_kind=StemKind.INSTRUMENTAL,
                source_out_frame=track_inst.duration_frames,
            )
        )
    vox_clip = StemClip(
        clip_id="clip-vox",
        track_id="track-vox",
        stem_kind=StemKind.LEAD_VOCALS,
        source_out_frame=track_vox.duration_frames,
        timeline_offset_frames=0,
        pitch_shift=PitchShiftSpec(
            semitone_interval=0,
            micro_tuning_cents=0.0,
            formant_preserve=True,
            formant_base_hz=400.0,
            tonality_limit_hz=7_500.0,
        ),
        isolator=IsolatorSettings(high_pass_enabled=True, high_pass_hz=DEFAULT_VOCAL_HPF_HZ),
    )
    return MashupProjectManifest(
        project_id="proj-test",
        title="Test Club Mashup",
        sample_rate_hz=SR,
        master_bpm=128.0,
        master_key=CamelotKey.parse(master_camelot),
        tracks=(track_inst, track_vox),
        clips=(*inst_clips, vox_clip),
    )


@pytest.fixture
def main_window(
    qt_app: QtWidgets.QApplication,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    tmp_path: Path,
) -> Generator[MashupMainWindow]:
    adapter, device = wgpu_device
    provider = _TmpDirectoryProvider(tmp_path)
    manifest = _make_two_track_manifest()
    win = MashupMainWindow(
        manifest=manifest,
        directory_provider=provider,
        no_audio=True,
        device=device,
        adapter=adapter,
    )
    win.show()
    qt_app.processEvents()
    try:
        yield win
    finally:
        win.dispose()
        win.close()
        qt_app.processEvents()


# ---------------------------------------------------------------------------
# 1. Virtualized Track Library Model, Proxy, Sorting, & MIME DnD (5,000+ Rows)
# ---------------------------------------------------------------------------


class TestVirtualizedTrackLibrary:
    def test_virtualized_5000_track_filtering_sorting_and_no_reset_storms(
        self,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        del qt_app
        keys = [f"{(i % 12) + 1}{'A' if i % 2 == 0 else 'B'}" for i in range(24)]
        bpms = [64.0, 87.0, 120.0, 124.0, 128.0, 132.0, 140.0, 174.0, 256.0, None]
        records: list[TrackAnalysisRecord] = []
        for idx in range(5_050):
            bpm = bpms[idx % len(bpms)]
            ckey = keys[idx % len(keys)] if idx % 25 != 0 else None
            track = _make_track(
                f"trk-{idx:05d}",
                f"DJ_Track_{idx:05d}_{'House' if idx % 3 == 0 else 'Tech'}.flac",
                bpm=bpm,
                camelot=ckey,
                duration_seconds=1.0,
            )
            records.append(TrackAnalysisRecord(track=track, created_at_utc="", updated_at_utc=""))

        t0 = time.perf_counter()
        model = TrackLibraryTableModel(records, master_key=CamelotKey.parse("8A"))
        proxy = TrackLibraryFilterProxyModel()
        proxy.setSourceModel(model)
        proxy.set_master_key(CamelotKey.parse("8A"))
        load_ms = (time.perf_counter() - t0) * 1000.0
        assert model.rowCount() == 5_050
        assert proxy.rowCount() == 5_050
        assert load_ms < 2_500.0

        # Ensure true QTableView virtualization (zero QTableWidget, zero setIndexWidget)
        view = QtWidgets.QTableView()
        view.setModel(proxy)
        assert isinstance(view, QtWidgets.QTableView)
        assert not isinstance(view, QtWidgets.QTableWidget)
        assert view.indexWidget(proxy.index(0, 0)) is None

        # Verify changing master_key when compatible_only=False triggers ZERO reset/filter storms
        src_data_changed_cols: list[tuple[int, int]] = []
        counters = {"src_resets": 0, "proxy_layout": 0, "proxy_resets": 0}

        def _inc(name: str) -> None:
            counters[name] += 1

        model.modelReset.connect(lambda: _inc("src_resets"))
        model.dataChanged.connect(
            lambda tl, br, _roles=(): src_data_changed_cols.append((tl.column(), br.column()))
        )
        proxy.layoutChanged.connect(lambda: _inc("proxy_layout"))
        proxy.modelReset.connect(lambda: _inc("proxy_resets"))

        model.set_master_key(CamelotKey.parse("9A"))
        proxy.set_master_key(CamelotKey.parse("9A"))
        assert counters["src_resets"] == 0
        assert counters["proxy_resets"] == 0
        assert counters["proxy_layout"] == 0
        assert src_data_changed_cols == [
            (int(TrackLibraryColumn.CAMELOT), int(TrackLibraryColumn.CAMELOT))
        ]

        # Text filter across 5,050 rows must execute in milliseconds
        t_filt = time.perf_counter()
        proxy.set_text_query("04200")
        filt_ms = (time.perf_counter() - t_filt) * 1000.0
        assert proxy.rowCount() == 1
        assert filt_ms < 250.0
        proxy.set_text_query("")
        assert proxy.rowCount() == 5_050

        # Full/unset BPM range keeps tracks with beat_grid=None visible
        proxy.set_bpm_range(20.0, 400.0)
        assert proxy.rowCount() == 5_050

        # Narrowed BPM range excludes beat_grid=None and supports 0.5x / 2x toggle
        proxy.set_bpm_range(124.0, 132.0, include_half_double_bpm=False)
        narrow_count = proxy.rowCount()
        assert 0 < narrow_count < 5_050
        proxy.set_include_half_double_bpm(True)
        hd_count = proxy.rowCount()
        # 64 BPM (2x=128) and 256 BPM (0.5x=128) now match!
        assert hd_count > narrow_count

        # Camelot compatible filter against master_key (9A -> compatible: 8A, 9A, 10A, 9B)
        proxy.set_filters(
            min_bpm=None,
            max_bpm=None,
            update_bpm_bounds=True,
            master_key=CamelotKey.parse("9A"),
            update_master_key=True,
            compatible_only=True,
        )
        compat_count = proxy.rowCount()
        assert 0 < compat_count < 5_050
        target = CamelotKey.parse("9A")
        for r in range(min(50, compat_count)):
            src_row = proxy.mapToSource(proxy.index(r, 0)).row()
            trk = model.track_at(src_row)
            assert trk is not None
            assert trk.key_analysis is not None
            assert trk.key_analysis.camelot.is_harmonically_compatible(target)

        # Numeric BPM sorting (64 < 87 < 120 < 128 < 174 < 256; None sorted after numbers)
        proxy.set_compatible_only(False)
        proxy.sort(int(TrackLibraryColumn.BPM), QtCore.Qt.SortOrder.AscendingOrder)
        first_src = proxy.mapToSource(proxy.index(0, 0)).row()
        first_track = model.track_at(first_src)
        assert first_track is not None
        assert first_track.beat_grid is not None
        assert first_track.beat_grid.nominal_bpm == pytest.approx(64.0)

        # Incremental upsert & remove without full reset
        before_resets = counters["src_resets"]
        new_trk = _make_track("trk-extra", "Extra_Banger.wav", bpm=128.0, camelot="9A")
        row_idx = model.upsert_record(new_trk)
        assert row_idx == 5_050
        assert model.rowCount() == 5_051
        assert model.remove_by_sha256(new_trk.audio_sha256) is True
        assert model.rowCount() == 5_050
        assert counters["src_resets"] == before_resets

        # Real TrackAnalysisStore persistence load
        with TrackAnalysisStore(db_path=tmp_path / "lib.sqlite3") as store:
            t1 = _make_track("store-1", "Stored_One.flac", bpm=128.0, camelot="8A")
            t2 = _make_track("store-2", "Stored_Two.wav", bpm=174.0, camelot="11A")
            store.upsert_track(t1)
            store.upsert_track(t2)
            loaded = model.load_from_store(store)
            assert loaded == 2
            assert model.track_by_sha256(t1.audio_sha256) == t1

        view.deleteLater()

    def test_mime_data_deduplicates_multi_column_selection_and_rejects_malformed(
        self,
        qt_app: QtWidgets.QApplication,
    ) -> None:
        del qt_app
        t1 = _make_track("t1", "Alpha.flac", bpm=128.0, camelot="8A")
        t2 = _make_track("t2", "Beta.wav", bpm=130.0, camelot="9A")
        model = TrackLibraryTableModel([t1, t2])
        # Simulate QTableView SelectRows passing all 9 column indexes for row 0
        row0_indexes = [model.index(0, col) for col in range(model.columnCount())]
        mime = model.mimeData(row0_indexes)
        assert mime.hasFormat(TRACK_MIME_TYPE)
        decoded = decode_track_mime_payload(bytes(mime.data(TRACK_MIME_TYPE).data()))
        assert len(decoded) == 1
        assert decoded[0]["track_id"] == "t1"
        assert decoded[0]["audio_sha256"] == t1.audio_sha256

        # Malformed payloads decode cleanly to empty tuple without raising
        assert decode_track_mime_payload(b"not-json") == ()
        assert decode_track_mime_payload(b'{"tracks": [123]}') == ()

    def test_enharmonic_search_numeric_open_key_sort_and_max_bpm_spin(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
    ) -> None:
        # 1A (Ab minor / G# minor -> 6m), 9A (E minor -> 2m), 5A (C minor -> 10m), 12A (Dbm / C#m)
        t_ab = _make_track("t-ab", "Midnight_Abm.flac", bpm=128.0, camelot="1A")
        t_em = _make_track("t-em", "Sunrise_Em.flac", bpm=126.0, camelot="9A")
        t_cm = _make_track("t-cm", "Warehouse_Cm.flac", bpm=130.0, camelot="5A")
        t_db = _make_track("t-db", "Neon_Dbm.flac", bpm=124.0, camelot="12A")
        dock = main_window.library_dock
        dock.set_records([t_cm, t_ab, t_em, t_db])
        qt_app.processEvents()

        # Enharmonic search ("G# minor" -> 1A Ab minor; "C#m" -> 12A Db minor)
        dock.proxy_model.set_text_query("G# minor")
        assert dock.proxy_model.rowCount() == 1
        src_ab = dock.proxy_model.mapToSource(dock.proxy_model.index(0, 0)).row()
        assert dock.model.track_at(src_ab) == t_ab

        dock.proxy_model.set_text_query("C#m")
        assert dock.proxy_model.rowCount() == 1
        src_db = dock.proxy_model.mapToSource(dock.proxy_model.index(0, 0)).row()
        assert dock.model.track_at(src_db) == t_db

        # Numeric Open Key sort: 2m (9A) < 5m (12A) < 6m (1A) < 10m (5A), NOT "10m" before "2m"!
        dock.proxy_model.set_text_query("")
        dock.proxy_model.sort(int(TrackLibraryColumn.OPEN_KEY), QtCore.Qt.SortOrder.AscendingOrder)
        ordered_open_keys = [
            str(dock.proxy_model.data(dock.proxy_model.index(r, int(TrackLibraryColumn.OPEN_KEY))))
            for r in range(dock.proxy_model.rowCount())
        ]
        assert ordered_open_keys == ["2m", "5m", "6m", "10m"]

        # _max_bpm_spin at 20 MUST display "20" (never "Max"); _min_bpm_spin at 19 displays "Min"
        dock.max_bpm_spin.setValue(20.0)
        assert dock.max_bpm_spin.text() == "20"
        assert dock.min_bpm_spin.text() == "Min"


# ---------------------------------------------------------------------------
# 2. Harmonic Match Assistant Math, Badge Tiers, & Atomic Split-Transposition
# ---------------------------------------------------------------------------


class TestHarmonicMatchAssistant:
    def test_micro_tuning_sign_and_extreme_detuning_carry(self) -> None:
        # 432 Hz matched to 440 Hz MUST apply +31.77 cents (positive compensation!)
        st, cents = decompose_semitone_and_micro_tuning(-1, 432.0, 440.0)
        assert st == -1
        assert cents == pytest.approx(31.7667, abs=0.01)
        spec = PitchShiftSpec(semitone_interval=st, micro_tuning_cents=cents)
        assert spec.net_semitones == pytest.approx(net_semitone_shift(-1, 432.0, 440.0), abs=1e-4)

        # Extreme 400 Hz detuning (+165 cents > 100c limit) carries whole semitones safely
        st_ext, cents_ext = decompose_semitone_and_micro_tuning(0, 400.0, 440.0)
        spec_ext = PitchShiftSpec(semitone_interval=st_ext, micro_tuning_cents=cents_ext)
        assert spec_ext.net_semitones == pytest.approx(
            net_semitone_shift(0, 400.0, 440.0), abs=1e-3
        )

    def test_three_vocal_tiers_and_mandatory_formant_lock_in_ui(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
    ) -> None:
        # 1. Split-Transposition tier (2A vocal vs 8A master -> +-6 st)
        main_window.timeline_widget.controller.set_selected_clip("clip-vox")
        main_window.timeline_widget.clip_selected.emit("clip-vox")
        qt_app.processEvents()

        badge = main_window.harmonic_badge
        assert badge.badge_state is not None
        assert badge.badge_state.badge_level == "split"
        assert badge.badge_state.exact_tier is VocalShiftTier.SPLIT_TRANSPOSITION
        assert badge.badge_state.split_plan is not None
        assert badge.apply_split_button.isEnabled()

        # 2. Caution tier (+-3 st): 11A vocal vs 8A master -> exact +3 st
        m_caution = _make_two_track_manifest(inst_camelot="8A", vox_camelot="11A")
        main_window.timeline_widget.set_manifest(m_caution, reset_undo=True)
        main_window.timeline_widget.controller.set_selected_clip("clip-vox")
        main_window.timeline_widget.clip_selected.emit("clip-vox")
        qt_app.processEvents()

        assert badge.badge_state is not None
        assert badge.badge_state.badge_level == "caution"
        assert badge.badge_state.exact_shift == 3

        # Clicking Apply Exact (+3 st) must enforce formant_preserve=True and lock UI checkbox!
        badge.apply_exact_button.click()
        qt_app.processEvents()
        vox_after = main_window.timeline_widget.state.clip_by_id("clip-vox")
        assert vox_after is not None
        assert vox_after.pitch_shift.semitone_interval == 3
        assert vox_after.pitch_shift.formant_preserve is True
        assert vox_after.pitch_shift.formant_base_hz == pytest.approx(400.0)
        assert vox_after.pitch_shift.tonality_limit_hz == pytest.approx(7_500.0)
        assert vox_after.pitch_shift.micro_tuning_cents == pytest.approx(31.7667, abs=0.01)
        assert badge.formant_check.isChecked() is True
        assert badge.formant_check.isEnabled() is False
        assert not badge.formant_lock_badge.isHidden()

        # 3. Optimal tier (0..+-2 st): Apply Compatible Match (-2 st -> 9A)
        badge.apply_compatible_button.click()
        qt_app.processEvents()
        vox_opt = main_window.timeline_widget.state.clip_by_id("clip-vox")
        assert vox_opt is not None
        assert vox_opt.pitch_shift.semitone_interval == -2
        assert badge.badge_state is not None
        assert badge.badge_state.badge_level == "optimal"
        assert badge.badge_state.is_currently_compatible is True
        assert badge.formant_check.isEnabled() is True

    def test_split_transposition_protects_vocals_skips_drums_and_is_single_undo(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
    ) -> None:
        # Track A has 4 stems (DRUMS, BASS, OTHER, INSTRUMENTAL) in 8A;
        # Track B has LEAD_VOCALS in 2A; master_key deliberately set to 10A to prove
        # companion source key (8A) is used rather than blindly assuming master_key!
        manifest = _make_two_track_manifest(
            inst_camelot="8A",
            vox_camelot="2A",
            vox_tuning_hz=432.0,
            master_camelot="10A",
            multi_stem_inst=True,
        )
        main_window.timeline_widget.set_manifest(manifest, reset_undo=True)
        # Select an INSTRUMENTAL clip (not the vocal!) to test vocal role protection
        main_window.timeline_widget.controller.set_selected_clip("clip-inst-instrumental")
        main_window.timeline_widget.clip_selected.emit("clip-inst-instrumental")
        qt_app.processEvents()

        undo_before = main_window.timeline_widget.controller.undo_stack.undo_count
        assert main_window.apply_split_transposition("clip-inst-instrumental") is True
        qt_app.processEvents()

        assert main_window.timeline_widget.controller.undo_stack.undo_count == undo_before + 1

        after = main_window.manifest
        clips = {c.clip_id: c for c in after.clips}
        # Vocal MUST stay within Optimal (+-2 st) with formant lock ON, NEVER +-4 st!
        assert abs(clips["clip-vox"].pitch_shift.semitone_interval) <= 2
        assert clips["clip-vox"].pitch_shift.formant_preserve is True
        assert clips["clip-vox"].pitch_shift.micro_tuning_cents == pytest.approx(31.7667, abs=0.01)

        # DRUMS MUST remain unshifted (0 st), while pitched stems shift together!
        assert clips["clip-inst-drums"].pitch_shift.semitone_interval == 0
        inst_shift = clips["clip-inst-instrumental"].pitch_shift.semitone_interval
        assert abs(inst_shift) == 4
        assert clips["clip-inst-bass"].pitch_shift.semitone_interval == inst_shift
        assert clips["clip-inst-other"].pitch_shift.semitone_interval == inst_shift

        # Vocal landed key and companion landed key MUST lock onto the exact same Camelot slot
        vox_landed = CamelotKey.parse("2A").transpose(
            clips["clip-vox"].pitch_shift.semitone_interval
        )
        inst_landed = CamelotKey.parse("8A").transpose(inst_shift)
        assert vox_landed.number == inst_landed.number
        assert after.master_key == inst_landed

        # Single Undo reverts BOTH vocal clip, ALL companion clips, AND master_key atomically!
        assert main_window.timeline_widget.undo() is True
        qt_app.processEvents()
        assert main_window.manifest == manifest

        # Single Redo re-applies atomically!
        assert main_window.timeline_widget.redo() is True
        qt_app.processEvents()
        assert main_window.manifest == after

        # Post-Split: selecting the +4 st instrumental clip MUST show OPTIMAL (not vocal danger)
        # and disable Apply Split since vocal and companion are already locked!
        main_window.timeline_widget.controller.set_selected_clip("clip-inst-instrumental")
        main_window.timeline_widget.clip_selected.emit("clip-inst-instrumental")
        qt_app.processEvents()
        badge = main_window.harmonic_badge
        assert badge.badge_state is not None
        assert badge.badge_state.badge_level == "optimal"
        assert "Instrumental Matched" in badge.badge_state.badge_title
        assert badge.badge_state.can_apply_split is False
        assert badge.apply_split_button.isEnabled() is False

    def test_three_track_split_transposition_locks_all_distinct_companion_keys(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
    ) -> None:
        # Track A (8A inst), Track B (2A vocal), Track C (5A synth) -> all 3 MUST lock onto 12A/4A!
        track_a = _make_track("track-a", "inst_8A.flac", bpm=128.0, camelot="8A")
        track_b = _make_track("track-b", "vox_2A.wav", bpm=128.0, camelot="2A")
        track_c = _make_track("track-c", "synth_5A.flac", bpm=128.0, camelot="5A")
        manifest_3 = MashupProjectManifest(
            project_id="proj-3trk",
            title="Three Track Split",
            sample_rate_hz=SR,
            master_bpm=128.0,
            master_key=CamelotKey.parse("8A"),
            tracks=(track_a, track_b, track_c),
            clips=(
                StemClip("clip-a", "track-a", StemKind.INSTRUMENTAL, track_a.duration_frames),
                StemClip("clip-b", "track-b", StemKind.LEAD_VOCALS, track_b.duration_frames),
                StemClip("clip-c", "track-c", StemKind.KEYS, track_c.duration_frames),
            ),
        )
        main_window.timeline_widget.set_manifest(manifest_3, reset_undo=True)
        main_window.timeline_widget.controller.set_selected_clip("clip-b")
        main_window.timeline_widget.clip_selected.emit("clip-b")
        qt_app.processEvents()

        assert main_window.apply_split_transposition("clip-b") is True
        qt_app.processEvents()

        clips = {c.clip_id: c for c in main_window.manifest.clips}
        landed_a = CamelotKey.parse("8A").transpose(clips["clip-a"].pitch_shift.semitone_interval)
        landed_b = CamelotKey.parse("2A").transpose(clips["clip-b"].pitch_shift.semitone_interval)
        landed_c = CamelotKey.parse("5A").transpose(clips["clip-c"].pitch_shift.semitone_interval)
        assert landed_a.number == landed_b.number == landed_c.number
        assert main_window.manifest.master_key == landed_a


# ---------------------------------------------------------------------------
# 3. Isolator, Coalescing, EQ-RGB Dimming, Mixer Sync, Beatgrid, & .mashup I/O
# ---------------------------------------------------------------------------


class TestTransportIsolatorAndTimelineWiring:
    def test_slider_drag_coalescing_and_full_kill_with_real_mixer_and_wgpu(
        self,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        tmp_path: Path,
    ) -> None:
        adapter, device = wgpu_device
        manifest = _make_two_track_manifest()
        provider = _TmpDirectoryProvider(tmp_path)

        # Attach a real C++ MashupMixer (headless/no PortAudio)
        mixer = MashupMixer(sample_rate_hz=SR)
        tone = np.zeros((SR * 12, 2), dtype=np.float32)
        tone[:, 0] = 0.25
        tone[:, 1] = 0.25
        mixer.add_clip(manifest.clips[1], tone, auto_offline_render=False)

        win = MashupMainWindow(
            manifest=manifest,
            mixer=mixer,
            owns_mixer=True,
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            win.show()
            win.timeline_widget.controller.set_selected_clip("clip-vox")
            win.timeline_widget.clip_selected.emit("clip-vox")
            qt_app.processEvents()

            td = win.transport_dock
            undo_stack = win.timeline_widget.controller.undo_stack
            initial_undo = undo_stack.undo_count
            initial_rev = mixer.lane_state("clip-vox").render_revision

            # Simulate continuous 40-tick drag on Low Isolator slider -> MUST produce 1 undo step!
            td.low_slider.sliderPressed.emit()
            for tick in range(1, 41):
                td.low_slider.setValue(-tick * 5)  # -0.5 dB down to -20.0 dB
            td.low_slider.sliderReleased.emit()
            qt_app.processEvents()

            assert undo_stack.undo_count == initial_undo + 1
            clip_dragged = win.timeline_widget.state.clip_by_id("clip-vox")
            assert clip_dragged is not None
            assert clip_dragged.isolator.low_gain_db == pytest.approx(-20.0)
            # DSP-only edit must NOT re-trigger mixer stretch revision!
            assert mixer.lane_state("clip-vox").render_revision == initial_rev

            # Toggle LOW KILL ON -> WGSL RGB r_scale == 0.0 AND slider dB value preserved!
            td.low_kill_button.setChecked(True)
            qt_app.processEvents()
            clip_killed = win.timeline_widget.state.clip_by_id("clip-vox")
            assert clip_killed is not None
            assert clip_killed.isolator.low_kill is True
            assert clip_killed.isolator.low_gain_db == pytest.approx(-20.0)
            eq_mult = compute_eq_rgb_multipliers(clip_killed.isolator)
            assert eq_mult.r_scale == pytest.approx(0.0)
            assert eq_mult.g_scale > 0.0
            assert eq_mult.b_scale > 0.0

            # Toggle LOW KILL OFF -> underlying -20.0 dB preserved!
            td.low_kill_button.setChecked(False)
            qt_app.processEvents()
            clip_unkilled = win.timeline_widget.state.clip_by_id("clip-vox")
            assert clip_unkilled is not None
            assert clip_unkilled.isolator.low_kill is False
            assert clip_unkilled.isolator.low_gain_db == pytest.approx(-20.0)

            # Mono Club Check syncs to BOTH manifest AND real MashupMixer
            td.mono_check_button.setChecked(True)
            qt_app.processEvents()
            assert win.manifest.mono_club_check is True
            assert mixer.mono_club_check is True

            # Pitch shift DOES trigger diff-gated MashupMixer.update_lane_stretch
            win.apply_clip_pitch_shift("clip-vox", -1)
            qt_app.processEvents()
            assert mixer.lane_state("clip-vox").render_revision > initial_rev

            # Undo back through drag restores exact 0.0 dB without feedback loop
            win.timeline_widget.undo()  # pitch
            win.timeline_widget.undo()  # mono
            win.timeline_widget.undo()  # unkill
            win.timeline_widget.undo()  # kill
            win.timeline_widget.undo()  # coalesced 40-tick drag -> 1 undo step!
            qt_app.processEvents()
            clip_restored = win.timeline_widget.state.clip_by_id("clip-vox")
            assert clip_restored is not None
            assert clip_restored.isolator.low_gain_db == pytest.approx(0.0)
            assert td.low_slider.value() == 0

            # Escape during an active slider drag cancels transaction, reverts dB, adds 0 undo steps
            undo_before_esc = undo_stack.undo_count
            td.low_slider.setFocus()
            td.low_slider.sliderPressed.emit()
            td.low_slider.setValue(-180)  # -18.0 dB
            assert bool(undo_stack.in_transaction) is True
            esc_ev = QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
            QtWidgets.QApplication.sendEvent(td.low_slider, esc_ev)
            qt_app.processEvents()
            assert bool(undo_stack.in_transaction) is False
            assert undo_stack.undo_count == undo_before_esc
            clip_after_esc = win.timeline_widget.state.clip_by_id("clip-vox")
            assert clip_after_esc is not None
            assert clip_after_esc.isolator.low_gain_db == pytest.approx(0.0)
            assert td.low_slider.value() == 0
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()
            assert mixer.is_closed

    def test_auto_vocal_hpf_dnd_duplicate_track_reuse_and_beatgrid_ops(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
    ) -> None:
        # Vocal clip auto-enables 100 Hz HPF by default; full_mix leaves HPF off
        extra_track = _make_track("trk-vox-new", "Vocal_Drop.wav", bpm=128.0, camelot="8A")
        vox_clip = create_clip_for_track(extra_track, stem_kind=StemKind.VOCALS)
        mix_clip = create_clip_for_track(extra_track, stem_kind=StemKind.FULL_MIX)
        assert vox_clip.isolator.high_pass_enabled is True
        assert vox_clip.isolator.high_pass_hz == pytest.approx(DEFAULT_VOCAL_HPF_HZ)
        assert mix_clip.isolator.high_pass_enabled is False

        # Adding the same track twice reuses track_id and allocates unique clip_ids
        main_window.library_dock.set_records([extra_track])
        c1 = main_window.add_track_to_timeline(extra_track, stem_kind=StemKind.LEAD_VOCALS)
        c2 = main_window.add_track_to_timeline(extra_track, stem_kind=StemKind.FULL_MIX)
        assert c1.track_id == c2.track_id == extra_track.track_id
        assert c1.clip_id != c2.clip_id
        assert c1.isolator.high_pass_enabled is True

        # Simulate genuine Qt 6 DragEnter -> Drop handshake onto WaveformTimelineWidget
        mime = main_window.library_dock.model.mimeData([main_window.library_dock.model.index(0, 0)])
        enter_ev = QtGui.QDragEnterEvent(
            QtCore.QPointF(260.0, 120.0),
            QtCore.Qt.DropAction.CopyAction,
            mime,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        drop_ev = QtGui.QDropEvent(
            QtCore.QPointF(260.0, 120.0),
            QtCore.Qt.DropAction.CopyAction,
            mime,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        before_clips = len(main_window.manifest.clips)
        QtWidgets.QApplication.sendEvent(main_window.timeline_widget, enter_ev)
        assert enter_ev.isAccepted() is True
        QtWidgets.QApplication.sendEvent(main_window.timeline_widget, drop_ev)
        assert drop_ev.isAccepted() is True
        qt_app.processEvents()
        assert len(main_window.manifest.clips) == before_clips + 1

        # Beatgrid multipliers (x2, /2, /3x2), BPM range preset, slip, & out-of-range guard
        main_window.timeline_widget.controller.set_selected_clip("clip-inst")
        main_window.timeline_widget.clip_selected.emit("clip-inst")
        qt_app.processEvents()

        assert main_window.apply_beatgrid_multiplier(GridMultiplier.DOUBLE) is True
        t_inst = main_window.timeline_widget.state.track_by_id("track-inst")
        assert t_inst is not None
        assert t_inst.beat_grid is not None
        assert t_inst.beat_grid.nominal_bpm == pytest.approx(256.0)

        # x2 again (512 BPM > 400 MAX_BPM) must fail gracefully via status bar, not crash!
        assert main_window.apply_beatgrid_multiplier(GridMultiplier.DOUBLE) is False

        # Fold back into 90-180 preset -> 128 BPM
        assert main_window.apply_bpm_range_preset(BpmRangePreset.BPM_90_180) is True
        t_inst = main_window.timeline_widget.state.track_by_id("track-inst")
        assert t_inst is not None
        assert t_inst.beat_grid is not None
        assert t_inst.beat_grid.nominal_bpm == pytest.approx(128.0)

        # Beatgrid slip nudge + reset
        assert main_window.nudge_beatgrid_slip_ms(10) is True
        t_inst = main_window.timeline_widget.state.track_by_id("track-inst")
        assert t_inst is not None
        assert t_inst.beat_grid is not None
        assert t_inst.beat_grid.slip_offset_frames == 480
        assert main_window.reset_beatgrid_slip() is True
        t_inst = main_window.timeline_widget.state.track_by_id("track-inst")
        assert t_inst is not None
        assert t_inst.beat_grid is not None
        assert t_inst.beat_grid.slip_offset_frames == 0

    def test_space_shortcut_arbitration_and_transport_playback(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
    ) -> None:
        # 1. Space inside search box must NOT toggle playback
        search = main_window.library_dock.search_edit
        search.setFocus()
        qt_app.processEvents()
        assert main_window.is_playing is False
        ev_press = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Space,
            QtCore.Qt.KeyboardModifier.NoModifier,
            " ",
        )
        QtWidgets.QApplication.sendEvent(search, ev_press)
        assert main_window.is_playing is False

        # 2. Space tap on WaveformTimelineWidget (no drag) toggles playback on release
        tw = main_window.timeline_widget
        tw.setFocus()
        qt_app.processEvents()
        QtWidgets.QApplication.sendEvent(
            tw,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Space,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        QtWidgets.QApplication.sendEvent(
            tw,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyRelease,
                QtCore.Qt.Key.Key_Space,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        qt_app.processEvents()
        assert bool(main_window.is_playing) is True

        # 3. Space + MousePress pan gesture on WaveformTimelineWidget must NOT toggle Play/Pause
        QtWidgets.QApplication.sendEvent(
            tw,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Space,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        QtWidgets.QApplication.sendEvent(
            tw,
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QPointF(240.0, 120.0),
                QtCore.QPointF(240.0, 120.0),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        QtWidgets.QApplication.sendEvent(
            tw,
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                QtCore.QPointF(260.0, 120.0),
                QtCore.QPointF(260.0, 120.0),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        QtWidgets.QApplication.sendEvent(
            tw,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyRelease,
                QtCore.Qt.Key.Key_Space,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        qt_app.processEvents()
        assert bool(main_window.is_playing) is True

        # Stop & RTZ reset playhead cleanly
        main_window.stop_playback()
        assert bool(main_window.is_playing) is False
        assert main_window.timeline_widget.state.playhead_frame == 0
        assert format_playhead_readout(0, sample_rate_hz=SR, master_bpm=128.0).startswith(
            "Bar 001:1 | 00:00.000"
        )

    def test_atomic_mashup_project_save_load_and_corrupt_rejection(
        self,
        main_window: MashupMainWindow,
        tmp_path: Path,
    ) -> None:
        proj_file = tmp_path / "club_set.mashup"
        original_manifest = main_window.manifest
        assert main_window.save_project(proj_file) is True
        assert proj_file.is_file()

        # Round-trip reload
        main_window.new_project(title="Blank")
        assert len(main_window.manifest.clips) == 0
        assert main_window.open_project(proj_file) is True
        assert main_window.manifest == original_manifest

        # Corrupted .mashup file must fail cleanly without replacing current valid project!
        bad_file = tmp_path / "broken.mashup"
        bad_file.write_text("{corrupt json!!!", encoding="utf-8")
        assert main_window.open_project(bad_file) is False
        assert main_window.manifest == original_manifest

        # Direct AtomicProjectManifestStore verification
        store = AtomicProjectManifestStore()
        assert store.load(proj_file) == original_manifest

    def test_os_audio_file_import_adds_track_to_store_and_timeline(
        self,
        main_window: MashupMainWindow,
        tmp_path: Path,
    ) -> None:
        wav_path = tmp_path / "sample_drop.wav"
        tone = np.zeros((SR * 2, 2), dtype=np.float32)
        soundfile.write(wav_path, tone, SR, subtype="FLOAT")

        clip = main_window.import_audio_file_to_timeline(wav_path, stem_kind=StemKind.VOCALS)
        assert clip is not None
        assert clip.isolator.high_pass_enabled is True
        assert main_window.track_store is not None
        assert main_window.track_store.count_tracks() >= 1


# ---------------------------------------------------------------------------
# 4. Track-B Model Manager Dialog & Compliance Audit Tests
# ---------------------------------------------------------------------------


class TestModelManagerDialog:
    def test_uvr_credit_zero_network_opt_in_install_verify_and_excluded_audit(
        self,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        del qt_app
        models_dir = tmp_path / "models"
        payload = b"track-b-test-onnx-weights-payload"
        payload_sha = hashlib.sha256(payload).hexdigest()
        custom_entry = ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="test-track-b-vocal-onnx",
                filename="test_track_b_vocal.onnx",
                sha256=payload_sha,
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
                attribution="Test MIT Weights",
            ),
            display_name="Test Track-B Vocal ONNX",
            family="test_onnx",
            task=ModelTask.VOCAL_SEPARATION,
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            compliance_note="Cleared MIT test weights.",
            approx_size_mb=1.0,
        )
        custom_opt_in = ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="test-opt-in-gpl-data",
                filename="test_opt_in_gpl.ckpt",
                sha256=payload_sha,
                code_license="MIT",
                weights_tier=ModelLicenseTier.GPL_EXTERNAL_DATA,
                attribution="Test GPL External",
            ),
            display_name="Test GPL External Weights",
            family="test_gpl",
            task=ModelTask.DEREVERB,
            compliance_note="Opt-in external data only.",
            approx_size_mb=1.0,
        )

        mgr = ModelManager(models_dir=models_dir, allow_gpl_external_data=True)
        mgr.register_model(custom_entry)
        mgr.register_model(custom_opt_in)

        good_src = tmp_path / "good_weights.onnx"
        good_src.write_bytes(payload)
        bad_src = tmp_path / "corrupt_weights.onnx"
        bad_src.write_bytes(b"corrupted-bytes-mismatch")

        dlg = ModelManagerDialog(
            mgr,
            file_picker=lambda _entry: good_src,
        )
        try:
            # 1. Mandatory UVR credit and all compliance notices visibly rendered
            assert UVR_MANDATORY_CREDIT in dlg.uvr_banner_label.text()
            notices = dlg.notices_text.toPlainText()
            assert UVR_MANDATORY_CREDIT in notices
            assert BEAT_THIS_TRAINING_DATA_NOTE in notices
            assert GPL_EXTERNAL_DATA_NOTICE in notices
            assert UNSTATED_COMMERCIAL_VERIFY_NOTICE in notices

            # 2. Excluded Non-Commercial Audit tab lists all blocked families
            exc_entries = [
                dlg.excluded_model.entry_at(r) for r in range(dlg.excluded_model.rowCount())
            ]
            exc_names = {entry.family for entry in exc_entries if entry is not None}
            assert {"htdemucs", "madmom", "becruily", "sucial", "deformer"} <= exc_names

            # 3. Unchecking GPL opt-in rebuilds ModelManager safely even with custom GPL entry
            assert dlg.catalog_model.row_for_model_id("test-opt-in-gpl-data") is not None
            dlg.opt_in_gpl_checkbox.setChecked(False)
            assert dlg.catalog_model.row_for_model_id("test-opt-in-gpl-data") is None
            assert dlg.catalog_model.row_for_model_id("test-track-b-vocal-onnx") is not None

            # 4. Uninstalled model: Verify and Download (no URL) MUST keep NOT_INSTALLED
            row = dlg.catalog_model.row_for_model_id("test-track-b-vocal-onnx")
            assert row is not None
            dlg.catalog_view.selectRow(row)
            assert dlg.verify_selected_model() is False
            assert (
                dlg.catalog_model.data(
                    dlg.catalog_model.index(row, 0),
                    int(ModelCatalogRole.STATUS_KIND),
                )
                is ModelStatusKind.NOT_INSTALLED
            )
            assert dlg.download_selected_model() is False
            assert (
                dlg.catalog_model.data(
                    dlg.catalog_model.index(row, 0),
                    int(ModelCatalogRole.STATUS_KIND),
                )
                is ModelStatusKind.NOT_INSTALLED
            )

            # 5. Install valid local file -> VERIFIED_OK
            assert dlg.install_selected_from_file() is True
            status_val = dlg.catalog_model.data(
                dlg.catalog_model.index(row, 0),
                int(ModelCatalogRole.STATUS_KIND),
            )
            assert status_val is ModelStatusKind.VERIFIED_OK
            assert dlg.verify_selected_model() is True
            assert dlg.verify_all_installed_models() == 1

            # 6. Installing bad source file rejects temp file & preserves intact VERIFIED_OK file!
            assert dlg.install_selected_from_file(bad_src) is False
            assert "mismatch" in dlg.status_label.text().lower()
            assert (
                dlg.catalog_model.data(
                    dlg.catalog_model.index(row, 0),
                    int(ModelCatalogRole.STATUS_KIND),
                )
                is ModelStatusKind.VERIFIED_OK
            )

            # 7. Tampering with the actual on-disk file & clicking Verify quarantines -> CORRUPTED
            installed_dest = models_dir / custom_entry.filename
            installed_dest.write_bytes(b"on-disk-corruption")
            assert dlg.verify_selected_model() is False
            assert not installed_dest.exists()
            assert (
                dlg.catalog_model.data(
                    dlg.catalog_model.index(row, 0),
                    int(ModelCatalogRole.STATUS_KIND),
                )
                is ModelStatusKind.CORRUPTED
            )

            # 8. 0-byte checkpoint on disk -> refresh_from_manager flags CORRUPTED
            installed_dest.write_bytes(b"")
            dlg.catalog_model.refresh_from_manager()
            assert (
                dlg.catalog_model.data(
                    dlg.catalog_model.index(row, 0),
                    int(ModelCatalogRole.STATUS_KIND),
                )
                is ModelStatusKind.CORRUPTED
            )
        finally:
            dlg.close()
            dlg.deleteLater()


# ---------------------------------------------------------------------------
# 5. app.py Lazy Import Purity, CLI Entry Points, Lifecycle, & Screenshot PNG
# ---------------------------------------------------------------------------


class TestAppEntryPointAndLifecycle:
    def test_app_module_does_not_import_pyside6_or_wgpu_at_top_level(self) -> None:
        probe = (
            "import sys, mashup_studio.app; "
            "assert 'PySide6' not in sys.modules, 'PySide6 imported eagerly!'; "
            "assert 'wgpu' not in sys.modules, 'wgpu imported eagerly!'; "
            "print('LAZY_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "LAZY_OK" in proc.stdout

    def test_cli_paths_empty_headless_check_screenshot_and_missing_project(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))
        # --paths exits 0 with Track-B banner
        assert app_main(["--paths"]) == 0
        out_paths = capsys.readouterr().out
        assert "Mashup Studio" in out_paths
        assert LicenseTrack.TRACK_B_PERMISSIVE.value in out_paths

        # Empty programmatic app_main([]) preserves Phase 0 contract deterministically
        assert app_main([]) == 0
        out_empty = capsys.readouterr().out
        assert "Mashup Studio" in out_empty
        assert LicenseTrack.TRACK_B_PERMISSIVE.value in out_empty

        # Missing --project returns non-zero cleanly
        missing = tmp_path / "does_not_exist.mashup"
        assert app_main(["--project", str(missing), "--headless-check"]) == 2
        assert "not found" in capsys.readouterr().err.lower()

        # --headless-check launches full PySide6 + WebGPU window, renders, and disposes cleanly
        assert app_main(["--headless-check", "--no-audio"]) == 0
        assert "Headless check passed" in capsys.readouterr().out

        # --screenshot renders full composited 1440x900 PNG (Qt chrome + real WGSL waveforms!)
        shot_path = tmp_path / "window_showcase.png"
        assert (
            app_main(
                [
                    "--screenshot",
                    str(shot_path),
                    "--no-audio",
                    "--width",
                    "1440",
                    "--height",
                    "900",
                ]
            )
            == 0
        )
        assert shot_path.is_file()
        raw = shot_path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(raw) > 20_000

        img = QtGui.QImage(str(shot_path))
        assert not img.isNull()
        assert img.width() == 1440
        assert img.height() == 900

    def test_dispose_idempotent_teardown_order_with_worker_mixer_and_mipmaps(
        self,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        tmp_path: Path,
    ) -> None:
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path)
        manifest, records, mipmaps = create_demo_showcase_workspace(tmp_path / "demo_mm")
        mixer = MashupMixer(sample_rate_hz=SR)
        worker = BackgroundMipmapWorker(directory_provider=provider, max_workers=1)

        win = MashupMainWindow(
            manifest=manifest,
            mixer=mixer,
            owns_mixer=True,
            mipmap_worker=worker,
            owns_mipmap_worker=True,
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        win.library_dock.set_records(records)
        for (tid, sk), mm in mipmaps.items():
            win.register_owned_mipmap(mm)
            win.timeline_widget.bind_track_stem_mipmap(tid, sk, mm)
        win.timeline_widget.set_track_lane_mode("track-inst", LaneDisplayMode.EXPANDED_STACKED)
        win.show()
        qt_app.processEvents()

        # Verify composited screenshot directly from live window with expanded 4-stem lanes
        png_path = tmp_path / "direct_capture.png"
        capture_window_screenshot(win, png_path)
        assert png_path.is_file()

        # Double dispose must be 100% idempotent and close all owned handles cleanly
        win.start_playback()
        assert bool(win.is_playing) is True
        win.dispose()
        win.dispose()
        assert bool(win.is_disposed) is True
        assert bool(win.is_playing) is False
        assert win.timeline_widget.is_disposed is True
        assert mixer.is_closed is True
        assert worker.pool.is_closed is True
        assert win.track_store is not None
        assert win.track_store.is_closed is True
        for mm in mipmaps.values():
            assert mm.is_closed is True

        # Verify zero-copy mipmap builder sanity check
        builder = BesselRgbMipmapBuilder()
        hdr, data = builder.build_pyramid(
            np.zeros((SR, 2), dtype=np.float32),
            source_digest=_sha("sanity"),
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=SR,
        )
        assert len(data) == hdr.total_payload_bytes
        assert isinstance(next(iter(mipmaps.values())), MemoryMappedMipmap)
        win.close()
        qt_app.processEvents()


# ---------------------------------------------------------------------------
# 6. Final Functionality Audit & Modern Studio GUI Polish Tests
# ---------------------------------------------------------------------------


class TestFinalAuditFunctionalityAndDesignPolish:
    def test_import_audio_runs_mir_analysis_builds_rgb_mipmap_and_renders_waveform(
        self,
        qt_app: QtWidgets.QApplication,
        main_window: MashupMainWindow,
        tmp_path: Path,
    ) -> None:
        # Synthesize 6-second 120 BPM rhythmic + tonal A-minor stereo WAV
        dur_s = 6.0
        n_frames = int(SR * dur_s)
        t = np.arange(n_frames, dtype=np.float64) / float(SR)

        # 120 BPM kick pulse train (every 0.5 s) + A-minor triad pad (220/261.63/329.63 Hz) + hats
        beat_phase = np.mod(t, 0.5)
        kick = 0.55 * np.exp(-beat_phase * 28.0) * np.sin(2.0 * np.pi * 68.0 * beat_phase)
        pad = (
            0.16 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.14 * np.sin(2.0 * np.pi * 261.63 * t)
            + 0.14 * np.sin(2.0 * np.pi * 329.63 * t)
        )
        hat_phase = np.mod(t + 0.25, 0.5)
        hat = 0.22 * np.exp(-hat_phase * 55.0) * np.sin(2.0 * np.pi * 6500.0 * t)
        mono = (kick + pad + hat).astype(np.float32)
        stereo = np.stack([mono, mono], axis=1)

        wav_path = tmp_path / "club_groove_120.wav"
        soundfile.write(wav_path, stereo, SR, subtype="FLOAT")

        clip = main_window.import_audio_file_to_timeline(wav_path, stem_kind=StemKind.FULL_MIX)
        assert clip is not None
        track = main_window.timeline_widget.state.track_by_id(clip.track_id)
        assert track is not None

        # Real MIR analysis ran: LUFS, BeatGrid, and Camelot KeyAnalysis populated
        assert track.integrated_lufs is not None
        assert -40.0 < track.integrated_lufs < 0.0
        assert track.beat_grid is not None
        assert track.beat_grid.nominal_bpm > 40.0
        assert track.key_analysis is not None
        assert track.key_analysis.camelot.code != ""

        # Real 10-level RGB mipmap built, bound, and renders bright waveform pixels on GPU
        main_window.timeline_widget.zoom_to_fit()
        qt_app.processEvents()
        lanes = main_window.timeline_widget.state.compute_layout().lanes
        assert len(lanes) >= 1
        lane = lanes[-1]
        render_h = max(320, round(lane.bottom) + 24)
        rgba = main_window.timeline_widget.render_offscreen_rgba(width=640, height=render_h)
        y0 = max(0, round(lane.y) + 4)
        y1 = min(rgba.shape[0], round(lane.bottom) - 4)
        x0 = max(0, round(lane.x) + 4)
        assert y1 > y0
        assert int(rgba[y0:y1, x0:600, :3].max()) > 140

    def test_offline_export_dsp_honors_isolator_kill_mono_pitch_and_unity_passthrough(
        self,
        main_window: MashupMainWindow,
    ) -> None:
        n_frames = SR * 2
        t = np.arange(n_frames, dtype=np.float64) / float(SR)
        low_sine = 0.45 * np.sin(2.0 * np.pi * 100.0 * t)
        high_sine = 0.45 * np.sin(2.0 * np.pi * 3000.0 * t)
        stereo = np.stack(
            [(low_sine + high_sine).astype(np.float32), (low_sine - high_sine).astype(np.float32)],
            axis=1,
        )

        track = SourceTrackRef(
            track_id="t_dsp",
            audio_sha256=_sha("dsp_audit"),
            original_filename="dsp_audit.wav",
            duration_frames=n_frames,
            sample_rate_hz=SR,
        )
        base_clip = StemClip(
            clip_id="c_dsp",
            track_id="t_dsp",
            stem_kind=StemKind.FULL_MIX,
            source_in_frame=0,
            source_out_frame=n_frames,
            timeline_offset_frames=0,
            isolator=IsolatorSettings(),
        )
        base_manifest = MashupProjectManifest(
            project_id="p_dsp",
            title="DSP Audit",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(base_clip,),
            mono_club_check=False,
        )
        main_window.register_clip_audio("c_dsp", stereo)

        # 1. Unity clip + mono_club_check=False -> bit-exact passthrough!
        unity_master, _ = main_window.render_project_for_export(base_manifest)
        np.testing.assert_allclose(unity_master, stereo, atol=1e-6)

        # 2. Isolator low_kill=True -> strongly attenuates 100 Hz while keeping 3000 Hz intact!
        killed_clip = replace(base_clip, isolator=IsolatorSettings(low_kill=True))
        killed_manifest = replace(base_manifest, clips=(killed_clip,))
        killed_master, _ = main_window.render_project_for_export(killed_manifest)
        # Skip initial filter transient (first 0.2 s) and compare FFT bin magnitudes
        steady = killed_master[int(0.2 * SR) :, 0].astype(np.float64)
        unity_steady = unity_master[int(0.2 * SR) :, 0].astype(np.float64)
        freqs = np.fft.rfftfreq(steady.shape[0], d=1.0 / float(SR))
        spec_k = np.abs(np.fft.rfft(steady))
        spec_u = np.abs(np.fft.rfft(unity_steady))
        idx_100 = int(np.argmin(np.abs(freqs - 100.0)))
        idx_3000 = int(np.argmin(np.abs(freqs - 3000.0)))
        low_atten_db = 20.0 * float(np.log10((spec_k[idx_100] + 1e-12) / (spec_u[idx_100] + 1e-12)))
        high_delta_db = abs(
            20.0 * float(np.log10((spec_k[idx_3000] + 1e-12) / (spec_u[idx_3000] + 1e-12)))
        )
        assert low_atten_db < -24.0
        assert high_delta_db < 1.5

        # 3. mono_club_check=True is monitoring-only: export MUST preserve stereo L/R!
        mono_manifest = replace(base_manifest, mono_club_check=True)
        mono_master, _ = main_window.render_project_for_export(mono_manifest)
        np.testing.assert_allclose(mono_master, stereo, atol=1e-6)
        assert not np.allclose(mono_master[:, 0], mono_master[:, 1], atol=1e-3)

        # 4. PitchShiftSpec(+2 st) via SignalsmithStretcher shifts 440 Hz -> ~493.88 Hz!
        sine440 = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        main_window.register_clip_audio("c_dsp", np.stack([sine440, sine440], axis=1))
        pitched_clip = replace(base_clip, pitch_shift=PitchShiftSpec(semitone_interval=2))
        pitched_manifest = replace(base_manifest, clips=(pitched_clip,))
        pitched_master, _ = main_window.render_project_for_export(pitched_manifest)
        p_steady = pitched_master[int(0.25 * SR) : int(1.75 * SR), 0].astype(np.float64)
        p_freqs = np.fft.rfftfreq(p_steady.shape[0], d=1.0 / float(SR))
        peak_hz = float(p_freqs[int(np.argmax(np.abs(np.fft.rfft(p_steady))))])
        assert abs(peak_hz - 493.88) < 15.0

    def test_reset_eq_double_click_slider_and_clip_lifecycle_syncs_mixer_lanes(
        self,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        tmp_path: Path,
    ) -> None:
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path)
        mixer = MashupMixer(sample_rate_hz=SR)
        n_frames = SR
        track = SourceTrackRef(
            track_id="t_mix",
            audio_sha256=_sha("mix_sync"),
            original_filename="mix_sync.wav",
            duration_frames=n_frames,
            sample_rate_hz=SR,
        )
        clip = StemClip(
            clip_id="c_mix",
            track_id="t_mix",
            stem_kind=StemKind.FULL_MIX,
            source_out_frame=n_frames,
        )
        manifest = MashupProjectManifest(
            project_id="p_mix",
            title="Mixer Sync",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(clip,),
        )
        win = MashupMainWindow(
            manifest=manifest,
            mixer=mixer,
            owns_mixer=True,
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            audio = np.full((n_frames, 2), 0.1, dtype=np.float32)
            win.register_clip_audio("c_mix", audio)
            assert "c_mix" in mixer.lane_ids

            win.timeline_widget.controller.set_selected_clip("c_mix")
            win.timeline_widget.clip_selected.emit("c_mix")
            qt_app.processEvents()

            # Mutate EQ, engage LOW KILL, and change clip gain
            tdock = win.transport_dock
            tdock.low_slider.setValue(-60)
            tdock.low_kill_button.setChecked(True)
            tdock.gain_slider.setValue(-45)
            qt_app.processEvents()
            assert tdock.low_readout_label.text() == "KILL"
            assert bool(tdock.low_readout_label.property("killed")) is True
            assert tdock.gain_slider.value() == -45

            # Double-click on gain_slider resets cleanly to 0 (+0.0 dB)
            center = QtCore.QPointF(tdock.gain_slider.rect().center())
            tdock.gain_slider.mouseDoubleClickEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonDblClick,
                    center,
                    center,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            qt_app.processEvents()
            assert tdock.gain_slider.value() == 0

            # Click Reset EQ -> clears kills and restores flat 0.0 dB
            tdock.reset_eq_button.click()
            qt_app.processEvents()
            assert tdock.low_slider.value() == 0
            assert tdock.low_kill_button.isChecked() is False
            assert tdock.low_readout_label.text() == "+0.0 dB"
            assert bool(tdock.low_readout_label.property("killed")) is False

            # Duplicate and then remove clip -> mixer lane_ids stays strictly synchronized
            cloned = win.timeline_widget.duplicate_selected_clip()
            assert cloned is not None
            qt_app.processEvents()
            assert cloned.clip_id in mixer.lane_ids

            removed = win.timeline_widget.remove_selected_clip()
            assert removed is not None
            assert removed.clip_id == cloned.clip_id
            qt_app.processEvents()
            assert cloned.clip_id not in mixer.lane_ids
            assert "c_mix" in mixer.lane_ids
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_shortcuts_dialog_demo_loader_and_studio_proxy_style(
        self,
        qt_app: QtWidgets.QApplication,
        main_window: MashupMainWindow,
    ) -> None:
        apply_studio_dark_palette(qt_app)
        assert isinstance(qt_app.style(), StudioProxyStyle)

        dlg = StudioShortcutsDialog(main_window)
        try:
            assert dlg.windowTitle() != ""
            labels = [lbl.text() for lbl in dlg.findChildren(QtWidgets.QLabel)]
            joined = " ".join(labels)
            assert "Ctrl + E" in joined
            assert "Space" in joined
        finally:
            dlg.close()
            dlg.deleteLater()

        ws = main_window.load_demo_showcase_interactive()
        qt_app.processEvents()
        assert len(ws.manifest.clips) >= 4
        assert main_window.library_dock.model.rowCount() == len(ws.records)
        assert main_window.timeline_widget.state.selected_clip_id == "clip-vox-lead"

    def test_offline_dsp_trimmed_warp_1_anchor_and_rbj_pocket_carve(self) -> None:
        # 1. Trimmed clip with clip-relative time_map must NOT double-subtract source_in_frame
        clip_trimmed = StemClip(
            clip_id="c_trim",
            track_id="t1",
            stem_kind=StemKind.VOCALS,
            source_in_frame=SR,
            source_out_frame=SR * 3,
            timeline_offset_frames=0,
            time_map=(
                WarpAnchor(source_frame=0, target_frame=0),
                WarpAnchor(source_frame=SR, target_frame=40_000),
                WarpAnchor(source_frame=SR * 2, target_frame=80_000),
            ),
        )
        rebased = _rebase_clip_time_map_for_slice(clip_trimmed, SR * 2)
        assert [(a.source_frame, a.target_frame) for a in rebased] == [
            (0, 0),
            (SR, 40_000),
            (SR * 2, 80_000),
        ]

        # Single-anchor clip-relative warp must also stretch cleanly to exact target length
        clip_single = StemClip(
            clip_id="c_1a",
            track_id="t1",
            stem_kind=StemKind.VOCALS,
            source_in_frame=SR,
            source_out_frame=SR * 3,
            timeline_offset_frames=0,
            time_map=(WarpAnchor(source_frame=SR, target_frame=40_000),),
        )
        t2 = np.arange(SR * 2, dtype=np.float64) / float(SR)
        tone2 = (0.3 * np.sin(2.0 * np.pi * 440.0 * t2)).astype(np.float32)
        stereo2 = np.stack([tone2, tone2], axis=1)
        out_single = _apply_offline_clip_dsp(stereo2, clip_single, SR)
        assert out_single.shape == (80_000, 2)

        # 2. 2-Band RBJ Vocal Pocket Carve (-6 dB): cuts 316 Hz & 1732 Hz with zero band-edge boost
        t1 = np.arange(SR, dtype=np.float64) / float(SR)
        clip_carve = StemClip(
            clip_id="c_carve",
            track_id="t1",
            stem_kind=StemKind.OTHER,
            source_in_frame=0,
            source_out_frame=SR,
            timeline_offset_frames=0,
            isolator=IsolatorSettings(vocal_pocket_carve_db=-6.0),
        )
        gains_db: dict[float, float] = {}
        for freq in (100.0, 316.23, 750.0, 1732.05, 3500.0, 8000.0):
            sig = (0.5 * np.sin(2.0 * np.pi * freq * t1)).astype(np.float32)
            st_in = np.stack([sig, sig], axis=1)
            st_out = _apply_offline_clip_dsp(st_in, clip_carve, SR)
            in_rms = float(np.sqrt(np.mean(st_in[SR // 4 :] ** 2)))
            out_rms = float(np.sqrt(np.mean(st_out[SR // 4 :] ** 2)))
            gains_db[freq] = 20.0 * float(np.log10(max(out_rms, 1e-12) / in_rms))
            assert gains_db[freq] <= 0.05
        assert -7.0 < gains_db[316.23] < -5.2
        assert -7.0 < gains_db[1732.05] < -5.2
        assert gains_db[100.0] > -0.6
        assert gains_db[8000.0] > -0.6

        # 3. 4th-order Butterworth 100 Hz HPF (24 dB/oct matching _rt_audio.cpp VocalHighPass4)
        clip_hpf = StemClip(
            clip_id="c_hpf",
            track_id="t1",
            stem_kind=StemKind.LEAD_VOCALS,
            source_in_frame=0,
            source_out_frame=SR,
            timeline_offset_frames=0,
            isolator=IsolatorSettings(high_pass_enabled=True, high_pass_hz=100.0),
        )
        sig40 = (0.5 * np.sin(2.0 * np.pi * 40.0 * t1)).astype(np.float32)
        st40_in = np.stack([sig40, sig40], axis=1)
        st40_out = _apply_offline_clip_dsp(st40_in, clip_hpf, SR)
        att_40_db = 20.0 * float(
            np.log10(
                max(float(np.sqrt(np.mean(st40_out[SR // 2 :] ** 2))), 1e-12)
                / float(np.sqrt(np.mean(st40_in[SR // 2 :] ** 2)))
            )
        )
        assert att_40_db < -28.0  # 24 dB/oct at 40 Hz (~1.32 oct below 100 Hz -> ~-31.8 dB)

    def test_mixer_sync_on_clip_move_delete_undo_hpf_and_context_menu(
        self,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path)
        n_frames = SR * 2
        track = SourceTrackRef(
            track_id="t_sync",
            audio_sha256=_sha("sync_audit"),
            original_filename="vocal_sync.wav",
            duration_frames=n_frames,
            sample_rate_hz=SR,
        )
        clip = StemClip(
            clip_id="c_vox",
            track_id="t_sync",
            stem_kind=StemKind.LEAD_VOCALS,
            source_in_frame=0,
            source_out_frame=n_frames,
            timeline_offset_frames=SR,
            isolator=IsolatorSettings(high_pass_enabled=False, low_gain_db=-6.0, low_kill=True),
        )
        manifest = MashupProjectManifest(
            project_id="p_sync",
            title="Sync Audit",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(clip,),
        )
        mixer = MashupMixer(sample_rate_hz=SR)
        win = MashupMainWindow(
            manifest=manifest,
            mixer=mixer,
            owns_mixer=True,
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            audio = np.full((n_frames, 2), 0.12, dtype=np.float32)
            win.register_clip_audio("c_vox", audio)
            assert "c_vox" in mixer.lane_ids

            # Explicit high_pass_enabled=False on vocal clip must NOT be overridden by mixer
            assert mixer.lane_state("c_vox").high_pass_enabled is False

            # Moving clip on timeline updates live MashupMixer lane offset immediately
            win.timeline_widget.controller.move_clip("c_vox", 0)
            win.timeline_widget.manifest_changed.emit(win.timeline_widget.manifest)
            qt_app.processEvents()
            assert mixer._lanes["c_vox"].timeline_offset_frames == 0

            # Delete + Undo preserves clip-only audio buffer AND restores MashupMixer lane
            win.timeline_widget.controller.set_selected_clip("c_vox")
            win.timeline_widget.remove_selected_clip()
            qt_app.processEvents()
            assert "c_vox" not in mixer.lane_ids

            assert win.timeline_widget.undo() is True
            qt_app.processEvents()
            restored = win.timeline_widget.state.clip_by_id("c_vox")
            assert restored is not None
            assert win._lookup_source_audio_for_clip(restored) is not None
            assert "c_vox" in mixer.lane_ids
            assert mixer.lane_state("c_vox").high_pass_enabled is False

            # Context menu Mute / Reset EQ keeps TransportIsolatorDock strictly in sync
            win.timeline_widget.controller.set_selected_clip("c_vox")
            win.timeline_widget.clip_selected.emit("c_vox")
            qt_app.processEvents()
            win._apply_context_mix_change("c_vox", muted=True)
            qt_app.processEvents()
            assert win.transport_dock.mute_button.isChecked() is True
            win._apply_context_reset_eq("c_vox")
            qt_app.processEvents()
            assert win.transport_dock.low_kill_button.isChecked() is False
            assert win.transport_dock.low_slider.value() == 0
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_import_populates_phrases_and_reopen_restores_cached_mipmaps(
        self,
        qt_app: QtWidgets.QApplication,
        main_window: MashupMainWindow,
        tmp_path: Path,
    ) -> None:
        # 6s 44.1 kHz mono audio with Unicode filename and clear energy shift at 3s
        sr_in = 44_100
        t = np.arange(sr_in * 6, dtype=np.float64) / float(sr_in)
        beat_hz = 128.0 / 60.0
        env = np.where(t < 3.0, 0.22, 0.88)
        mono = (
            env
            * (
                np.exp(-((t * beat_hz) % 1.0) * 20.0) * np.sin(2.0 * np.pi * 65.0 * t)
                + 0.30 * np.sin(2.0 * np.pi * 440.0 * t)
            )
        ).astype(np.float32)
        wav_path = tmp_path / "Café_Nuit_東京_128.wav"
        soundfile.write(wav_path, mono, sr_in)

        clip = main_window.import_audio_file_to_timeline(wav_path)
        assert clip is not None
        track = main_window.timeline_widget.state.track_by_id(clip.track_id)
        assert track is not None
        assert track.sample_rate_hz == SR
        assert len(track.phrases) >= 1

        proj = tmp_path / "reopen_cached.mashup"
        assert main_window.save_project(proj) is True

        # new_project clears bound mipmaps; open_project automatically restores cached .msmp
        main_window.new_project()
        assert len(main_window.timeline_widget._mipmaps) == 0
        assert main_window.open_project(proj) is True
        assert (track.track_id, StemKind.FULL_MIX) in main_window.timeline_widget._mipmaps
        qt_app.processEvents()


# ---------------------------------------------------------------------------
# 8. Final Audit Regressions: Lifecycle, Responsive UX, Stem Separation, Async
# ---------------------------------------------------------------------------


class TestFinalAuditAndPremierUx:
    def test_sequential_window_teardown_zero_call_later_thread_errors(
        self,
        tmp_path: Path,
    ) -> None:
        """Creating & disposing sequential MashupMainWindow instances emits zero stderr errors."""
        script = (
            "import os\n"
            "from pathlib import Path\n"
            "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
            "from PySide6 import QtWidgets\n"
            "import rendercanvas.qt as rqt\n"
            "import rendercanvas.core.coreutils as rcu\n"
            "from mashup_studio.gui_main import MashupMainWindow, capture_window_screenshot\n"
            "app = QtWidgets.QApplication([])\n"
            f"out = Path({str(tmp_path)!r})\n"
            "for i in range(2):\n"
            "    w = MashupMainWindow(no_audio=True)\n"
            "    w.resize(1280, 720)\n"
            "    w.show()\n"
            "    capture_window_screenshot(w, out / f'w{i}.png')\n"
            "    assert len(rqt.loop.get_canvases()) == 1\n"
            "    w.dispose()\n"
            "    w.close()\n"
            "    app.processEvents()\n"
            "    assert len(rqt.loop.get_canvases()) == 0\n"
            "assert rcu._call_later_thread is None\n"
        )
        env = os.environ.copy()
        env["XDG_DATA_HOME"] = str(tmp_path / "xdg_data")
        env["XDG_CACHE_HOME"] = str(tmp_path / "xdg_cache")
        env["XDG_CONFIG_HOME"] = str(tmp_path / "xdg_config")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=False,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        assert "CallLaterThread" not in proc.stderr
        assert "Signal source has been deleted" not in proc.stderr

    def test_harmonic_pills_minor_suffix_and_cross_ring_compatibility_consistency(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
    ) -> None:
        # 1. Minor keys MUST include 'm' suffix; major keys MUST NOT
        assert _format_camelot_pill(CamelotKey.parse("8A")) == "8A Am"
        assert _format_camelot_pill(CamelotKey.parse("2A")) == "2A Ebm"
        assert _format_camelot_pill(CamelotKey.parse("8B")) == "8B C"
        assert _format_camelot_pill(CamelotKey.parse("2B")) == "2B F#"

        badge = main_window.harmonic_badge
        # Unassigned state uses neutral pill styling (never red split warning)
        badge.set_badge_state(HarmonicMatchViewModel.compute_state(None, CamelotKey.parse("8A")))
        assert badge._target_key_pill.text() == "8A Am"
        assert badge._applied_key_pill.property("role") == "neutral"

        # 2A minor vocal vs 8A minor target shows "2A Ebm" and "8A Am"
        st_split = HarmonicMatchViewModel.compute_state(
            CamelotKey.parse("2A"),
            CamelotKey.parse("8A"),
            selected_clip_id="vox-1",
            selected_is_vocal=True,
        )
        badge.set_badge_state(st_split)
        assert badge._src_key_pill.text() == "2A Ebm"
        assert badge._target_key_pill.text() == "8A Am"

        # 2. Cross-ring neighbors (7B / 9B vs 8A) MUST agree across ViewModel & Library proxy
        master = CamelotKey.parse("8A")
        for cross_code in ("7B", "9B"):
            cross_key = CamelotKey.parse(cross_code)
            assert cross_key.is_harmonically_compatible(master) is False
            vm_state = HarmonicMatchViewModel.compute_state(
                cross_key,
                master,
                selected_clip_id="c-cross",
                selected_is_vocal=True,
            )
            assert vm_state.is_currently_compatible is False
            assert vm_state.recommended_compatible_key is not None
            assert vm_state.recommended_compatible_key.is_harmonically_compatible(master) is True

        # Same-ring neighbors (7A / 9A) and relative mode (8B) remain compatible with 8A
        for ok_code in ("7A", "8A", "9A", "8B"):
            ok_key = CamelotKey.parse(ok_code)
            assert ok_key.is_harmonically_compatible(master) is True
            vm_state = HarmonicMatchViewModel.compute_state(
                ok_key,
                master,
                selected_clip_id="c-ok",
                selected_is_vocal=True,
            )
            assert vm_state.is_currently_compatible is True

        # Verify TrackLibraryFilterProxyModel matches identically on 7B, 9B, 7A, 8A, 9A, 8B
        tracks = [
            _make_track(f"t-{code}", f"{code}.flac", bpm=128.0, camelot=code)
            for code in ("7B", "9B", "7A", "8A", "9A", "8B")
        ]
        main_window.library_dock.set_records(tracks)
        main_window.library_dock.set_master_key(master)
        main_window.library_dock.compatible_only_check.setChecked(True)
        qt_app.processEvents()
        visible_codes = {
            str(
                main_window.library_dock.proxy_model.data(
                    main_window.library_dock.proxy_model.index(r, int(TrackLibraryColumn.CAMELOT))
                )
            )
            for r in range(main_window.library_dock.proxy_model.rowCount())
        }
        assert visible_codes == {"7A", "8A", "9A", "8B"}

        # 3. Exhaustive 24x24 Camelot matrix agrees with CamelotKey.is_harmonically_compatible()
        #    and avoids misleading "compatible neighbor" wording when only exact/relative matches.
        all_keys = [CamelotKey(n, r) for r in (CamelotRing.A, CamelotRing.B) for n in range(1, 13)]
        for src_k in all_keys:
            for tgt_k in all_keys:
                st_all = HarmonicMatchViewModel.compute_state(
                    src_k,
                    tgt_k,
                    selected_clip_id="c-matrix",
                    selected_is_vocal=True,
                )
                assert st_all.is_currently_compatible is src_k.is_harmonically_compatible(tgt_k)
                assert st_all.recommended_compatible_key is not None
                assert st_all.recommended_compatible_key.is_harmonically_compatible(tgt_k) is True
                if st_all.recommended_compatible_shift == st_all.exact_shift:
                    assert "compatible neighbor" not in st_all.badge_summary.lower()

    def test_responsive_layout_snap_eliding_library_columns_and_empty_overlay(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        # 1. Snap combo has sufficient width for "Snap: 16B" without clipping
        snap = main_window.timeline_workspace.snap_combo
        assert snap.width() >= 90
        snap.setCurrentIndex(3)
        assert snap.currentText() == "Snap: 16B"

        # 2. Empty workspace shows native Qt EmptyWorkspaceOverlay (clickable buttons + DnD)
        main_window.new_project()
        main_window.resize(1100, 700)
        main_window.show()
        qt_app.processEvents()
        overlay = main_window.timeline_workspace.empty_state_overlay
        assert isinstance(overlay, EmptyWorkspaceOverlay)
        assert overlay.isVisible() is True
        assert overlay.import_button.isEnabled() is True
        assert overlay.load_demo_button.isEnabled() is True
        assert overlay.open_project_button.isEnabled() is True
        assert main_window.timeline_widget.show_gpu_empty_card is False

        # Offscreen screenshot composites the native Qt empty-state card cleanly
        empty_png = tmp_path / "empty_overlay.png"
        capture_window_screenshot(main_window, empty_png)
        assert empty_png.is_file()
        assert empty_png.stat().st_size > 8_000

        # 3. Loading demo auto-hides empty overlay; TrackLibraryDock hides secondary columns
        #    and stretches Track cleanly without horizontal scrollbar overflow at 1100x700.
        main_window.load_demo_showcase(tmp_path / "demo_mm")
        main_window.resize(1100, 700)
        qt_app.processEvents()
        assert overlay.isVisible() is False

        lib_view = main_window.library_dock.table_view
        for col in (
            TrackLibraryColumn.TITLE,
            TrackLibraryColumn.BPM,
            TrackLibraryColumn.CAMELOT,
            TrackLibraryColumn.OPEN_KEY,
        ):
            assert not lib_view.isColumnHidden(int(col))
        for sec_col in (
            TrackLibraryColumn.KEY,
            TrackLibraryColumn.TUNING,
            TrackLibraryColumn.DURATION,
            TrackLibraryColumn.LUFS,
            TrackLibraryColumn.PHRASES,
        ):
            assert lib_view.isColumnHidden(int(sec_col))
        assert lib_view.horizontalScrollBar().maximum() == 0

        # 4. TransportIsolatorDock header uses _ElidingLabel preserving full text
        hdr_lbl = main_window.transport_dock._clip_header_label
        assert isinstance(hdr_lbl, _ElidingLabel)
        assert "SELECTED CLIP ISOLATOR" in hdr_lbl.text()

        # 5. Minimum 1024x640 viewport has zero Row 1 / Row 2 overlaps and zero toolbar overflow
        main_window.resize(1024, 640)
        qt_app.processEvents()
        qt_app.processEvents()
        ws = main_window.timeline_workspace
        row1_vis = [
            w_item
            for w_item in (
                ws._playhead_lcd,
                ws._zoom_out_btn,
                ws._zoom_in_btn,
                ws._zoom_fit_btn,
                ws._snap_combo,
                ws._lane_mode_combo,
                ws._dup_clip_btn,
                ws._del_clip_btn,
                ws._undo_btn,
                ws._redo_btn,
            )
            if w_item.isVisible()
        ]
        for left_w, right_w in itertools.pairwise(row1_vis):
            assert left_w.geometry().right() < right_w.geometry().left()
        row2_vis = [
            w_item
            for w_item in (
                ws._grid_lbl,
                ws._grid_x2_btn,
                ws._grid_half_btn,
                ws._grid_two_thirds_btn,
                ws._preset_lbl,
                ws._bpm_preset_combo,
                ws._slip_lbl,
                ws._slip_left_btn,
                ws._slip_right_btn,
                ws._slip_reset_btn,
            )
            if w_item.isVisible()
        ]
        for left_w, right_w in itertools.pairwise(row2_vis):
            assert left_w.geometry().right() < right_w.geometry().left()
        main_tb = main_window.findChild(QtWidgets.QToolBar, "MainStudioToolbar")
        assert main_tb is not None
        ext_btn = main_tb.findChild(QtWidgets.QToolButton, "qt_toolbar_ext_button")
        assert ext_btn is None or not ext_btn.isVisible()

        # 6. Returning to empty project re-shows overlay with pixel-exact geometry & accepts DnD
        main_window.new_project()
        main_window.library_dock.setVisible(False)
        qt_app.processEvents()
        assert overlay.isVisible() is True
        assert overlay.geometry() == main_window.timeline_widget.geometry()
        main_window.library_dock.setVisible(True)
        qt_app.processEvents()
        assert overlay.geometry() == main_window.timeline_widget.geometry()

        drop_wav = tmp_path / "overlay_drop.wav"
        tone = np.zeros((SR, 2), dtype=np.float32)
        tone[:, 0] = 0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(SR) / SR)
        tone[:, 1] = tone[:, 0]
        soundfile.write(drop_wav, tone, SR, subtype="FLOAT")
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(drop_wav))])
        drop_pos = QtCore.QPointF(overlay.width() * 0.5, overlay.height() * 0.5)
        imported_from_drop: list[object] = []
        main_window.audio_import_finished.connect(imported_from_drop.append)
        enter_ev = QtGui.QDragEnterEvent(
            drop_pos,
            QtCore.Qt.DropAction.CopyAction,
            mime,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        drop_ev = QtGui.QDropEvent(
            drop_pos,
            QtCore.Qt.DropAction.CopyAction,
            mime,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(overlay, enter_ev)
        assert enter_ev.isAccepted() is True
        QtWidgets.QApplication.sendEvent(overlay, drop_ev)
        assert drop_ev.isAccepted() is True
        deadline = time.monotonic() + 10.0
        while not imported_from_drop and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.01)
        qt_app.processEvents()
        assert len(imported_from_drop) == 1
        assert overlay.isVisible() is False

    def test_dialogs_polish_async_workers_and_focus_out_space_reset(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        # 1. FocusOut resets WaveformTimelineWidget._space_held and _TimelineEventFilter
        tw = main_window.timeline_widget
        tw.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Space,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert bool(getattr(tw, "_space_held", False)) is True
        tw.focusOutEvent(QtGui.QFocusEvent(QtCore.QEvent.Type.FocusOut))
        assert bool(getattr(tw, "_space_held", True)) is False

        # 2. ExportMashupDialog copy polish + non-blocking async_export background QThread
        audio = np.zeros((SR, 2), dtype=np.float32)
        audio[:, 0] = 0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(SR) / SR)
        audio[:, 1] = audio[:, 0]
        exp_dlg = main_window.create_export_dialog(
            default_output_dir=tmp_path / "exports",
            audio_provider=lambda _m: audio,
            async_export=True,
        )
        try:
            assert "mutagen" not in exp_dlg.status_label.text().lower()
            assert exp_dlg.artist_edit.placeholderText() == "e.g. DJ Name / Artist"
            done_results: list[object] = []
            exp_dlg.export_completed.connect(done_results.append)
            exp_dlg.export_button.click()
            deadline = time.monotonic() + 10.0
            while not done_results and time.monotonic() < deadline:
                qt_app.processEvents()
                time.sleep(0.01)
            assert len(done_results) == 1
            assert exp_dlg.last_result is not None
            assert exp_dlg.last_result.output_path.is_file()
        finally:
            exp_dlg.close()
            exp_dlg.deleteLater()
            qt_app.processEvents()

        # 3. ModelManagerDialog header banner + non-blocking async download
        payload = b"track-b-async-model-weights-payload"
        sha = hashlib.sha256(payload).hexdigest()
        mm = ModelManager(models_dir=tmp_path / "models")
        mm.register_model(
            ModelCatalogEntry(
                checkpoint=ModelCheckpointRef(
                    model_id="async-test-model",
                    filename="async_test.onnx",
                    sha256=sha,
                    code_license="MIT",
                    weights_tier=ModelLicenseTier.MIT,
                    attribution="Async Test MIT",
                ),
                display_name="Async Test Model",
                family="test",
                task=ModelTask.VOCAL_SEPARATION,
                output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
                download_url="https://example.invalid/async_test.onnx",
            )
        )

        def _fake_dl(_entry: ModelCatalogEntry, dest: Path) -> None:
            dest.write_bytes(payload)

        mm_dlg = ModelManagerDialog(mm, downloader=_fake_dl)
        try:
            assert mm_dlg.findChild(QtWidgets.QFrame, "DialogHeaderBanner") is not None
            row = mm_dlg.catalog_model.row_for_model_id("async-test-model")
            assert row is not None
            mm_dlg.catalog_view.selectRow(row)
            dl_events: list[tuple[bool, str]] = []
            mm_dlg.download_finished.connect(lambda ok, mid: dl_events.append((ok, mid)))
            assert mm_dlg.start_download_selected_async() is True
            deadline = time.monotonic() + 5.0
            while not dl_events and time.monotonic() < deadline:
                qt_app.processEvents()
                time.sleep(0.01)
            assert dl_events == [(True, "async-test-model")]
            assert mm_dlg.catalog_model.status_for_model("async-test-model") is (
                ModelStatusKind.VERIFIED_OK
            )
        finally:
            mm_dlg.close()
            mm_dlg.deleteLater()
            qt_app.processEvents()

        # 4. Non-blocking interactive audio import via import_audio_files_async
        wav_path = tmp_path / "async_import_track.wav"
        soundfile.write(wav_path, audio, SR, subtype="FLOAT")
        imported_batches: list[object] = []
        callback_threads: list[QtCore.QThread | None] = []

        def _on_import_done(res: object) -> None:
            callback_threads.append(QtCore.QThread.currentThread())
            imported_batches.append(res)

        main_window.audio_import_finished.connect(_on_import_done)
        assert main_window.import_audio_files_async([wav_path], zoom_to_fit=True) is True
        deadline = time.monotonic() + 10.0
        while not imported_batches and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.01)
        qt_app.processEvents()
        assert len(imported_batches) == 1
        assert callback_threads == [qt_app.thread()]
        batch = imported_batches[0]
        assert isinstance(batch, list)
        assert len(batch) == 1
        assert main_window.status_progress_bar.isVisible() is False

    def test_interactive_stem_separation_dialog_and_4stem_lane_workflow(
        self,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        tmp_path: Path,
    ) -> None:
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path / "appdata")
        models_dir = tmp_path / "models"
        models_dir.mkdir()
        mm = ModelManager(models_dir=models_dir)
        win = MashupMainWindow(
            model_manager=mm,
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            # Tools -> Separate Stems... action wired with Ctrl+Shift+T shortcut
            assert win.separate_stems_action.shortcut() == QtGui.QKeySequence("Ctrl+Shift+T")

            # Load a 1s synthetic stereo mix track
            n_frames = SR
            t = np.arange(n_frames, dtype=np.float64) / float(SR)
            drums = (0.20 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
            bass = (0.20 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
            other = (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            vocals = (0.25 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
            mix_stereo = np.column_stack([drums + bass + other + vocals] * 2).astype(np.float32)
            wav_path = tmp_path / "full_mix_track.wav"
            soundfile.write(wav_path, mix_stereo, SR, subtype="FLOAT")

            clip = win.import_audio_file_to_timeline(wav_path, stem_kind=StemKind.FULL_MIX)
            assert clip is not None
            track_id = clip.track_id

            # 1. With NO separation models installed: CTA button shown, Separate disabled
            dlg_empty = win.create_stem_separation_dialog(track_id)
            assert isinstance(dlg_empty, StemSeparationDialog)
            try:
                assert dlg_empty.separate_button.isEnabled() is False
                assert dlg_empty.open_model_manager_button.isVisibleTo(dlg_empty) is True
            finally:
                dlg_empty.close()
                dlg_empty.deleteLater()
                qt_app.processEvents()

            # 2. Register & install a Track-B 4-stem checkpoint and run via fake separator
            ckpt_bytes = b"track-b-4stem-test-onnx"
            ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()
            (models_dir / "track_b_4stem.onnx").write_bytes(ckpt_bytes)
            mm.register_model(
                ModelCatalogEntry(
                    checkpoint=ModelCheckpointRef(
                        model_id="track-b-4stem-test",
                        filename="track_b_4stem.onnx",
                        sha256=ckpt_sha,
                        code_license="MIT",
                        weights_tier=ModelLicenseTier.MIT,
                        attribution="Test 4-Stem MIT",
                    ),
                    display_name="Test 4-Stem Separator",
                    family="test",
                    task=ModelTask.MULTI_STEM_4,
                    output_stems=(StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.VOCALS),
                )
            )

            cache_store = DiskStemCacheStore(cache_dir=tmp_path / "stem_cache")
            stem_arrays: dict[StemKind, np.ndarray] = {
                StemKind.DRUMS: np.column_stack([drums, drums]).astype(np.float32),
                StemKind.BASS: np.column_stack([bass, bass]).astype(np.float32),
                # Deliberately perturb OTHER slightly so phase-exact subtraction proves correction
                StemKind.OTHER: np.column_stack([other * 0.8, other * 0.8]).astype(np.float32),
                StemKind.VOCALS: np.column_stack([vocals, vocals]).astype(np.float32),
            }

            class _FakeJob:
                def __init__(
                    self,
                    res: SeparationJobResult,
                    *,
                    cancel_event: bool = False,
                ) -> None:
                    self._res = res
                    self._cancelled = cancel_event
                    self.progress = (2, 2)
                    self.state = JobState.RUNNING

                def cancel(self) -> bool:
                    self._cancelled = True
                    self.state = JobState.CANCELLED
                    return True

                def result(self) -> SeparationJobResult:
                    if self._cancelled:
                        raise SeparationCancelledError("Cancelled by user.")
                    self.state = JobState.SUCCEEDED
                    return self._res

            class _FakeSeparator:
                def __init__(self, *, cancel_on_run: bool = False) -> None:
                    self.cache_store = cache_store
                    self.cancel_on_run = cancel_on_run

                def submit_separation(
                    self,
                    *,
                    source_path: Path,
                    source_audio_sha256: str,
                    params: StemSeparationParams,
                    stems: tuple[StemKind, ...],
                ) -> _FakeJob:
                    del source_path
                    stem_keys: dict[StemKind, StemCacheKey] = {}
                    cache_paths: dict[StemKind, Path] = {}
                    for sk in stems:
                        key = StemCacheKey(
                            source_audio_sha256=source_audio_sha256,
                            stem_kind=sk,
                            params=params,
                        )
                        p = cache_store.put_stem(key, stem_arrays[sk])
                        stem_keys[sk] = key
                        cache_paths[sk] = p
                    res = SeparationJobResult(
                        job_id="job-test-1",
                        worker_pid=os.getpid(),
                        stem_keys=stem_keys,
                        cache_paths=cache_paths,
                        telemetry=SeparationInferenceTelemetry(
                            forward_passes=2,
                            chunk_count=1,
                            overlap=params.overlap,
                            segment_frames=n_frames,
                            hop_frames=max(1, n_frames // params.overlap),
                            input_domain=ModelInputDomain.TIME,
                            session_telemetry=SeparationSessionTelemetry(
                                requested_providers=("CPUExecutionProvider",),
                                active_providers=("CPUExecutionProvider",),
                                fell_back_to_cpu=False,
                                fallback_reason=None,
                                directml_configured=False,
                                enable_mem_pattern=True,
                                execution_mode="sequential",
                            ),
                        ),
                    )
                    return _FakeJob(res, cancel_event=self.cancel_on_run)

            # 2a. Full separation updates track to 4-stem lanes + binds 4 RGB mipmaps + phase null
            dlg = win.create_stem_separation_dialog(
                track_id,
                separator=cast("SubprocessStemSeparator", _FakeSeparator()),
            )
            assert isinstance(dlg, StemSeparationDialog)
            try:
                assert dlg.separate_button.isEnabled() is True
                assert dlg.open_model_manager_button.isVisibleTo(dlg) is False
                assert dlg.selected_overlap() is OverlapMode.BALANCED
                dlg.phase_subtraction_checkbox.setChecked(True)
                dlg.bleed_gate_checkbox.setChecked(False)

                completed: list[tuple[str, object, str]] = []
                dlg.separation_completed.connect(
                    lambda tid, st, mid: completed.append((tid, st, mid))
                )
                assert dlg.start_separation() is True
                deadline = time.monotonic() + 10.0
                while not completed and time.monotonic() < deadline:
                    qt_app.processEvents()
                    time.sleep(0.01)

                assert len(completed) == 1
                assert dlg.progress_bar.value() == 100
                track_clips = [c for c in win.manifest.clips if c.track_id == track_id]
                stem_kinds = {c.stem_kind for c in track_clips}
                assert stem_kinds == {
                    StemKind.DRUMS,
                    StemKind.BASS,
                    StemKind.OTHER,
                    StemKind.VOCALS,
                }
                assert (
                    win.timeline_widget.state.lane_modes[track_id]
                    is LaneDisplayMode.EXPANDED_STACKED
                )
                for sk in (StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.VOCALS):
                    assert (track_id, sk) in win.timeline_widget._mipmaps

                # Verify phase-exact subtraction restored DRUMS + BASS + OTHER + VOCALS == mix
                reconstructed = sum(
                    win._track_stem_audio_buffers[(track_id, sk)].astype(np.float64)
                    for sk in (StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.VOCALS)
                )
                np.testing.assert_allclose(reconstructed, mix_stereo, atol=1e-5)

                # Single Undo restores original FULL_MIX clip cleanly
                assert win.timeline_widget.undo() is True
                qt_app.processEvents()
                reverted = [c for c in win.manifest.clips if c.track_id == track_id]
                assert len(reverted) == 1
                assert reverted[0].stem_kind is StemKind.FULL_MIX
            finally:
                dlg.close()
                dlg.deleteLater()
                qt_app.processEvents()

            # 2b. Cancelled separation updates status cleanly without modifying timeline
            dlg_cancel = win.create_stem_separation_dialog(
                track_id,
                separator=cast("SubprocessStemSeparator", _FakeSeparator(cancel_on_run=True)),
            )
            assert isinstance(dlg_cancel, StemSeparationDialog)
            try:
                assert dlg_cancel.start_separation() is True
                deadline = time.monotonic() + 5.0
                while dlg_cancel.is_running and time.monotonic() < deadline:
                    qt_app.processEvents()
                    time.sleep(0.01)
                qt_app.processEvents()
                assert "cancelled" in dlg_cancel.status_label.text().lower()
            finally:
                dlg_cancel.close()
                dlg_cancel.deleteLater()
                qt_app.processEvents()
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_dialog_close_during_active_background_workers_zero_qthread_abort(
        self,
        tmp_path: Path,
    ) -> None:
        """Closing/deleting dialogs while async downloads or exports run must never SIGABRT."""
        mm_script = (
            "import hashlib, os, time\n"
            "from pathlib import Path\n"
            "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
            "from PySide6 import QtCore, QtWidgets\n"
            "from mashup_studio.contracts import ModelCheckpointRef, ModelLicenseTier, StemKind\n"
            "from mashup_studio.gui_main import ModelManagerDialog\n"
            "from mashup_studio.model_manager import ModelCatalogEntry, ModelManager, ModelTask\n"
            "app = QtWidgets.QApplication([])\n"
            f"root = Path({str(tmp_path / 'mm_close')!r})\n"
            "payload = b'slow-model-bytes'\n"
            "mm = ModelManager(models_dir=root / 'models')\n"
            "mm.register_model(ModelCatalogEntry(\n"
            "    checkpoint=ModelCheckpointRef(\n"
            "        model_id='slow-dl-model', filename='slow.onnx',\n"
            "        sha256=hashlib.sha256(payload).hexdigest(), code_license='MIT',\n"
            "        weights_tier=ModelLicenseTier.MIT, attribution='Test',\n"
            "    ),\n"
            "    display_name='Slow Model', family='test', task=ModelTask.VOCAL_SEPARATION,\n"
            "    output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),\n"
            "    download_url='https://example.invalid/slow.onnx',\n"
            "))\n"
            "def slow_dl(_e, dest):\n"
            "    time.sleep(0.6)\n"
            "    dest.write_bytes(payload)\n"
            "dlg = ModelManagerDialog(mm, downloader=slow_dl)\n"
            "row = dlg.catalog_model.row_for_model_id('slow-dl-model')\n"
            "assert row is not None\n"
            "dlg.catalog_view.selectRow(row)\n"
            "assert dlg.start_download_selected_async() is True\n"
            "app.processEvents()\n"
            "dlg.accept()\n"
            "dlg.deleteLater()\n"
            "QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)\n"
            "app.processEvents()\n"
        )
        exp_script = (
            "import os, time\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
            "from PySide6 import QtCore, QtWidgets\n"
            "from mashup_studio.gui_main import (\n"
            "    ExportMashupDialog, create_default_project_manifest\n"
            ")\n"
            "app = QtWidgets.QApplication([])\n"
            "manifest = create_default_project_manifest()\n"
            "def slow_provider(_m):\n"
            "    time.sleep(2.0)\n"
            "    return np.zeros((44100, 2), dtype=np.float32)\n"
            f"out_dir = Path({str(tmp_path / 'exp_close')!r})\n"
            "dlg = ExportMashupDialog(\n"
            "    manifest, default_output_dir=out_dir,\n"
            "    audio_provider=slow_provider, async_export=True,\n"
            ")\n"
            "assert dlg.start_export_async() is True\n"
            "app.processEvents()\n"
            "dlg.reject()\n"
            "dlg.deleteLater()\n"
            "QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)\n"
            "app.processEvents()\n"
        )
        for label, script in (
            ("ModelManagerDialog", mm_script),
            ("ExportMashupDialog", exp_script),
        ):
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            assert proc.returncode == 0, f"{label} crashed: rc={proc.returncode}, {proc.stderr}"
            assert "Destroyed while thread" not in proc.stderr

    def test_stem_post_process_bleed_gate_preserves_phase_exact_null_sum(self) -> None:
        """Combining Wiener bleed gate + phase-exact subtraction preserves exact null sum."""
        t = np.linspace(0.0, 1.0, SR, endpoint=False, dtype=np.float32)
        voc = np.column_stack([0.30 * np.sin(2.0 * np.pi * 440.0 * t)] * 2).astype(np.float32)
        drums = np.column_stack([0.20 * np.sin(2.0 * np.pi * 90.0 * t)] * 2).astype(np.float32)
        bass = np.column_stack([0.20 * np.sin(2.0 * np.pi * 60.0 * t)] * 2).astype(np.float32)
        other = np.column_stack([0.15 * np.sin(2.0 * np.pi * 880.0 * t)] * 2).astype(np.float32)
        mix = (voc + drums + bass + other).astype(np.float32)
        noisy_voc = (voc + 0.06 * drums).astype(np.float32)

        out4 = _post_process_separated_stems(
            mix,
            {
                StemKind.DRUMS: drums,
                StemKind.BASS: bass,
                StemKind.OTHER: other,
                StemKind.VOCALS: noisy_voc,
            },
            SR,
            phase_exact_subtraction=True,
            apply_bleed_gate=True,
        )
        sum4 = (
            out4[StemKind.DRUMS].astype(np.float64)
            + out4[StemKind.BASS].astype(np.float64)
            + out4[StemKind.OTHER].astype(np.float64)
            + out4[StemKind.VOCALS].astype(np.float64)
        )
        np.testing.assert_allclose(sum4, mix, atol=1e-5)

        out2 = _post_process_separated_stems(
            mix,
            {
                StemKind.VOCALS: noisy_voc,
                StemKind.INSTRUMENTAL: (drums + bass + other).astype(np.float32),
            },
            SR,
            phase_exact_subtraction=True,
            apply_bleed_gate=True,
        )
        np.testing.assert_allclose(
            out2[StemKind.VOCALS].astype(np.float64)
            + out2[StemKind.INSTRUMENTAL].astype(np.float64),
            mix,
            atol=1e-5,
        )

        out_inst = _post_process_separated_stems(
            mix,
            {StemKind.INSTRUMENTAL: (drums + bass + other + 0.03 * voc).astype(np.float32)},
            SR,
            phase_exact_subtraction=True,
            apply_bleed_gate=True,
        )
        assert StemKind.VOCALS in out_inst
        np.testing.assert_allclose(
            out_inst[StemKind.VOCALS].astype(np.float64)
            + out_inst[StemKind.INSTRUMENTAL].astype(np.float64),
            mix,
            atol=1e-5,
        )

    def test_stem_partition_replacement_trim_preservation_and_header_context(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        """Re-separating replaces conflicting stems, keeps trims, & header r-click works."""
        main_window.load_demo_showcase(tmp_path / "demo_mm")
        main_window.resize(1280, 720)
        main_window.show()
        qt_app.processEvents()

        # 1. Right-clicking left-gutter track header records last_context_track_id
        layout = main_window.timeline_widget.state.compute_layout()
        track_hdr = next(lane for lane in layout.lanes if lane.is_track_header)
        hdr_pt = QtCore.QPointF(track_hdr.header_x + 18.0, track_hdr.y + 8.0)
        ctx_hits: list[tuple[object, str | None]] = []

        def _capture_ctx(cid: object, _pt: object) -> None:
            ctx_hits.append((cid, main_window.timeline_widget.last_context_track_id))

        main_window.timeline_widget.context_menu_requested.disconnect()
        main_window.timeline_widget.context_menu_requested.connect(_capture_ctx)
        main_window.timeline_widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                hdr_pt,
                hdr_pt,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert ctx_hits == [(None, track_hdr.track_id)]

        # 2. Running 2-stem on a 4-stem track replaces DRUMS/BASS/OTHER (no double instrumental!)
        inst_track = main_window.timeline_widget.state.track_by_id("track-inst")
        assert inst_track is not None
        dummy_inst = np.full((inst_track.duration_frames, 2), 0.1, dtype=np.float32)
        main_window._apply_separated_stems_to_track(
            "track-inst",
            {StemKind.VOCALS: dummy_inst, StemKind.INSTRUMENTAL: dummy_inst},
            "uvr-2stem",
        )
        assert [c.stem_kind for c in main_window.manifest.clips if c.track_id == "track-inst"] == [
            StemKind.VOCALS,
            StemKind.INSTRUMENTAL,
        ]

        # Export renderer handles 2-stem (VOCALS + INSTRUMENTAL) cleanly into 4 NI stem groups
        master_mix, ni_stems = main_window.render_project_for_export()
        assert master_mix.shape[0] > 0
        assert set(ni_stems.keys()) == {
            StemKind.DRUMS,
            StemKind.BASS,
            StemKind.OTHER,
            StemKind.VOCALS,
        }
        assert float(np.max(np.abs(ni_stems[StemKind.OTHER]))) > 0.0

        # 3. Running 4-stem after 2-stem removes stale INSTRUMENTAL cleanly
        main_window._apply_separated_stems_to_track(
            "track-inst",
            {
                StemKind.DRUMS: dummy_inst,
                StemKind.BASS: dummy_inst,
                StemKind.OTHER: dummy_inst,
                StemKind.VOCALS: dummy_inst,
            },
            "scnet-4stem",
        )
        assert [c.stem_kind for c in main_window.manifest.clips if c.track_id == "track-inst"] == [
            StemKind.DRUMS,
            StemKind.BASS,
            StemKind.OTHER,
            StemKind.VOCALS,
        ]

        # 4. Separating trimmed LEAD_VOCALS replaces it cleanly & keeps trim + warp anchors
        vox_track = main_window.timeline_widget.state.track_by_id("track-vox")
        assert vox_track is not None
        vox_clip = next(c for c in main_window.manifest.clips if c.track_id == "track-vox")
        trimmed_span = vox_clip.source_out_frame - 10_000
        trimmed_vox = replace(
            vox_clip,
            source_in_frame=10_000,
            source_out_frame=vox_clip.source_out_frame,
            time_map=(
                WarpAnchor(0, 0),
                WarpAnchor(trimmed_span // 2, trimmed_span // 2 + 400),
                WarpAnchor(trimmed_span, trimmed_span + 800),
            ),
        )
        main_window.timeline_widget.set_manifest(
            replace(
                main_window.manifest,
                clips=tuple(
                    trimmed_vox if c.clip_id == vox_clip.clip_id else c
                    for c in main_window.manifest.clips
                ),
            ),
            reset_undo=False,
            record_undo=False,
        )
        dummy_vox = np.full((vox_track.duration_frames, 2), 0.1, dtype=np.float32)
        created_vox = main_window._apply_separated_stems_to_track(
            "track-vox",
            {StemKind.VOCALS: dummy_vox, StemKind.INSTRUMENTAL: dummy_vox},
            "uvr-2stem",
        )
        assert [c.stem_kind for c in main_window.manifest.clips if c.track_id == "track-vox"] == [
            StemKind.VOCALS,
            StemKind.INSTRUMENTAL,
        ]
        assert all(c.source_in_frame == 10_000 and len(c.time_map) == 3 for c in created_vox)

    def test_timeline_context_menu_actions_preserve_track_id_on_qaction_trigger(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """Triggering real QActions from clip & header context menus passes track_id, not False."""
        main_window.load_demo_showcase(tmp_path / "demo_mm")
        main_window.resize(1280, 720)
        main_window.show()
        qt_app.processEvents()

        sep_calls: list[object] = []
        monkeypatch.setattr(
            main_window,
            "open_stem_separation_dialog",
            lambda tid=None: sep_calls.append(tid),
        )

        # Helper: invoke real _on_timeline_context_menu, intercept _exec_context_menu, trigger
        def _trigger_menu_action(clip_id: object, action_text: str) -> None:
            found_action: list[QtGui.QAction] = []

            def _fake_exec_menu(menu: QtWidgets.QMenu, _pos: QtCore.QPoint) -> QtGui.QAction | None:
                try:
                    for act in menu.actions():
                        if act.text() == action_text:
                            found_action.append(act)
                            act.trigger()  # Emits QAction.triggered(bool) with False
                            return act
                    return None
                finally:
                    menu.deleteLater()

            monkeypatch.setattr(main_window, "_exec_context_menu", _fake_exec_menu)
            main_window._on_timeline_context_menu(clip_id, QtCore.QPoint(100, 100))
            qt_app.processEvents()
            assert len(found_action) == 1, f"Action {action_text!r} not found in context menu"

        # 1. Clip context menu: Separate Stems... & Cycle Stem Lane Display Mode
        vox_clip = next(c for c in main_window.manifest.clips if c.track_id == "track-vox")
        main_window.timeline_widget.controller.set_selected_clip(vox_clip.clip_id)
        mode_before = main_window.timeline_widget.state.lane_modes.get(
            "track-vox", LaneDisplayMode.COLLAPSED
        )

        _trigger_menu_action(vox_clip.clip_id, "Separate Stems...")
        assert sep_calls == ["track-vox"]
        assert isinstance(sep_calls[-1], str)

        _trigger_menu_action(vox_clip.clip_id, "Cycle Stem Lane Display Mode")
        mode_after = main_window.timeline_widget.state.lane_modes["track-vox"]
        assert mode_after is not mode_before

        # Also verify clip Mute/Solo/Reset EQ/Reset Pitch actions trigger cleanly
        _trigger_menu_action(vox_clip.clip_id, "Mute Clip")
        clip_now = main_window.timeline_widget.state.clip_by_id(vox_clip.clip_id)
        assert clip_now is not None
        assert clip_now.muted is True
        _trigger_menu_action(vox_clip.clip_id, "Unmute Clip")
        clip_now = main_window.timeline_widget.state.clip_by_id(vox_clip.clip_id)
        assert clip_now is not None
        assert clip_now.muted is False

        # 2. Left-gutter track header context menu (clip_id=None, last_context_track_id set)
        sep_calls.clear()
        main_window.timeline_widget._last_context_track_id = "track-inst"
        inst_mode_before = main_window.timeline_widget.state.lane_modes["track-inst"]

        _trigger_menu_action(None, "Separate Stems...")
        assert sep_calls == ["track-inst"]
        assert isinstance(sep_calls[-1], str)

        _trigger_menu_action(None, "Cycle Stem Lane Display Mode")
        inst_mode_after = main_window.timeline_widget.state.lane_modes["track-inst"]
        assert inst_mode_after is not inst_mode_before

    def test_stem_separation_dialog_close_mid_job_zero_deleted_qtimer_error(
        self,
        tmp_path: Path,
    ) -> None:
        """Closing & deleting StemSeparationDialog mid-job must not crash on deleted QTimer."""
        base_script = """
import hashlib, os, time
from pathlib import Path
import numpy as np
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PySide6 import QtCore, QtWidgets
from mashup_studio.contracts import (
    ModelCheckpointRef, ModelLicenseTier, SourceTrackRef,
    StemCacheKey, StemKind, StemSeparationParams,
)
from mashup_studio.gui_main import StemSeparationDialog
from mashup_studio.model_manager import ModelCatalogEntry, ModelManager, ModelTask
from mashup_studio.sep_worker import (
    DiskStemCacheStore, JobState, ModelInputDomain,
    SeparationInferenceTelemetry, SeparationJobResult, SeparationSessionTelemetry,
)

app = QtWidgets.QApplication([])
root = Path({root!r})
models_dir = root / 'models'
models_dir.mkdir(parents=True, exist_ok=True)
ckpt_bytes = b'sep-teardown-test-onnx'
(models_dir / 'sep_teardown.onnx').write_bytes(ckpt_bytes)
mm = ModelManager(models_dir=models_dir)
mm.register_model(ModelCatalogEntry(
    checkpoint=ModelCheckpointRef(
        model_id='sep-teardown-model',
        filename='sep_teardown.onnx',
        sha256=hashlib.sha256(ckpt_bytes).hexdigest(),
        code_license='MIT',
        weights_tier=ModelLicenseTier.MIT,
        attribution='Test MIT',
    ),
    display_name='Teardown Test Separator',
    family='test',
    task=ModelTask.VOCAL_SEPARATION,
    output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
))

sr = 48_000
audio = np.full((sr // 2, 2), 0.1, dtype=np.float32)
track = SourceTrackRef(
    track_id='t-td',
    audio_sha256=hashlib.sha256(b'td-audio').hexdigest(),
    original_filename='td.wav',
    duration_frames=audio.shape[0],
    sample_rate_hz=sr,
)
cache_store = DiskStemCacheStore(cache_dir=root / 'cache')

class _SlowJob:
    def __init__(self, res, fail_mode):
        self._res = res
        self._fail_mode = fail_mode
        self.progress = (1, 2)
        self.state = JobState.RUNNING
    def cancel(self):
        return True
    def result(self):
        # Sleep longer than close's join_briefly so relay fires AFTER C++ QTimer deletion
        time.sleep(1.9)
        if self._fail_mode:
            raise RuntimeError('simulated separation failure after close')
        self.state = JobState.SUCCEEDED
        return self._res

class _SlowSeparator:
    def __init__(self, fail_mode):
        self.cache_store = cache_store
        self._fail_mode = fail_mode
    def submit_separation(self, *, source_path, source_audio_sha256, params, stems):
        stem_keys = {{}}
        cache_paths = {{}}
        for sk in stems:
            key = StemCacheKey(source_audio_sha256=source_audio_sha256, stem_kind=sk, params=params)
            p = cache_store.put_stem(key, audio * 0.5)
            stem_keys[sk] = key
            cache_paths[sk] = p
        res = SeparationJobResult(
            job_id='td-job',
            worker_pid=os.getpid(),
            stem_keys=stem_keys,
            cache_paths=cache_paths,
            telemetry=SeparationInferenceTelemetry(
                forward_passes=1, chunk_count=1, overlap=params.overlap,
                segment_frames=audio.shape[0], hop_frames=audio.shape[0],
                input_domain=ModelInputDomain.TIME,
                session_telemetry=SeparationSessionTelemetry(
                    requested_providers=('CPUExecutionProvider',),
                    active_providers=('CPUExecutionProvider',),
                    fell_back_to_cpu=False, fallback_reason=None,
                    directml_configured=False, enable_mem_pattern=True,
                    execution_mode='sequential',
                ),
            ),
        )
        return _SlowJob(res, self._fail_mode)

dlg = StemSeparationDialog(track, audio, mm, separator=_SlowSeparator({fail_mode!r}))
assert dlg.start_separation() is True
app.processEvents()
dlg.reject()
dlg.deleteLater()
QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
app.processEvents()

# Keep pumping GUI events until worker completes & queued relay callbacks fire post-delete!
deadline = time.monotonic() + 2.5
while time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)
"""
        for label, fail_mode in (("on_ok", False), ("on_err", True)):
            script = base_script.format(
                root=str(tmp_path / f"sep_close_{label}"),
                fail_mode=fail_mode,
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            assert proc.returncode == 0, f"{label} crashed: rc={proc.returncode}\n{proc.stderr}"
            assert "RuntimeError" not in proc.stderr, proc.stderr
            assert "already deleted" not in proc.stderr, proc.stderr
            assert "Traceback" not in proc.stderr, proc.stderr
            assert "Destroyed while thread" not in proc.stderr, proc.stderr

    def test_post_process_separated_stems_6stem_and_karaoke_exact_null_sum(self) -> None:
        """MULTI_STEM_6, karaoke 2-stem, & 3-stem topologies preserve exact phase null sum."""
        t = np.linspace(0.0, 1.0, SR, endpoint=False, dtype=np.float32)

        def _tone(freq: float, amp: float) -> np.ndarray:
            s = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
            return np.column_stack([s, s]).astype(np.float32)

        # 1. MULTI_STEM_6 (DRUMS, BASS, OTHER, GUITAR, KEYS, VOCALS)
        drums = _tone(70.0, 0.16)
        bass = _tone(110.0, 0.16)
        guitar = _tone(330.0, 0.14)
        keys = _tone(523.25, 0.14)
        other = _tone(880.0, 0.12)
        vocals = _tone(440.0, 0.20)
        mix6 = (drums + bass + guitar + keys + other + vocals).astype(np.float32)

        for bleed_gate in (False, True):
            out6 = _post_process_separated_stems(
                mix6,
                {
                    StemKind.DRUMS: drums,
                    StemKind.BASS: bass,
                    StemKind.GUITAR: guitar,
                    StemKind.KEYS: keys,
                    StemKind.OTHER: (other * 0.7).astype(np.float32),
                    StemKind.VOCALS: (vocals + 0.04 * drums).astype(np.float32),
                },
                SR,
                phase_exact_subtraction=True,
                apply_bleed_gate=bleed_gate,
            )
            assert set(out6.keys()) == {
                StemKind.DRUMS,
                StemKind.BASS,
                StemKind.GUITAR,
                StemKind.KEYS,
                StemKind.OTHER,
                StemKind.VOCALS,
            }
            sum6 = sum(arr.astype(np.float64) for arr in out6.values())
            np.testing.assert_allclose(sum6, mix6, atol=1e-5)

        # 2. Karaoke 2-stem (LEAD_VOCALS + BACKING_VOCALS): no spurious INSTRUMENTAL double-count
        lead = _tone(440.0, 0.28)
        backing = _tone(660.0, 0.22)
        mix_kara = (lead + backing).astype(np.float32)

        for bleed_gate in (False, True):
            out_kara = _post_process_separated_stems(
                mix_kara,
                {
                    StemKind.LEAD_VOCALS: (lead + 0.04 * backing).astype(np.float32),
                    StemKind.BACKING_VOCALS: (backing * 0.75).astype(np.float32),
                },
                SR,
                phase_exact_subtraction=True,
                apply_bleed_gate=bleed_gate,
            )
            assert set(out_kara.keys()) == {StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS}
            sum_kara = out_kara[StemKind.LEAD_VOCALS].astype(np.float64) + out_kara[
                StemKind.BACKING_VOCALS
            ].astype(np.float64)
            np.testing.assert_allclose(sum_kara, mix_kara, atol=1e-5)

        # 3. 3-stem (LEAD_VOCALS + BACKING_VOCALS + INSTRUMENTAL): exact null sum without inflation
        inst3 = (drums + bass + other).astype(np.float32)
        mix3 = (lead + backing + inst3).astype(np.float32)
        out3 = _post_process_separated_stems(
            mix3,
            {
                StemKind.LEAD_VOCALS: lead,
                StemKind.BACKING_VOCALS: backing,
                StemKind.INSTRUMENTAL: (inst3 * 0.8).astype(np.float32),
            },
            SR,
            phase_exact_subtraction=True,
            apply_bleed_gate=False,
        )
        assert set(out3.keys()) == {
            StemKind.LEAD_VOCALS,
            StemKind.BACKING_VOCALS,
            StemKind.INSTRUMENTAL,
        }
        sum3 = sum(arr.astype(np.float64) for arr in out3.values())
        np.testing.assert_allclose(sum3, mix3, atol=1e-5)

    def test_render_project_for_export_respects_modified_manifest_with_attached_mixer(
        self,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        tmp_path: Path,
    ) -> None:
        """Modified manifest pitch/trim/warp overrides unstretched OFFLINE_MASTER mixer lane."""
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path)
        n_frames = SR * 2
        t = np.arange(n_frames, dtype=np.float64) / float(SR)
        sine440 = (0.45 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        stereo440 = np.stack([sine440, sine440], axis=1)

        track = SourceTrackRef(
            track_id="t_mix_exp",
            audio_sha256=_sha("mix_exp_440"),
            original_filename="tone440.wav",
            duration_frames=n_frames,
            sample_rate_hz=SR,
        )
        base_clip = StemClip(
            clip_id="c_mix_exp",
            track_id="t_mix_exp",
            stem_kind=StemKind.FULL_MIX,
            source_in_frame=0,
            source_out_frame=n_frames,
            timeline_offset_frames=0,
        )
        base_manifest = MashupProjectManifest(
            project_id="p_mix_exp",
            title="Mixer Export Match",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(base_clip,),
        )
        mixer = MashupMixer(sample_rate_hz=SR)
        win = MashupMainWindow(
            manifest=base_manifest,
            mixer=mixer,
            owns_mixer=True,
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            win.register_clip_audio("c_mix_exp", stereo440)
            st = mixer.lane_state("c_mix_exp")
            assert st.stretch_mode is StretchQualityMode.OFFLINE_MASTER
            assert st.pitch_shift == PitchShiftSpec()

            # 1. Exact matching clip reuses mixer lane as already_stretched=True
            resolved_same = win._resolve_clip_audio_slice(base_clip, base_manifest)
            assert resolved_same is not None
            assert resolved_same[1] is True

            # 2. Modified manifest with +4 st pitch shift MUST shift 440 Hz -> ~554.37 Hz
            shifted_clip = replace(base_clip, pitch_shift=PitchShiftSpec(semitone_interval=4))
            shifted_manifest = replace(base_manifest, clips=(shifted_clip,))
            resolved_shifted = win._resolve_clip_audio_slice(shifted_clip, shifted_manifest)
            assert resolved_shifted is not None
            assert resolved_shifted[1] is False

            shifted_master, _ = win.render_project_for_export(shifted_manifest)
            steady = shifted_master[int(0.25 * SR) : int(1.75 * SR), 0].astype(np.float64)
            freqs = np.fft.rfftfreq(steady.shape[0], d=1.0 / float(SR))
            peak_hz = float(freqs[int(np.argmax(np.abs(np.fft.rfft(steady))))])
            assert abs(peak_hz - 554.37) < 15.0

            # 3. Modified manifest with source trim MUST export the trimmed length
            trimmed_clip = replace(base_clip, source_in_frame=SR // 4, source_out_frame=SR)
            trimmed_manifest = replace(base_manifest, clips=(trimmed_clip,))
            trimmed_master, _ = win.render_project_for_export(trimmed_manifest)
            assert trimmed_master.shape == (SR - SR // 4, 2)

            # 4. Modified manifest with time_map warp MUST warp to target length
            warped_clip = replace(
                base_clip,
                time_map=(
                    WarpAnchor(source_frame=0, target_frame=0),
                    WarpAnchor(source_frame=n_frames, target_frame=int(n_frames * 0.75)),
                ),
            )
            warped_manifest = replace(base_manifest, clips=(warped_clip,))
            warped_master, _ = win.render_project_for_export(warped_manifest)
            assert warped_master.shape == (int(n_frames * 0.75), 2)
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_stem_pitch_inheritance_over_drums_and_export_dialog_720p_fit(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        """Stem separation prefers pitched clip over unpitched DRUMS; ExportDialog fits 720p."""
        # 1. Pitch inheritance prefers pitched BASS (+3 st) over unpitched DRUMS (0 st)
        main_window.load_demo_showcase(tmp_path / "demo_mm")
        inst_track = main_window.timeline_widget.state.track_by_id("track-inst")
        assert inst_track is not None
        pitched_clips = tuple(
            replace(c, pitch_shift=PitchShiftSpec(semitone_interval=3))
            if (c.track_id == "track-inst" and c.stem_kind is StemKind.BASS)
            else c
            for c in main_window.manifest.clips
        )
        main_window.timeline_widget.set_manifest(
            replace(main_window.manifest, clips=pitched_clips),
            reset_undo=False,
            record_undo=False,
        )
        # Confirm DRUMS is first on track-inst and remains unpitched (0 st)
        inst_before = [c for c in main_window.manifest.clips if c.track_id == "track-inst"]
        assert inst_before[0].stem_kind is StemKind.DRUMS
        assert inst_before[0].pitch_shift.semitone_interval == 0

        dummy = np.full((inst_track.duration_frames, 2), 0.1, dtype=np.float32)
        created = main_window._apply_separated_stems_to_track(
            "track-inst",
            {StemKind.VOCALS: dummy, StemKind.INSTRUMENTAL: dummy},
            "uvr-2stem",
        )
        assert len(created) == 2
        assert all(c.pitch_shift.semitone_interval == 3 for c in created)

        # 2. ExportMashupDialog fits comfortably within 720p (<= 680px) & 1024x640 viewports
        dlg = ExportMashupDialog(main_window.manifest, default_output_dir=tmp_path / "exports")
        try:
            dlg.show()
            qt_app.processEvents()
            assert dlg.minimumSizeHint().height() <= 640
            assert dlg.height() <= 680
            scroll = dlg.findChild(QtWidgets.QScrollArea, "DialogBodyScroll")
            assert scroll is not None

            dlg.resize(680, 640)
            qt_app.processEvents()
            assert dlg.height() <= 640
            assert scroll.verticalScrollBar().maximum() == 0

            # Even below 600px height, dialog shrinks cleanly & enables vertical scrolling
            dlg.resize(680, 540)
            qt_app.processEvents()
            assert dlg.height() == 540
            assert scroll.verticalScrollBar().maximum() > 0
            assert dlg.export_button.isVisible() is True
            assert dlg.export_button.geometry().bottom() <= dlg.rect().bottom()
        finally:
            dlg.close()
            dlg.deleteLater()
            qt_app.processEvents()


# ---------------------------------------------------------------------------
# 10. Production Forensic Audit Regressions (P0, P1, & P2)
# ---------------------------------------------------------------------------


def _build_minimal_time_mid_side_onnx_bytes(
    *,
    output_names: tuple[str, str] = ("vocals", "instrumental"),
) -> bytes:
    """Build a valid tiny ONNX mid/side model for real SubprocessStemSeparator E2E tests."""

    def _varint(val: int) -> bytes:
        out = bytearray()
        while True:
            b = val & 0x7F
            val >>= 7
            if val:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        return bytes(out)

    def _fv(fn: int, val: int) -> bytes:
        return _varint((fn << 3) | 0) + _varint(val)

    def _fb(fn: int, data: bytes) -> bytes:
        return _varint((fn << 3) | 2) + _varint(len(data)) + data

    def _fs(fn: int, text: str) -> bytes:
        return _fb(fn, text.encode("utf-8"))

    def _vi(name: str, dims: list[int | str]) -> bytes:
        shape = b"".join(_fb(1, _fv(1, d) if isinstance(d, int) else _fs(2, d)) for d in dims)
        return _fs(1, name) + _fb(2, _fb(1, _fv(1, 1) + _fb(2, shape)))

    def _t_f32(name: str, arr: np.ndarray) -> bytes:
        a = np.ascontiguousarray(arr, dtype="<f4")
        return (
            b"".join(_fv(1, int(d)) for d in a.shape)
            + _fv(2, 1)
            + _fs(8, name)
            + _fb(9, a.tobytes())
        )

    w_v = np.array([[[0.5], [0.5]], [[0.5], [0.5]]], dtype=np.float32)
    w_i = np.array([[[0.5], [-0.5]], [[-0.5], [0.5]]], dtype=np.float32)
    out0, out1 = output_names
    n1 = _fs(1, "mix") + _fs(1, "Wv") + _fs(2, out0) + _fs(3, "cv") + _fs(4, "Conv")
    n2 = _fs(1, "mix") + _fs(1, "Wi") + _fs(2, out1) + _fs(3, "ci") + _fs(4, "Conv")
    graph = (
        _fb(1, n1)
        + _fb(1, n2)
        + _fs(2, "e2e_mid_side")
        + _fb(5, _t_f32("Wv", w_v))
        + _fb(5, _t_f32("Wi", w_i))
        + _fb(11, _vi("mix", [1, 2, "frames"]))
        + _fb(12, _vi(out0, [1, 2, "frames"]))
        + _fb(12, _vi(out1, [1, 2, "frames"]))
    )
    return _fv(1, 8) + _fb(7, graph) + _fb(8, _fs(1, "") + _fv(2, 13))


class TestProductionAuditRegressions:
    def test_app_main_invokes_multiprocessing_freeze_support(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """P0-2: Entry point calls multiprocessing.freeze_support() before running."""
        import multiprocessing

        called: list[bool] = []
        monkeypatch.setattr(multiprocessing, "freeze_support", lambda: called.append(True))
        with pytest.raises(SystemExit) as exc_info:
            app_main(["--version"])
        assert exc_info.value.code == 0
        assert called == [True]

    def test_save_reopen_rehydrates_audio_library_add_and_relink_missing_file(
        self,
        qt_app: QtWidgets.QApplication,
        main_window: MashupMainWindow,
        tmp_path: Path,
    ) -> None:
        """P0-3: Save/reopen, Track Library add, and Relink Missing Audio preserve audio."""
        sr = DEFAULT_SAMPLE_RATE_HZ
        n_frames = sr // 2
        t = np.arange(n_frames, dtype=np.float64) / float(sr)
        stereo = np.column_stack(
            [
                (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
                (0.35 * np.sin(2.0 * np.pi * 554.37 * t)).astype(np.float32),
            ]
        )
        wav_path = tmp_path / "song_persist.wav"
        soundfile.write(str(wav_path), stereo, sr, subtype="FLOAT")

        clip = main_window.import_audio_file_to_timeline(wav_path)
        assert clip is not None
        trk = main_window.timeline_widget.state.track_by_id(clip.track_id)
        assert trk is not None
        assert trk.source_path == str(wav_path.resolve())
        # P1-14: Single owned mipmap handle opened (zero double-open leak)
        assert len(main_window._owned_mipmaps) == 1

        proj_file = tmp_path / "session_rehydrate.mashup"
        assert main_window.save_project(proj_file) is True
        assert main_window.is_dirty is False

        # Reset workspace, then reopen -> audio rehydrates automatically and exports non-silent!
        main_window.new_project()
        assert main_window.manifest.clips == ()
        assert main_window.open_project(proj_file) is True
        master, _ = main_window.render_project_for_export()
        assert float(np.max(np.abs(master))) > 0.05

        # Track Library add_track_to_timeline after new_project reloads audio from source_path
        assert main_window.track_store is not None
        stored = main_window.track_store.get_track(trk.audio_sha256)
        assert stored is not None
        assert stored.source_path == str(wav_path.resolve())
        main_window.new_project()
        lib_clip = main_window.add_track_to_timeline(stored, stem_kind=StemKind.FULL_MIX)
        assert lib_clip is not None
        master_lib, _ = main_window.render_project_for_export()
        assert float(np.max(np.abs(master_lib))) > 0.05

        # Move WAV to simulate broken path -> open warns missing -> relink_track_audio fixes it!
        moved_wav = tmp_path / "moved_folder" / "song_persist_relocated.wav"
        moved_wav.parent.mkdir(parents=True, exist_ok=True)
        wav_path.rename(moved_wav)
        assert main_window.open_project(proj_file) is True
        assert "missing audio" in main_window.statusBar().currentMessage().lower()

        reopened_tid = main_window.manifest.tracks[0].track_id
        assert main_window.relink_track_audio(reopened_tid, moved_wav) is True
        relinked_trk = main_window.timeline_widget.state.track_by_id(reopened_tid)
        assert relinked_trk is not None
        assert relinked_trk.source_path == str(moved_wav.resolve())
        master_relinked, _ = main_window.render_project_for_export()
        assert float(np.max(np.abs(master_relinked))) > 0.05
        qt_app.processEvents()

    def test_stem_separation_dialog_e2e_real_subprocess_no_source_path_and_drums_no_pitch(
        self,
        qt_app: QtWidgets.QApplication,
        main_window: MashupMainWindow,
        tmp_path: Path,
    ) -> None:
        """P0-5, P1-1, P1-9, P1-12: Real SubprocessStemSeparator + temp WAV + DRUMS pitch."""
        from mashup_studio.sep_worker import (
            DiskStemCacheStore,
            SeparationEngineConfig,
            SubprocessStemSeparator,
        )

        sr = DEFAULT_SAMPLE_RATE_HZ
        n_frames = sr // 2
        t = np.arange(n_frames, dtype=np.float64) / float(sr)
        vox = (0.3 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32)
        inst = (0.25 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
        mix = np.ascontiguousarray(np.column_stack([vox + inst, vox - inst]), dtype=np.float32)

        onnx_bytes = _build_minimal_time_mid_side_onnx_bytes()
        onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
        src_onnx = tmp_path / "e2e_sep.onnx"
        src_onnx.write_bytes(onnx_bytes)

        layout = AppDirectoryLayout(
            data_dir=tmp_path / "sep_data",
            cache_dir=tmp_path / "sep_cache",
            config_dir=tmp_path / "sep_config",
        )
        mgr = ModelManager(layout=layout, include_builtin_catalog=False)
        ref = ModelCheckpointRef(
            model_id="e2e-real-subproc-onnx",
            filename="e2e_sep.onnx",
            sha256=onnx_sha,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        )
        mgr.register_model(
            ref,
            display_name="E2E Real Subprocess ONNX",
            task=ModelTask.VOCAL_SEPARATION,
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
        )
        mgr.install_from_file(ref.model_id, src_onnx)

        # Track has logical audio_sha256 DIFFERENT from temp WAV bytes (memory-only / demo track!)
        track = SourceTrackRef(
            track_id="trk-mem-only",
            audio_sha256="c" * 64,
            original_filename="memory_only.wav",
            duration_frames=n_frames,
            sample_rate_hz=sr,
            channels=2,
        )
        cache_store = DiskStemCacheStore(layout=layout)
        with SubprocessStemSeparator(
            model_manager=mgr,
            cache_store=cache_store,
            engine_config=SeparationEngineConfig(
                segment_frames=2_048,
                chunk_frames=8_192,
                crossfade_frames=256,
                prefer_gpu=False,
            ),
            max_workers=1,
        ) as real_sep:
            dlg = StemSeparationDialog(
                track,
                mix,
                mgr,
                source_file_path=None,  # Forces temp WAV -> previously hit CacheIntegrityError!
                cache_dir=layout.cache_dir,
                separator=real_sep,
            )
            try:
                # Uncheck phase-exact subtraction and verify real subprocess succeeds without error
                dlg.phase_subtraction_checkbox.setChecked(False)
                completed: list[tuple[str, object, str]] = []
                dlg.separation_completed.connect(
                    lambda tid, stems, mid: completed.append((tid, stems, mid))
                )
                assert dlg.start_separation() is True
                deadline = time.monotonic() + 30.0
                while not completed and dlg.is_running and time.monotonic() < deadline:
                    qt_app.processEvents()
                    time.sleep(0.02)
                qt_app.processEvents()
                assert len(completed) == 1, f"Dialog status: {dlg.status_label.text()}"
                assert dlg.last_stems is not None
                assert set(dlg.last_stems.keys()) == {StemKind.VOCALS, StemKind.INSTRUMENTAL}
            finally:
                dlg.close()
                dlg.deleteLater()
                qt_app.processEvents()

        # P1-1 & P1-9: 4-stem separation keeps DRUMS at 0 st & runs AllInOnePhraseSegmenter!
        main_window.load_demo_showcase(tmp_path / "demo_drums_pitch")
        inst_trk = main_window.timeline_widget.state.track_by_id("track-inst")
        assert inst_trk is not None
        pitched = tuple(
            replace(c, pitch_shift=PitchShiftSpec(semitone_interval=3))
            if c.track_id == "track-inst"
            else c
            for c in main_window.manifest.clips
        )
        main_window.timeline_widget.set_manifest(
            replace(main_window.manifest, clips=pitched),
            reset_undo=False,
            record_undo=False,
        )
        n4 = inst_trk.duration_frames
        t4 = np.arange(n4, dtype=np.float64) / float(inst_trk.sample_rate_hz)
        s_drums = np.column_stack(
            [0.2 * np.sin(2.0 * np.pi * 80.0 * t4), 0.2 * np.sin(2.0 * np.pi * 80.0 * t4)]
        ).astype(np.float32)
        s_bass = np.column_stack(
            [0.2 * np.sin(2.0 * np.pi * 110.0 * t4), 0.2 * np.sin(2.0 * np.pi * 110.0 * t4)]
        ).astype(np.float32)
        s_other = np.column_stack(
            [0.2 * np.sin(2.0 * np.pi * 440.0 * t4), 0.2 * np.sin(2.0 * np.pi * 440.0 * t4)]
        ).astype(np.float32)
        s_vox = np.zeros((n4, 2), dtype=np.float32)
        created4 = main_window._apply_separated_stems_to_track(
            "track-inst",
            {
                StemKind.DRUMS: s_drums,
                StemKind.BASS: s_bass,
                StemKind.OTHER: s_other,
                StemKind.VOCALS: s_vox,
            },
            "test-4stem",
        )
        by_kind = {c.stem_kind: c for c in created4}
        assert by_kind[StemKind.DRUMS].pitch_shift == PitchShiftSpec()
        assert by_kind[StemKind.BASS].pitch_shift.semitone_interval == 3
        assert by_kind[StemKind.OTHER].pitch_shift.semitone_interval == 3

    def test_pickup_playhead_readout_6ch_import_analyze_full_mix_and_async_race(
        self,
        qt_app: QtWidgets.QApplication,
        main_window: MashupMainWindow,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """P1-3, P1-4, P1-5, P1-7: Pickup readout, 6ch import, full-mix analyze, async race."""
        sr = DEFAULT_SAMPLE_RATE_HZ

        # P1-3: format_playhead_readout on pickup-intro BeatGrid reads Bar 001:1 at bar_index=1!
        beat_f = sr // 2  # 120 BPM
        beats = [
            BeatMarker(
                sample_frame=0, time_seconds=0.0, bar_index=0, beat_in_bar=3, is_downbeat=False
            ),
            BeatMarker(
                sample_frame=beat_f, time_seconds=0.5, bar_index=0, beat_in_bar=4, is_downbeat=False
            ),
            BeatMarker(
                sample_frame=beat_f * 2,
                time_seconds=1.0,
                bar_index=1,
                beat_in_bar=1,
                is_downbeat=True,
            ),
            BeatMarker(
                sample_frame=beat_f * 3,
                time_seconds=1.5,
                bar_index=1,
                beat_in_bar=2,
                is_downbeat=False,
            ),
        ]
        pickup_grid = BeatGrid(
            sample_rate_hz=sr,
            total_frames=sr * 4,
            nominal_bpm=120.0,
            beats=tuple(beats),
            first_downbeat_frame=beat_f * 2,
        )
        assert format_playhead_readout(
            beat_f * 2, sample_rate_hz=sr, master_bpm=120.0, beat_grid=pickup_grid
        ).startswith("Bar 001:1")
        assert format_playhead_readout(
            0, sample_rate_hz=sr, master_bpm=120.0, beat_grid=pickup_grid
        ).startswith("Bar 000:3")

        # P1-4: 6-channel WAV imports cleanly with -16 LUFS trim & zero leaked clips
        n_frames = sr // 2
        t = np.arange(n_frames, dtype=np.float64) / float(sr)
        ch6 = np.column_stack(
            [0.6 * np.sin(2.0 * np.pi * (220.0 + 40.0 * k) * t) for k in range(6)]
        ).astype(np.float32)
        wav6 = tmp_path / "six_channel_club.wav"
        soundfile.write(str(wav6), ch6, sr, subtype="FLOAT")
        clip6 = main_window.import_audio_file_to_timeline(wav6)
        assert clip6 is not None
        # Loud 0.6 amplitude sine is louder than -16 LUFS -> negative import gain trim applied!
        assert clip6.gain_db < -1.0

        # P1-5: analyze_active_track uses full summed track mix (not drums-only clip 0!)
        main_window.load_demo_showcase(tmp_path / "demo_analyze_mix")
        main_window.timeline_widget.controller.set_selected_clip("clip-inst-drums")
        assert main_window.analyze_active_track() is True
        inst_after = main_window.timeline_widget.state.track_by_id("track-inst")
        assert inst_after is not None
        assert inst_after.key_analysis is not None
        assert inst_after.key_analysis.camelot.code == "8A"

        # P1-7: Async import race discarded cleanly when project switches mid-import
        import threading

        gate = threading.Event()
        entered = threading.Event()
        orig_prepare = main_window._prepare_audio_import_payload

        def _slow_prepare(
            audio_path: Path,
            *,
            target_sr: int,
            stem_kind: StemKind,
            cache_dir: Path,
        ) -> tuple[SourceTrackRef, np.ndarray, Path, Path | None]:
            entered.set()
            gate.wait(timeout=5.0)
            return orig_prepare(
                audio_path, target_sr=target_sr, stem_kind=stem_kind, cache_dir=cache_dir
            )

        monkeypatch.setattr(main_window, "_prepare_audio_import_payload", _slow_prepare)
        assert main_window.import_audio_files_async([wav6], zoom_to_fit=False) is True
        assert entered.wait(timeout=5.0)
        # Switch project while background import is still running!
        main_window.new_project(title="Switched Project")
        gate.set()
        deadline = time.monotonic() + 5.0
        while main_window._active_import_handles and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.01)
        qt_app.processEvents()
        # Stale import from prior project MUST NOT appear in "Switched Project"
        assert main_window.manifest.title == "Switched Project"
        assert main_window.manifest.clips == ()

    def test_bpm_sync_cue_markers_beat_this_onnx_and_offline_dsp_automation(
        self,
        qt_app: QtWidgets.QApplication,
        main_window: MashupMainWindow,
        tmp_path: Path,
    ) -> None:
        """P1-9 & P1-10: BPM sync, CueMarkersDialog, BeatThis ONNX selection, offline DSP parity."""
        from mashup_studio.mir_rhythm import BeatThisBackend

        sr = DEFAULT_SAMPLE_RATE_HZ
        n_frames = sr * 2
        t = np.arange(n_frames, dtype=np.float64) / float(sr)

        # P1-9: sync_clips_to_master_bpm warps 122 BPM clip to 128 BPM master grid
        grid_122 = BeatGrid(
            sample_rate_hz=sr,
            total_frames=n_frames,
            nominal_bpm=122.0,
            beats=(
                BeatMarker(
                    sample_frame=0, time_seconds=0.0, bar_index=0, beat_in_bar=1, is_downbeat=True
                ),
            ),
        )
        trk_122 = SourceTrackRef(
            track_id="trk-122",
            audio_sha256="d" * 64,
            original_filename="groove_122.wav",
            duration_frames=n_frames,
            sample_rate_hz=sr,
            beat_grid=grid_122,
        )
        clip_122 = StemClip(
            clip_id="clip-122",
            track_id="trk-122",
            stem_kind=StemKind.OTHER,
            source_out_frame=n_frames,
        )
        m_bpm = MashupProjectManifest(
            project_id="proj-bpm",
            title="BPM Sync",
            sample_rate_hz=sr,
            master_bpm=128.0,
            tracks=(trk_122,),
            clips=(clip_122,),
        )
        main_window.timeline_widget.set_manifest(m_bpm, reset_undo=True, record_undo=False)
        changed = main_window.sync_clips_to_master_bpm()
        assert changed == 1
        synced_clip = main_window.timeline_widget.state.clip_by_id("clip-122")
        assert synced_clip is not None
        assert len(synced_clip.time_map) == 2
        expected_out = round(n_frames * (122.0 / 128.0))
        assert abs(synced_clip.time_map[-1].target_frame - expected_out) <= 2

        # P1-9: CueMarkersDialog add/edit/delete & commit to manifest
        cue_dlg = main_window.create_cue_markers_dialog()
        try:
            cue_dlg.label_edit.setText("Big Drop")
            cue_dlg.beat_spin.setValue(32.0)
            assert cue_dlg.add_cue_from_inputs() is True
            assert len(cue_dlg.cue_markers) == 1
            assert cue_dlg.cue_markers[0].label == "Big Drop"
            assert main_window.set_cue_markers(cue_dlg.cue_markers) is True
            assert len(main_window.manifest.cue_markers) == 1
            assert main_window.manifest.cue_markers[0].position_beats == pytest.approx(32.0)
            assert main_window.manifest.cue_markers[0].kind is CueKind.HOT_CUE
        finally:
            cue_dlg.close()
            cue_dlg.deleteLater()
            qt_app.processEvents()

        # P1-9: _select_beat_tracker prefers BeatThisBackend.ONNX when small0 is installed
        small0_entry = main_window.model_manager.get_entry("cpjku-beat-this-small0")
        small0_bytes = _build_minimal_time_mid_side_onnx_bytes(output_names=("beat", "downbeat"))
        small0_sha = hashlib.sha256(small0_bytes).hexdigest()
        small0_file = tmp_path / small0_entry.filename
        small0_file.write_bytes(small0_bytes)
        patched_ref = replace(small0_entry.checkpoint, sha256=small0_sha)
        main_window.model_manager.register_model(
            replace(small0_entry, checkpoint=patched_ref), overwrite=True
        )
        main_window.model_manager.install_from_file("cpjku-beat-this-small0", small0_file)
        tracker = main_window._select_beat_tracker()
        assert tracker.resolved_backend is BeatThisBackend.ONNX

        # P1-10: Offline VocalPocketCarveEQ ducks ONLY when vocals active (0 dB when silent!)
        inst_2k = (0.4 * np.sin(2.0 * np.pi * 2200.0 * t)).astype(np.float32)
        inst_buf = np.ascontiguousarray(np.column_stack([inst_2k, inst_2k]), dtype=np.float32)
        # Vocals silent in first second [0..sr), loud in second second [sr..2*sr)
        vox_sig = np.where(t >= 1.0, 0.5 * np.sin(2.0 * np.pi * 600.0 * t), 0.0).astype(np.float32)
        vox_buf = np.ascontiguousarray(np.column_stack([vox_sig, vox_sig]), dtype=np.float32)

        trk_v = SourceTrackRef(
            track_id="trk-v",
            audio_sha256="e" * 64,
            original_filename="vox.wav",
            duration_frames=n_frames,
            sample_rate_hz=sr,
        )
        clip_inst = StemClip(
            clip_id="c-inst-carve",
            track_id="trk-122",
            stem_kind=StemKind.OTHER,
            source_out_frame=n_frames,
            isolator=IsolatorSettings(vocal_pocket_carve_db=-6.0),
        )
        clip_vox = StemClip(
            clip_id="c-vox-sc",
            track_id="trk-v",
            stem_kind=StemKind.VOCALS,
            source_out_frame=n_frames,
        )
        m_carve = MashupProjectManifest(
            project_id="proj-carve",
            title="Sidechain Carve",
            sample_rate_hz=sr,
            master_bpm=120.0,
            tracks=(trk_122, trk_v),
            clips=(clip_inst, clip_vox),
        )
        main_window.timeline_widget.set_manifest(m_carve, reset_undo=True, record_undo=False)
        main_window.register_clip_audio("c-inst-carve", inst_buf)
        main_window.register_clip_audio("c-vox-sc", vox_buf)
        _, stems_carve = main_window.render_project_for_export(m_carve)
        other_out = stems_carve[StemKind.OTHER]
        rms_silent_half = float(np.sqrt(np.mean(other_out[sr // 4 : (3 * sr) // 4] ** 2)))
        rms_vocal_half = float(np.sqrt(np.mean(other_out[sr + sr // 4 : sr + (3 * sr) // 4] ** 2)))
        # Silent half has ~0 dB cut; active vocal half is dynamically ducked by several dB!
        assert rms_silent_half > rms_vocal_half * 1.4

        # P1-10: gain_envelope, isolator_envelope, and tempo_automation affect offline bounce!
        clip_auto = StemClip(
            clip_id="c-auto",
            track_id="trk-122",
            stem_kind=StemKind.FULL_MIX,
            source_out_frame=n_frames,
            gain_envelope=(
                GainEnvelopePoint(position_beats=0.0, gain_db=0.0),
                GainEnvelopePoint(position_beats=2.0, gain_db=-12.0),
            ),
            isolator_envelope=(
                IsolatorEnvelopePoint(
                    position_beats=0.0, low_gain_db=0.0, mid_gain_db=0.0, high_gain_db=0.0
                ),
                IsolatorEnvelopePoint(
                    position_beats=2.0, low_gain_db=0.0, mid_gain_db=-18.0, high_gain_db=-18.0
                ),
            ),
        )
        m_auto = MashupProjectManifest(
            project_id="proj-auto",
            title="Automation",
            sample_rate_hz=sr,
            master_bpm=120.0,
            tracks=(trk_122,),
            clips=(clip_auto,),
            tempo_automation=(
                TempoAutomationPoint(position_beats=0.0, bpm=120.0),
                TempoAutomationPoint(position_beats=2.0, bpm=140.0),
            ),
        )
        main_window.register_clip_audio("c-auto", inst_buf)
        auto_master, _ = main_window.render_project_for_export(m_auto)
        rms_start = float(np.sqrt(np.mean(auto_master[1000 : sr // 2] ** 2)))
        rms_end = float(np.sqrt(np.mean(auto_master[-sr // 2 : -1000] ** 2)))
        assert rms_end < rms_start * 0.35

    def test_sample_rate_mixer_recreation_export_snapshot_readonly_xdg_and_ux_polish(
        self,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """P1-11, P1-15, P1-16, P2-2: SR transition, export snapshot, read-only XDG, UX polish."""
        from mashup_studio.contracts import DirectoryProvider

        adapter, device = wgpu_device

        # P1-16: Read-only XDG_DATA_HOME degrades gracefully to in-memory library without crashing
        class _ReadOnlyProvider(DirectoryProvider):
            def resolve(self) -> AppDirectoryLayout:
                return AppDirectoryLayout(
                    data_dir=tmp_path / "ro_data",
                    cache_dir=tmp_path / "rw_cache",
                    config_dir=tmp_path / "rw_config",
                )

        ro_dir = tmp_path / "ro_data"
        ro_dir.mkdir(parents=True, exist_ok=True)
        # Put a directory where track_analysis.sqlite3 would live so opening SQLite fails
        (ro_dir / "track_analysis.sqlite3").mkdir(parents=True, exist_ok=True)

        mixer48 = MashupMixer(sample_rate_hz=48_000)
        win = MashupMainWindow(
            mixer=mixer48,
            owns_mixer=True,
            directory_provider=_ReadOnlyProvider(),
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            # Startup survived read-only DB gracefully in memory-only mode
            assert win.track_store is None
            assert win.mixer is not None
            assert win.mixer.sample_rate_hz == 48_000

            # P1-11: Opening a 44.1 kHz project recreates owned MashupMixer at 44.1 kHz!
            m44 = MashupProjectManifest(
                project_id="proj-441",
                title="CD 44.1k",
                sample_rate_hz=44_100,
                master_bpm=126.0,
            )
            p44 = tmp_path / "cd_441.mashup"
            AtomicProjectManifestStore().save(m44, p44)
            assert win.open_project(p44) is True
            assert win.mixer is not None
            assert win.mixer.sample_rate_hz == 44_100

            # P2-2: is_dirty '*' title tracking + _track_source_paths cleared on load_demo_showcase
            win._track_source_paths["stale"] = tmp_path / "x.wav"
            win.load_demo_showcase(tmp_path / "demo_polish")
            assert "stale" not in win._track_source_paths
            assert not win.is_dirty
            assert "*" not in win.windowTitle()

            win.set_master_bpm(130.0)
            assert bool(win.is_dirty) is True
            assert "*Midnight Neon Club Mashup" in win.windowTitle()

            # P2-2: Playback clamps & stops cleanly at project end
            end_frame = win._project_end_frame(win.manifest)
            assert end_frame > 0
            win.set_playhead_frame(max(0, end_frame - 10))
            win.start_playback()
            win._playback_anchor_frame = end_frame + 1000
            win._on_playhead_tick()
            assert not win.is_playing
            assert win.timeline_widget.state.playhead_frame == end_frame
            # H7: Starting playback when stopped at project_end restarts cleanly from 0
            win.start_playback()
            assert bool(win.is_playing) is True
            assert win.timeline_widget.state.playhead_frame == 0
            win.stop_playback()

            # P1-10 & P1-3 & P1-15: ExportMashupDialog .stem advisory, edited BPM, snapshot safety
            unsep_trk = SourceTrackRef(
                track_id="trk-unsep",
                audio_sha256="f" * 64,
                original_filename="unsep.wav",
                duration_frames=48_000,
                sample_rate_hz=48_000,
            )
            unsep_clip = StemClip(
                clip_id="c-unsep",
                track_id="trk-unsep",
                stem_kind=StemKind.FULL_MIX,
                source_out_frame=48_000,
            )
            m_unsep = MashupProjectManifest(
                project_id="proj-unsep",
                title="Unseparated",
                sample_rate_hz=48_000,
                master_bpm=128.0,
                tracks=(unsep_trk,),
                clips=(unsep_clip,),
            )
            win.timeline_widget.set_manifest(m_unsep, reset_undo=True, record_undo=False)
            sig = np.full((48_000, 2), 0.2, dtype=np.float32)
            win.register_clip_audio("c-unsep", sig)

            exp_dlg = win.create_export_dialog(
                default_output_dir=tmp_path / "exp_out", async_export=True
            )
            try:
                exp_dlg.show()
                qt_app.processEvents()
                # Selecting .stem.m4a on unseparated FULL_MIX displays advisory banner!
                for idx in range(exp_dlg.format_combo.count()):
                    if exp_dlg.format_combo.itemData(idx) == ExportAudioFormat.STEM_M4A:
                        exp_dlg.format_combo.setCurrentIndex(idx)
                        break
                qt_app.processEvents()
                assert exp_dlg.stem_advisory_label.isVisible() is True

                # Switch back to WAV + edit BPM spin -> snapshot survives concurrent new_project()!
                for idx in range(exp_dlg.format_combo.count()):
                    if exp_dlg.format_combo.itemData(idx) == ExportAudioFormat.WAV_24:
                        exp_dlg.format_combo.setCurrentIndex(idx)
                        break
                exp_dlg.bpm_spin.setValue(133.5)
                exp_dlg.rekordbox_xml_check.setChecked(True)
                qt_app.processEvents()

                assert exp_dlg.start_export_async() is True
                # Mutate main_window immediately while background export runs!
                win.new_project()
                deadline = time.monotonic() + 15.0
                while exp_dlg.is_exporting and time.monotonic() < deadline:
                    qt_app.processEvents()
                    time.sleep(0.01)
                qt_app.processEvents()
                assert exp_dlg.last_result is not None
                assert exp_dlg.last_result.output_path.is_file()
                assert exp_dlg.last_result.rekordbox_xml_path is not None
                from pyrekordbox.rbxml import RekordboxXml

                rb_xml = RekordboxXml(exp_dlg.last_result.rekordbox_xml_path)
                rb_tracks = rb_xml.get_tracks()
                assert len(rb_tracks) == 1
                assert rb_tracks[0].AverageBpm == pytest.approx(133.5)
                assert rb_tracks[0].tempos[0].Bpm == pytest.approx(133.5)
            finally:
                exp_dlg.close()
                exp_dlg.deleteLater()
                qt_app.processEvents()

            # P2-2: Space does not toggle playback when focused on QLineEdit or QCheckBox
            le = win.library_dock.search_edit
            le.setFocus()
            le.setText("hello")
            le.insert(" world")
            qt_app.processEvents()
            assert win.is_playing is False
            monkeypatch.setattr(QtWidgets.QApplication, "focusWidget", lambda: le)
            ev_space = QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Space,
                QtCore.Qt.KeyboardModifier.NoModifier,
                " ",
            )
            win.keyPressEvent(ev_space)
            assert win.is_playing is False

            # Ctrl+Z undo triggers QLineEdit.undo() rather than timeline undo when focused!
            win._on_undo_triggered()
            assert le.text() == "hello"

            # Space on QCheckBox / QTableView also does NOT toggle playback
            chk = win.library_dock.compatible_only_check
            monkeypatch.setattr(QtWidgets.QApplication, "focusWidget", lambda: chk)
            win.keyPressEvent(ev_space)
            assert win.is_playing is False
            tbl = win.library_dock.table_view
            monkeypatch.setattr(QtWidgets.QApplication, "focusWidget", lambda: tbl)
            win.keyPressEvent(ev_space)
            assert win.is_playing is False

            # P0-4 & P1-16: ModelManagerDialog local ONNX registration + async verify
            mm_dlg = win.create_model_manager_dialog()
            try:
                local_onnx = tmp_path / "gui_registered.onnx"
                local_onnx.write_bytes(b"gui-custom-onnx-payload")
                assert mm_dlg.register_custom_onnx_from_file(local_onnx) is True
                assert any(
                    m.filename == "gui_registered.onnx"
                    and win.model_manager.is_installed(m.model_id)
                    for m in win.model_manager.list_models()
                )
                assert mm_dlg.start_verify_all_installed_async() is True
                deadline = time.monotonic() + 5.0
                while mm_dlg.is_downloading and time.monotonic() < deadline:
                    qt_app.processEvents()
                    time.sleep(0.01)
                qt_app.processEvents()
                assert "verified" in mm_dlg.status_label.text().lower()
            finally:
                mm_dlg.close()
                mm_dlg.deleteLater()
                qt_app.processEvents()
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_live_meter_o1_peek_composed_tempo_export_dry_vocal_no_dupe_and_evicted_cache_reopen(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify O(1) live meter, composed warp+tempo export, dry vocal non-duplication,
        evicted stem cache safety, and custom beat_this ONNX auto-discovery.
        """
        import shutil

        from mashup_studio.mir_rhythm import BeatThisBackend
        from mashup_studio.mixer import MashupMixer

        sr = 48_000
        t = np.arange(sr * 2, dtype=np.float64) / float(sr)
        stereo = np.ascontiguousarray(
            np.column_stack(
                [
                    (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
                    (0.25 * np.sin(2.0 * np.pi * 554.0 * t)).astype(np.float32),
                ]
            ),
            dtype=np.float32,
        )
        src_wav = tmp_path / "song_120bpm.wav"
        soundfile.write(str(src_wav), stereo, sr, subtype="FLOAT")

        provider = _TmpDirectoryProvider(tmp_path / "studio_root")
        mixer = MashupMixer(sample_rate_hz=sr)
        win = MashupMainWindow(
            directory_provider=provider,
            mixer=mixer,
            owns_mixer=True,
            no_audio=True,
        )
        try:
            clip = win.import_audio_file_to_timeline(src_wav)
            assert clip is not None

            # 1. Live level meter uses O(1) peek_lane_window, NEVER get_lane_audio_slice_for_clip!
            full_copy_calls = 0
            peek_calls: list[int] = []
            orig_full = mixer.get_lane_audio_slice_for_clip
            orig_peek = mixer.peek_lane_window

            def _spy_full(
                c: StemClip,
            ) -> tuple[np.ndarray[tuple[int, ...], np.dtype[np.float32]], bool] | None:
                nonlocal full_copy_calls
                full_copy_calls += 1
                return orig_full(c)

            def _spy_peek(
                lid: str, frame: int, num_frames: int = 256
            ) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None:
                peek_calls.append(num_frames)
                return orig_peek(lid, frame, num_frames)

            monkeypatch.setattr(mixer, "get_lane_audio_slice_for_clip", _spy_full)
            monkeypatch.setattr(mixer, "peek_lane_window", _spy_peek)
            win._update_live_level_meter(4_096)
            assert full_copy_calls == 0
            assert peek_calls == [256]
            monkeypatch.setattr(mixer, "get_lane_audio_slice_for_clip", orig_full)
            monkeypatch.setattr(mixer, "peek_lane_window", orig_peek)

            # 2. Offline export composes clip.time_map (120->128 BPM) + tempo_automation (160 BPM)
            # EVEN with MashupMixer attached in OFFLINE_MASTER mode -> exact 120/160 = 0.75x length!
            trk = win.manifest.tracks[0]
            grid_120 = BeatGrid(
                sample_rate_hz=sr,
                total_frames=sr * 2,
                nominal_bpm=120.0,
                beats=(
                    BeatMarker(0.0, 0, 1, 0, True, 0.99),
                    BeatMarker(0.5, sr // 2, 2, 0, False, 0.99),
                    BeatMarker(1.0, sr, 3, 0, False, 0.99),
                    BeatMarker(1.5, (sr * 3) // 2, 4, 0, False, 0.99),
                ),
                beats_per_bar=4,
                first_downbeat_frame=0,
            )
            m_120 = replace(
                win.manifest,
                master_bpm=128.0,
                tracks=(replace(trk, beat_grid=grid_120),),
            )
            win.timeline_widget.set_manifest(m_120, reset_undo=False, record_undo=False)
            assert win.sync_clips_to_master_bpm() == 1
            synced_clip = win.manifest.clips[0]
            assert len(synced_clip.time_map) >= 2
            m_auto = replace(
                win.manifest,
                tempo_automation=(TempoAutomationPoint(position_beats=0.0, bpm=160.0),),
            )
            master_composed, _ = win.render_project_for_export(m_auto)
            expected_frames = round((sr * 2) * (120.0 / 160.0))
            assert abs(int(master_composed.shape[0]) - expected_frames) <= 128

            # 3. Custom local beat_this_small0.onnx auto-discovered by _select_beat_tracker()
            custom_bt = tmp_path / "beat_this_small0.onnx"
            custom_bt.write_bytes(_build_minimal_time_mid_side_onnx_bytes())
            installed_bt = win.model_manager.install_custom_onnx(custom_bt)
            assert installed_bt.entry.task is ModelTask.BEAT_TRACKING
            tracker = win._select_beat_tracker()
            assert tracker.backend is BeatThisBackend.ONNX
            assert tracker.resolved_backend is BeatThisBackend.ONNX

            # 4. StemSeparationDialog with two_stage_dry=True replaces VOCALS with LEAD+BACKING
            # (never stacking VOCALS + LEAD_VOCALS at +6 dB) and rejects .ckpt on real separator!
            ckpt_src = tmp_path / "dummy_roformer.ckpt"
            ckpt_src.write_bytes(b"pytorch-checkpoint-bytes")
            ckpt_sha = hashlib.sha256(ckpt_src.read_bytes()).hexdigest()
            ckpt_ref = ModelCheckpointRef(
                model_id="test-non-onnx-ckpt",
                filename="dummy_roformer.ckpt",
                sha256=ckpt_sha,
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
            )
            win.model_manager.register_model(
                ckpt_ref,
                display_name="PyTorch RoFormer CKPT",
                task=ModelTask.VOCAL_SEPARATION,
                output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
                overwrite=True,
            )
            win.model_manager.install_from_file("test-non-onnx-ckpt", ckpt_src, overwrite=True)

            dlg_ckpt = win.create_stem_separation_dialog(trk.track_id)
            assert dlg_ckpt is not None
            try:
                for idx in range(dlg_ckpt.model_combo.count()):
                    ent = dlg_ckpt.model_combo.itemData(idx)
                    if ent is not None and ent.model_id == "test-non-onnx-ckpt":
                        dlg_ckpt.model_combo.setCurrentIndex(idx)
                        break
                assert dlg_ckpt.start_separation() is False
                assert "not an onnx graph" in dlg_ckpt.status_label.text().lower()
            finally:
                dlg_ckpt.close()
                dlg_ckpt.deleteLater()
                qt_app.processEvents()

            # Now install a real 2-stem ONNX model and run with two_stage_dry_vocal=True
            onnx_src = tmp_path / "dry_test_sep.onnx"
            onnx_src.write_bytes(_build_minimal_time_mid_side_onnx_bytes())
            installed_sep = win.model_manager.install_custom_onnx(
                onnx_src,
                task=ModelTask.VOCAL_SEPARATION,
                output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            )
            dlg_dry = win.create_stem_separation_dialog(trk.track_id)
            assert dlg_dry is not None
            try:
                for idx in range(dlg_dry.model_combo.count()):
                    ent = dlg_dry.model_combo.itemData(idx)
                    if ent is not None and ent.model_id == installed_sep.model_id:
                        dlg_dry.model_combo.setCurrentIndex(idx)
                        break
                dlg_dry.dry_vocal_checkbox.setChecked(True)
                dlg_dry.phase_subtraction_checkbox.setChecked(True)
                assert dlg_dry.start_separation() is True
                deadline = time.monotonic() + 30.0
                while dlg_dry.is_running and time.monotonic() < deadline:
                    qt_app.processEvents()
                    time.sleep(0.02)
                qt_app.processEvents()
                assert dlg_dry.last_stems is not None
                # Must NOT emit BOTH VOCALS and LEAD_VOCALS!
                assert StemKind.VOCALS not in dlg_dry.last_stems
                assert set(dlg_dry.last_stems.keys()) == {
                    StemKind.LEAD_VOCALS,
                    StemKind.BACKING_VOCALS,
                    StemKind.INSTRUMENTAL,
                }
            finally:
                dlg_dry.close()
                dlg_dry.deleteLater()
                qt_app.processEvents()

            # 5. Reopen separated project after wiping stem cache: must NOT stack FULL_MIX 3x!
            proj_path = tmp_path / "separated_evicted.mashup"
            assert win.save_project(proj_path) is True
            stems_cache = provider.resolve().cache_dir / "stems"
            if stems_cache.is_dir():
                shutil.rmtree(stems_cache)
            assert win.open_project(proj_path) is True
            # FULL_MIX is loaded so user can immediately re-run Separate Stems...
            assert (trk.track_id, StemKind.FULL_MIX) in win._track_stem_audio_buffers
            # Separated stem clips (with stem_cache_key != None) MUST NOT be bound to FULL_MIX!
            for sep_clip in win.manifest.clips:
                if sep_clip.stem_cache_key is not None:
                    assert win._lookup_source_audio_for_clip(sep_clip) is None
            assert "cached stems missing" in win.statusBar().currentMessage().lower()
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()


def test_apply_separated_stems_preserves_gain_db_and_dialog_layout_polish(
    qt_app: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    """Verify gain_db retention on separation, 4-stem split null sum, and dialog layout metrics."""
    sr = 48_000
    n_frames = sr // 2
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    src_audio = np.ascontiguousarray(
        np.column_stack(
            [
                (0.45 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
                (0.35 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32),
            ]
        ),
        dtype=np.float32,
    )
    provider = _TmpDirectoryProvider(tmp_path / "studio_root")
    mm_empty = ModelManager(layout=provider.resolve())

    # 1. Item 6: _apply_separated_stems_to_track preserves template_clip.gain_db (-16 LUFS trim)
    #    in both the manifest AND live MashupMixer lanes, and supports 4-stem + split-vocal
    #    phrase segmentation!
    with MashupMixer(sample_rate_hz=sr) as live_mixer:
        win = MashupMainWindow(directory_provider=provider, mixer=live_mixer, no_audio=True)
        try:
            trk = SourceTrackRef(
                track_id="trk-gain-sep",
                audio_sha256="c" * 64,
                original_filename="loud_club_track.wav",
                duration_frames=n_frames,
                sample_rate_hz=sr,
            )
            template_clip = StemClip(
                clip_id="clip-full-trimmed",
                track_id=trk.track_id,
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=0,
                source_out_frame=n_frames,
                timeline_offset_frames=0,
                gain_db=-4.25,
            )
            manifest = MashupProjectManifest(
                project_id="proj-gain-sep",
                title="Gain Trim Retention",
                sample_rate_hz=sr,
                tracks=(trk,),
                clips=(template_clip,),
            )
            win.register_track_stem_audio(trk.track_id, StemKind.FULL_MIX, src_audio)
            win.timeline_widget.set_manifest(manifest, reset_undo=True, record_undo=False)

            separated = {
                StemKind.VOCALS: np.ascontiguousarray(src_audio * 0.4, dtype=np.float32),
                StemKind.DRUMS: np.ascontiguousarray(src_audio * 0.3, dtype=np.float32),
                StemKind.BASS: np.ascontiguousarray(src_audio * 0.2, dtype=np.float32),
                StemKind.OTHER: np.ascontiguousarray(src_audio * 0.1, dtype=np.float32),
            }
            created = win._apply_separated_stems_to_track(trk.track_id, separated, "test-4stem")
            assert len(created) == 4
            for clip in created:
                assert clip.gain_db == pytest.approx(-4.25, abs=1e-6)
                assert live_mixer.lane_state(clip.clip_id).gain_db == pytest.approx(-4.25, abs=1e-6)
            for clip in win.manifest.clips:
                if clip.track_id == trk.track_id:
                    assert clip.gain_db == pytest.approx(-4.25, abs=1e-6)
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    # 2. Item 7: StemSeparationDialog amber no-models banner never clips vertically
    trk_ui = SourceTrackRef(
        track_id="trk-ui",
        audio_sha256="d" * 64,
        original_filename="Club_Vocal_128.wav",
        duration_frames=n_frames,
        sample_rate_hz=sr,
    )
    sdlg = StemSeparationDialog(trk_ui, src_audio, mm_empty)
    try:
        sdlg.show()
        qt_app.processEvents()
        assert sdlg.height() >= 495
        assert sdlg._no_models_card.isVisible() is True
        nm_lbl = sdlg._no_models_card.findChild(QtWidgets.QLabel)
        assert nm_lbl is not None
        assert nm_lbl.height() >= nm_lbl.heightForWidth(nm_lbl.width())
    finally:
        sdlg.close()
        sdlg.deleteLater()
        qt_app.processEvents()

    # 3. Item 8: ModelManagerDialog 8 columns fit without horizontal scrollbar or squeezed headers
    #    at BOTH default width and minimum width (1240x620), including bold SHA-256 statuses
    #    (Verified / Installed / Corrupted) and opt-in License Tier labels.
    mm_optin = ModelManager(
        layout=provider.resolve(),
        allow_gpl_external_data=True,
        allow_unstated_verify=True,
    )
    mdlg = ModelManagerDialog(mm_optin)
    try:
        for row_idx, st_kind in (
            (0, ModelStatusKind.VERIFIED_OK),
            (1, ModelStatusKind.INSTALLED_UNVERIFIED),
            (2, ModelStatusKind.CORRUPTED),
        ):
            ent = mdlg.catalog_model.entry_at(row_idx)
            assert ent is not None
            mdlg.catalog_model.mark_model_status(ent.model_id, st_kind)
        mdlg.show()
        qt_app.processEvents()
        assert mdlg.width() >= 1240
        view = mdlg.catalog_view
        model = mdlg.catalog_model
        assert view.horizontalScrollBar().maximum() == 0
        fm = view.fontMetrics()
        bold_font = QtGui.QFont(view.font())
        bold_font.setBold(True)
        bold_fm = QtGui.QFontMetrics(bold_font)
        hdr_fm = view.horizontalHeader().fontMetrics()
        runtime_texts: set[str] = set()
        for row in range(model.rowCount()):
            idx_rt = model.index(row, int(ModelCatalogColumn.RUNTIME))
            rt_disp = str(model.data(idx_rt, int(QtCore.Qt.ItemDataRole.DisplayRole)))
            rt_tip = str(model.data(idx_rt, int(QtCore.Qt.ItemDataRole.ToolTipRole)))
            runtime_texts.add(rt_disp)
            assert rt_disp in {"ONNX Ready", "Needs ONNX Export"}
            assert "Runtime:" in rt_tip
        assert runtime_texts == {"ONNX Ready", "Needs ONNX Export"}
        # Model, Task, License Tier, Size, SHA-256 Status (bold!), Expected SHA-256, and Runtime
        # must all render completely untruncated at default size.
        for col_enum in (
            ModelCatalogColumn.NAME,
            ModelCatalogColumn.TASK,
            ModelCatalogColumn.LICENSE_TIER,
            ModelCatalogColumn.SIZE_MB,
            ModelCatalogColumn.STATUS,
            ModelCatalogColumn.SHA256,
            ModelCatalogColumn.RUNTIME,
        ):
            col_i = int(col_enum)
            hdr = str(model.headerData(col_i, QtCore.Qt.Orientation.Horizontal))
            assert view.columnWidth(col_i) >= hdr_fm.horizontalAdvance(hdr) + 12
            cell_fm = bold_fm if col_enum is ModelCatalogColumn.STATUS else fm
            for row in range(model.rowCount()):
                val = str(
                    model.data(model.index(row, col_i), int(QtCore.Qt.ItemDataRole.DisplayRole))
                    or ""
                )
                assert view.columnWidth(col_i) >= cell_fm.horizontalAdvance(val) + 8, (
                    f"Column {hdr!r} width {view.columnWidth(col_i)} truncates {val!r}"
                )
        # UVR attribution row must also render untruncated
        assert (
            view.columnWidth(int(ModelCatalogColumn.ATTRIBUTION))
            >= fm.horizontalAdvance("UVR (Anjok07 & aufr33)") + 10
        )
        # Shrinking to minimum size (1240x620) must STILL keep zero horizontal scrollbar!
        mdlg.resize(mdlg.minimumSize())
        qt_app.processEvents()
        assert view.horizontalScrollBar().maximum() == 0
    finally:
        mdlg.close()
        mdlg.deleteLater()
        qt_app.processEvents()

    # 4. Item 3 GUI path: StemSeparationDialog with 4-stem ONNX + dry_vocal=True + phase_exact=True
    #    must produce {LEAD_VOCALS, BACKING_VOCALS, DRUMS, BASS, OTHER} with < 1e-5 null sum!
    def _build_4stem_time_onnx() -> bytes:
        def _varint(val: int) -> bytes:
            out = bytearray()
            while True:
                b = val & 0x7F
                val >>= 7
                if val:
                    out.append(b | 0x80)
                else:
                    out.append(b)
                    break
            return bytes(out)

        def _fv(fn: int, val: int) -> bytes:
            return _varint((fn << 3) | 0) + _varint(val)

        def _fb(fn: int, data: bytes) -> bytes:
            return _varint((fn << 3) | 2) + _varint(len(data)) + data

        def _fs(fn: int, text: str) -> bytes:
            return _fb(fn, text.encode("utf-8"))

        def _vi(name: str, dims: list[int | str]) -> bytes:
            shape = b"".join(_fb(1, _fv(1, d) if isinstance(d, int) else _fs(2, d)) for d in dims)
            return _fs(1, name) + _fb(2, _fb(1, _fv(1, 1) + _fb(2, shape)))

        def _t_f32(name: str, arr: np.ndarray) -> bytes:
            a = np.ascontiguousarray(arr, dtype="<f4")
            return (
                b"".join(_fv(1, int(d)) for d in a.shape)
                + _fv(2, 1)
                + _fs(8, name)
                + _fb(9, a.tobytes())
            )

        nodes = b""
        inits = b""
        outs = b""
        for name, scale in (("vocals", 0.30), ("drums", 0.25), ("bass", 0.20), ("other", 0.10)):
            w = np.array([[[scale], [0.0]], [[0.0], [scale]]], dtype=np.float32)
            wname = f"W_{name}"
            node = (
                _fs(1, "mix") + _fs(1, wname) + _fs(2, name) + _fs(3, f"c_{name}") + _fs(4, "Conv")
            )
            nodes += _fb(1, node)
            inits += _fb(5, _t_f32(wname, w))
            outs += _fb(12, _vi(name, [1, 2, "frames"]))
        graph = (
            nodes
            + _fs(2, "e2e_4stem_nonunit")
            + inits
            + _fb(11, _vi("mix", [1, 2, "frames"]))
            + outs
        )
        return _fv(1, 8) + _fb(7, graph) + _fb(8, _fs(1, "") + _fv(2, 13))

    mm_4 = ModelManager(layout=provider.resolve())
    onnx_4_path = tmp_path / "four_stem_gui_test.onnx"
    onnx_4_path.write_bytes(_build_4stem_time_onnx())
    inst_4 = mm_4.install_custom_onnx(
        onnx_4_path,
        task=ModelTask.MULTI_STEM_4,
        output_stems=(StemKind.VOCALS, StemKind.DRUMS, StemKind.BASS, StemKind.OTHER),
    )
    sdlg_4 = StemSeparationDialog(
        trk_ui,
        src_audio,
        mm_4,
        cache_dir=tmp_path / "sep4_cache",
    )
    try:
        for idx in range(sdlg_4.model_combo.count()):
            ent = sdlg_4.model_combo.itemData(idx)
            if ent is not None and ent.model_id == inst_4.model_id:
                sdlg_4.model_combo.setCurrentIndex(idx)
                break
        sdlg_4.dry_vocal_checkbox.setChecked(True)
        sdlg_4.phase_subtraction_checkbox.setChecked(True)
        assert sdlg_4.start_separation() is True
        deadline = time.monotonic() + 30.0
        while sdlg_4.is_running and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.02)
        qt_app.processEvents()
        assert sdlg_4.last_stems is not None
        assert set(sdlg_4.last_stems.keys()) == {
            StemKind.LEAD_VOCALS,
            StemKind.BACKING_VOCALS,
            StemKind.DRUMS,
            StemKind.BASS,
            StemKind.OTHER,
        }
        sum_4 = np.zeros_like(src_audio, dtype=np.float64)
        for arr in sdlg_4.last_stems.values():
            sum_4 += arr.astype(np.float64)
        assert float(np.max(np.abs(sum_4 - src_audio.astype(np.float64)))) < 1e-5
    finally:
        sdlg_4.close()
        sdlg_4.deleteLater()
        qt_app.processEvents()

    # 5. Item 3 + 6: _apply_separated_stems_to_track with 4-stem + split-vocal output
    #    retains gain_db AND triggers 4-stem AllInOnePhraseSegmenter!
    long_n = sr * 5
    beat_f = sr // 2
    long_beats = tuple(
        BeatMarker(
            sample_frame=i * beat_f,
            time_seconds=(i * beat_f) / float(sr),
            bar_index=i // 4,
            beat_in_bar=(i % 4) + 1,
            is_downbeat=(i % 4 == 0),
        )
        for i in range(10)
    )
    long_grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=long_n,
        nominal_bpm=120.0,
        beats=long_beats,
        first_downbeat_frame=0,
    )
    t_long = np.arange(long_n, dtype=np.float64) / float(sr)
    long_sig = np.column_stack(
        [
            (0.35 * np.sin(2.0 * np.pi * 440.0 * t_long)).astype(np.float32),
            (0.35 * np.sin(2.0 * np.pi * 440.0 * t_long)).astype(np.float32),
        ]
    )
    win_split = MashupMainWindow(directory_provider=provider, no_audio=True)
    try:
        trk_split = SourceTrackRef(
            track_id="trk-split-phrase",
            audio_sha256="e" * 64,
            original_filename="split_vocal_phrase.wav",
            duration_frames=long_n,
            sample_rate_hz=sr,
            beat_grid=long_grid,
            phrases=(),
        )
        clip_split = StemClip(
            clip_id="clip-split-orig",
            track_id=trk_split.track_id,
            stem_kind=StemKind.FULL_MIX,
            source_in_frame=0,
            source_out_frame=long_n,
            timeline_offset_frames=0,
            gain_db=-3.5,
        )
        win_split.register_track_stem_audio(trk_split.track_id, StemKind.FULL_MIX, long_sig)
        win_split.timeline_widget.set_manifest(
            MashupProjectManifest(
                project_id="proj-split-phrase",
                title="Split Vocal Phrase",
                sample_rate_hz=sr,
                tracks=(trk_split,),
                clips=(clip_split,),
            ),
            reset_undo=True,
            record_undo=False,
        )
        split_stems = {
            StemKind.LEAD_VOCALS: np.ascontiguousarray(long_sig * 0.25, dtype=np.float32),
            StemKind.BACKING_VOCALS: np.ascontiguousarray(long_sig * 0.15, dtype=np.float32),
            StemKind.DRUMS: np.ascontiguousarray(long_sig * 0.25, dtype=np.float32),
            StemKind.BASS: np.ascontiguousarray(long_sig * 0.20, dtype=np.float32),
            StemKind.OTHER: np.ascontiguousarray(long_sig * 0.15, dtype=np.float32),
        }
        created_split = win_split._apply_separated_stems_to_track(
            trk_split.track_id, split_stems, "test-4stem-split"
        )
        assert len(created_split) == 5
        assert all(c.gain_db == pytest.approx(-3.5, abs=1e-6) for c in created_split)
        updated_trk = win_split.timeline_widget.state.track_by_id(trk_split.track_id)
        assert updated_trk is not None
        assert len(updated_trk.phrases) > 0
    finally:
        win_split.dispose()
        win_split.close()
        qt_app.processEvents()


class TestGoal1PremierUxInstruments:
    """Comprehensive verification of Goal 1 premier studio UX widgets and workflows."""

    def test_camelot_wheel_isolator_curve_tap_tempo_and_bipolar_sliders(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        from mashup_studio.gui_widgets import (
            BipolarDbSlider,
            CamelotWheelWidget,
            IsolatorCurveWidget,
            TapTempoTracker,
        )

        # 1. TapTempoTracker outlier-resistant BPM calculation
        tracker = TapTempoTracker(timeout_s=2.0)
        assert tracker.tap(10.0) is None
        assert tracker.tap(10.5) == pytest.approx(120.0, abs=0.1)
        assert tracker.tap(11.0) == pytest.approx(120.0, abs=0.1)
        assert tracker.tap(11.5) == pytest.approx(120.0, abs=0.1)
        # Outlier tap gets rejected cleanly when >= 4 intervals exist
        bpm_est = tracker.tap(12.8)
        assert bpm_est is not None
        assert 118.0 <= bpm_est <= 122.0

        # 2. Load demo workspace and verify CamelotWheelWidget direct transposition & master key
        main_window.load_demo_showcase(tmp_path / "demo_g1")
        main_window.resize(1440, 900)
        main_window.show()
        qt_app.processEvents()

        wheel = main_window.harmonic_badge.camelot_wheel
        assert isinstance(wheel, CamelotWheelWidget)
        # Demo selected clip is clip-vox-lead (2A); clicking 7A should transpose by -1 st
        wheel.key_clicked.emit(CamelotKey(7, CamelotRing.A))
        qt_app.processEvents()
        vox_clip = main_window.timeline_widget.state.clip_by_id("clip-vox-lead")
        assert vox_clip is not None
        assert vox_clip.pitch_shift.semitone_interval == -1

        # Shift+Click wheel emits master_key_clicked -> updates project master key
        wheel.master_key_clicked.emit(CamelotKey(9, CamelotRing.A))
        qt_app.processEvents()
        assert main_window.manifest.master_key == CamelotKey(9, CamelotRing.A)

        # 3. IsolatorCurveWidget mathematical response & BipolarDbSlider kill dimming
        td = main_window.transport_dock
        assert isinstance(td.low_slider, BipolarDbSlider)
        assert isinstance(td.isolator_curve, IsolatorCurveWidget)
        assert td.isolator_curve.isVisible() is True

        flat_iso = IsolatorSettings()
        assert IsolatorCurveWidget.evaluate_response_db(1000.0, flat_iso) == pytest.approx(
            0.0, abs=0.1
        )
        hpf_iso = IsolatorSettings(high_pass_enabled=True, high_pass_hz=100.0)
        assert IsolatorCurveWidget.evaluate_response_db(30.0, hpf_iso) < -20.0
        kill_iso = IsolatorSettings(low_kill=True)
        assert IsolatorCurveWidget.evaluate_response_db(60.0, kill_iso) < -25.0
        carve_iso = IsolatorSettings(vocal_pocket_carve_db=-6.0)
        assert IsolatorCurveWidget.evaluate_response_db(1850.0, carve_iso) < -4.5

        td.low_kill_button.setChecked(True)
        qt_app.processEvents()
        assert td.low_slider.is_killed is True
        td.reset_eq_button.click()
        qt_app.processEvents()
        assert td.low_slider.is_killed is False

    def test_command_palette_focus_mode_loop_wrap_cues_and_edge_trim(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        main_window.load_demo_showcase(tmp_path / "demo_g1_cmd")
        main_window.resize(1440, 900)
        main_window.show()
        qt_app.processEvents()

        # 1. Command Palette fuzzy filtering + dynamic phrase & cue jump commands + execution
        pal = main_window.create_command_palette_dialog()
        try:
            all_ids = pal.visible_command_ids()
            assert "transport.play" in all_ids
            assert any(cid.startswith("jump.phrase.") for cid in all_ids)
            assert any(cid.startswith("jump.cue.") for cid in all_ids)

            pal.search_edit.setText("bass swap")
            qt_app.processEvents()
            assert pal.visible_command_ids()[0] == "isolator.bass_swap"
            assert pal.execute_selected() is True
            assert pal.executed_command_id == "isolator.bass_swap"
        finally:
            pal.close()
            pal.deleteLater()
            qt_app.processEvents()

        vox_clip = main_window.timeline_widget.state.clip_by_id("clip-vox-lead")
        assert vox_clip is not None
        assert vox_clip.isolator.low_kill is True

        # 2. Timeline Focus Mode hides & restores Track Library and Harmonic docks cleanly
        assert main_window.is_focus_mode is False
        assert main_window.toggle_focus_mode() is True
        assert main_window.library_dock.isVisible() is False
        assert main_window.harmonic_dock.isVisible() is False
        assert main_window.toggle_focus_mode() is False
        assert main_window.library_dock.isVisible() is True
        assert main_window.harmonic_dock.isVisible() is True

        # 3. Drop hot cue at playhead + CueMarkersDialog auto-add from phrases
        sr = main_window.manifest.sample_rate_hz
        main_window.set_playhead_frame(round(sr * 2.5))
        cues_before = len(main_window.manifest.cue_markers)
        dropped = main_window.drop_cue_at_playhead("Bridge In")
        assert dropped is not None
        assert len(main_window.manifest.cue_markers) == cues_before + 1

        cue_dlg = main_window.create_cue_markers_dialog()
        try:
            added_n = cue_dlg.add_cues_from_phrases()
            assert added_n >= 1
        finally:
            cue_dlg.close()
            cue_dlg.deleteLater()
            qt_app.processEvents()

        # 4. Loop region playback wrap-around
        main_window.timeline_widget.set_loop_region(sr * 2, sr * 4, enabled=True)
        assert main_window.transport_dock.loop_button.isChecked() is True
        main_window._is_playing = True
        main_window._playback_anchor_frame = sr * 4 + 100
        main_window._playback_anchor_mono = time.monotonic() - 0.01
        main_window._on_playhead_tick()
        assert main_window.timeline_widget.state.playhead_frame == sr * 2
        main_window._is_playing = False

        # 5. Non-destructive Left/Right Clip Edge Trimming + Undo restoration
        ctrl = main_window.timeline_widget.controller
        drums_clip = main_window.timeline_widget.state.clip_by_id("clip-inst-drums")
        assert drums_clip is not None
        orig_in = drums_clip.source_in_frame
        orig_out = drums_clip.source_out_frame
        orig_off = drums_clip.timeline_offset_frames

        trimmed_in, _ = ctrl.trim_clip_in(
            "clip-inst-drums", orig_off + sr, fine_nudge=True, record_undo=True
        )
        assert trimmed_in.source_in_frame == orig_in + sr
        assert trimmed_in.timeline_offset_frames == orig_off + sr

        trimmed_out, _ = ctrl.trim_clip_out(
            "clip-inst-drums", orig_off + orig_out - sr, fine_nudge=True, record_undo=True
        )
        assert trimmed_out.source_out_frame == orig_out - sr

        assert main_window.timeline_widget.undo() is True
        assert main_window.timeline_widget.undo() is True
        restored = main_window.timeline_widget.state.clip_by_id("clip-inst-drums")
        assert restored is not None
        assert restored.source_in_frame == orig_in
        assert restored.source_out_frame == orig_out
        assert restored.timeline_offset_frames == orig_off

        # 6. Track Library ±8% BPM quick-filter & Clear button
        lib = main_window.library_dock
        total_rows = lib.model.rowCount()
        lib.bpm_window_button.setChecked(True)
        qt_app.processEvents()
        assert lib.clear_filters_button.isVisible() is True
        assert lib.proxy_model.rowCount() < total_rows
        lib.clear_filters_button.click()
        qt_app.processEvents()
        assert lib.proxy_model.rowCount() == total_rows
        assert lib.clear_filters_button.isVisible() is False

        # 7. Minimap bar viewport pan & zoom range signals sync cleanly
        mm_bar = main_window.timeline_workspace.minimap_bar
        mm_bar.viewport_range_requested.emit(float(sr * 2), float(sr * 10))
        qt_app.processEvents()
        assert main_window.timeline_widget.state.viewport.start_frame == pytest.approx(
            float(sr * 2), abs=200.0
        )
        mm_bar.zoom_fit_requested.emit()
        qt_app.processEvents()
        assert main_window.timeline_widget.state.viewport.start_frame == pytest.approx(0.0)


class TestGoal2SliceCForensicRemediations:
    """Deterministic regressions for all Slice C defects (C5, C6, C8, H1-H14, M8-M14, L1-L10)."""

    def test_c5_c6_c8_critical_stem_relink_and_tempo_origin_regressions(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        """C5: mismatched temp WAV SHA; C6: longer relink BeatGrid; C8: source_origin > 0."""
        from mashup_studio.gui_main import _compose_time_map_with_tempo_automation

        sr = DEFAULT_SAMPLE_RATE_HZ
        # C5: Separating a demo/memory-only track where stem_cache_key SHA != track.audio_sha256
        #     must NOT crash with ContractValidationError and must set stem_cache_key=None.
        main_window.load_demo_showcase(tmp_path / "demo_c5")
        inst_trk = main_window.timeline_widget.state.track_by_id("track-inst")
        assert inst_trk is not None
        temp_wav_sha = _sha("temp-staged-wav-different-digest")
        assert temp_wav_sha != inst_trk.audio_sha256
        n_demo = inst_trk.duration_frames
        dummy_stem = np.zeros((n_demo, 2), dtype=np.float32)
        c5_params = StemSeparationParams(
            model_id="demo-sep",
            model_sha256=_sha("model-c5"),
            sample_rate_hz=sr,
        )
        mismatched_keys = {
            StemKind.VOCALS: StemCacheKey(
                source_audio_sha256=temp_wav_sha,
                stem_kind=StemKind.VOCALS,
                params=c5_params,
            ),
            StemKind.INSTRUMENTAL: StemCacheKey(
                source_audio_sha256=temp_wav_sha,
                stem_kind=StemKind.INSTRUMENTAL,
                params=c5_params,
            ),
        }
        created = main_window._apply_separated_stems_to_track(
            "track-inst",
            {StemKind.VOCALS: dummy_stem, StemKind.INSTRUMENTAL: dummy_stem},
            "demo-sep",
            stem_cache_keys=mismatched_keys,
        )
        assert len(created) == 2
        assert all(c.stem_cache_key is None for c in created)

        # C6: relink_track_audio() with a longer WAV on a beat-analyzed track updates
        #     beat_grid.total_frames instead of crashing with ContractValidationError!
        short_frames = sr // 2
        long_frames = sr
        grid_short = _make_beat_grid(short_frames, bpm=120.0, sr=sr)
        trk_relink = SourceTrackRef(
            track_id="trk-relink-c6",
            audio_sha256=_sha("relink-orig"),
            original_filename="orig_short.wav",
            duration_frames=short_frames,
            sample_rate_hz=sr,
            beat_grid=grid_short,
        )
        clip_relink = StemClip(
            clip_id="clip-relink-c6",
            track_id="trk-relink-c6",
            stem_kind=StemKind.FULL_MIX,
            source_out_frame=short_frames,
        )
        m_c6 = MashupProjectManifest(
            project_id="proj-c6",
            title="Relink Longer",
            sample_rate_hz=sr,
            tracks=(trk_relink,),
            clips=(clip_relink,),
        )
        main_window.timeline_widget.set_manifest(m_c6, reset_undo=True, record_undo=False)
        longer_wav = tmp_path / "longer_relink.wav"
        t_long = np.arange(long_frames, dtype=np.float64) / float(sr)
        sig_long = np.column_stack(
            [
                (0.3 * np.sin(2.0 * np.pi * 440.0 * t_long)).astype(np.float32),
                (0.3 * np.sin(2.0 * np.pi * 440.0 * t_long)).astype(np.float32),
            ]
        )
        soundfile.write(str(longer_wav), sig_long, sr, subtype="FLOAT")
        ok_relink = main_window.relink_track_audio("trk-relink-c6", longer_wav)
        assert ok_relink is True
        relinked_trk = main_window.timeline_widget.state.track_by_id("trk-relink-c6")
        assert relinked_trk is not None
        assert relinked_trk.duration_frames == long_frames
        assert relinked_trk.beat_grid is not None
        assert relinked_trk.beat_grid.total_frames == long_frames

        # C8: _compose_time_map_with_tempo_automation on source_origin > 0 preserves source_origin!
        clip_c8 = StemClip(
            clip_id="clip-c8",
            track_id="trk-relink-c6",
            stem_kind=StemKind.VOCALS,
            source_in_frame=0,
            source_out_frame=48_000,
            timeline_offset_frames=0,
            time_map=(
                WarpAnchor(10_000, 0, pinned=True),
                WarpAnchor(48_000, 38_000, pinned=True),
            ),
        )
        tempo_auto = (
            TempoAutomationPoint(position_beats=0.0, bpm=120.0),
            TempoAutomationPoint(position_beats=2.0, bpm=150.0),
        )
        composed_map = _compose_time_map_with_tempo_automation(
            48_000,
            clip=clip_c8,
            base_map=clip_c8.time_map,
            source_bpm=120.0,
            sample_rate_hz=sr,
            master_bpm=120.0,
            tempo_automation=tempo_auto,
        )
        assert len(composed_map) >= 2
        assert composed_map[0].source_frame == 10_000
        assert composed_map[0].target_frame == 0
        # Verify zero 10,000x compression spikes between adjacent anchors
        for a0, a1 in itertools.pairwise(composed_map):
            ratio = (a1.source_frame - a0.source_frame) / float(a1.target_frame - a0.target_frame)
            assert 0.5 <= ratio <= 2.0
        qt_app.processEvents()

    def test_h1_h2_m13_drums_unpitched_micro_tuning_and_split_wheel_arcs(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        """H1: DRUMS unpitched; H2: >100c micro-tuning carry; M13: split source keys."""
        sr = DEFAULT_SAMPLE_RATE_HZ
        main_window.load_demo_showcase(tmp_path / "demo_h1")
        main_window.resize(1440, 900)
        main_window.show()
        qt_app.processEvents()

        # H1: Select DRUMS clip -> UNPITCHED · DRUMS, controls disabled, wheel click ignored!
        main_window.timeline_widget.controller.set_selected_clip("clip-inst-drums")
        main_window.timeline_widget.clip_selected.emit("clip-inst-drums")
        qt_app.processEvents()
        badge = main_window.harmonic_badge
        assert badge.badge_state is not None
        assert badge.badge_state.is_unpitched is True
        assert "UNPITCHED" in badge.badge_state.badge_title.upper()
        assert badge.semitone_spin.isEnabled() is False
        assert badge.apply_compatible_button.isEnabled() is False
        assert badge.apply_exact_button.isEnabled() is False

        # Wheel click & apply_clip_pitch_shift on DRUMS must refuse non-zero transposition!
        badge.camelot_wheel.key_clicked.emit(CamelotKey(9, CamelotRing.A))
        qt_app.processEvents()
        assert main_window.apply_clip_pitch_shift("clip-inst-drums", 2, None, "Test") is False
        drums_clip = main_window.timeline_widget.state.clip_by_id("clip-inst-drums")
        assert drums_clip is not None
        assert drums_clip.pitch_shift.semitone_interval == 0

        # H1: find_split_targets must NEVER choose DRUMS as vocal_clip
        trk_d = SourceTrackRef(
            track_id="trk-d",
            audio_sha256=_sha("h1-d"),
            original_filename="drums.wav",
            duration_frames=sr,
            sample_rate_hz=sr,
            key_analysis=_make_key("8A"),
        )
        trk_m = SourceTrackRef(
            track_id="trk-m",
            audio_sha256=_sha("h1-m"),
            original_filename="mel.wav",
            duration_frames=sr,
            sample_rate_hz=sr,
            key_analysis=_make_key("2A"),
        )
        m_drums_only = MashupProjectManifest(
            project_id="proj-h1-d",
            title="Drums Split Guard",
            sample_rate_hz=sr,
            master_key=CamelotKey(8, CamelotRing.A),
            tracks=(trk_d, trk_m),
            clips=(
                StemClip("c-drums", "trk-d", StemKind.DRUMS, sr),
                StemClip("c-mix", "trk-m", StemKind.FULL_MIX, sr),
            ),
        )
        vox_target, companions = HarmonicMatchViewModel.find_split_targets(
            m_drums_only, selected_clip_id="c-drums"
        )
        assert vox_target is None or vox_target.stem_kind is not StemKind.DRUMS
        assert all(c.stem_kind is not StemKind.DRUMS for c in companions)

        # H2: Extreme micro-tuning (405.0 Hz -> 440.0 Hz, +143.5c) must NOT double-count!
        semi_405, micro_405 = decompose_semitone_and_micro_tuning(0, 405.0, 440.0)
        assert semi_405 == 1
        assert abs(micro_405 - 43.51) < 1.0
        pitch_405 = PitchShiftSpec(
            semitone_interval=semi_405,
            micro_tuning_cents=micro_405,
            formant_preserve=True,
        )
        st_405 = HarmonicMatchViewModel.compute_state(
            source_key=CamelotKey(8, CamelotRing.A),
            target_key=CamelotKey(8, CamelotRing.A),
            source_tuning_hz=405.0,
            master_tuning_hz=440.0,
            current_pitch_shift=pitch_405,
            selected_is_vocal=True,
        )
        assert st_405.current_semitone_shift == 0
        assert st_405.current_landed_key == CamelotKey(8, CamelotRing.A)
        assert st_405.is_currently_compatible is True
        assert st_405.current_applied_semitones == pytest.approx(pitch_405.net_semitones, abs=1e-4)
        assert st_405.current_applied_semitones < 1.6  # Definitely NOT double-counted ~2.435!

        # M13: Selecting the instrumental clip populates distinct split vocal/companion source keys
        main_window.timeline_widget.controller.set_selected_clip("clip-inst-other")
        main_window.timeline_widget.clip_selected.emit("clip-inst-other")
        qt_app.processEvents()
        inst_badge = main_window.harmonic_badge.badge_state
        assert inst_badge is not None
        assert inst_badge.split_plan is not None
        assert inst_badge.split_vocal_source_key == CamelotKey(2, CamelotRing.A)
        assert inst_badge.split_companion_source_key == CamelotKey(8, CamelotRing.A)
        pm = main_window.harmonic_badge.camelot_wheel.grab()
        assert pm.width() > 0
        assert pm.height() > 0

    def test_h4_h5_h7_h8_h9_h10_widgets_loop_mixer_and_meter_regressions(
        self,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """H4 palette click, H5 slider cancel, H7 live loop, H8 reset, H9 trim, H10 meter."""
        from mashup_studio.gui_widgets import (
            BipolarDbSlider,
            CommandPaletteItem,
            StereoLevelMeterWidget,
            StudioCommandPaletteDialog,
        )
        from mashup_studio.timeline_state import TimelineInteractionMode

        adapter, device = wgpu_device
        sr = DEFAULT_SAMPLE_RATE_HZ

        # H4: StudioCommandPaletteDialog executes once on click+activate & ignores disabled rows!
        calls: list[str] = []
        pal = StudioCommandPaletteDialog(
            commands=(
                CommandPaletteItem(
                    command_id="cmd.enabled",
                    title="Enabled Action",
                    category="Test",
                    callback=lambda: calls.append("enabled"),
                    enabled=True,
                ),
                CommandPaletteItem(
                    command_id="cmd.disabled",
                    title="Disabled Action",
                    category="Test",
                    callback=lambda: calls.append("disabled"),
                    enabled=False,
                ),
            )
        )
        try:
            # Clicking disabled row (row 1) while row 0 is current MUST execute NOTHING!
            pal._list_widget.setCurrentRow(0)
            disabled_item = pal._list_widget.item(1)
            assert disabled_item is not None
            assert pal.execute_item(disabled_item) is False
            assert calls == []

            # Clicking enabled row then firing itemActivated executes ONCE only!
            enabled_item = pal._list_widget.item(0)
            assert enabled_item is not None
            pal._list_widget.itemClicked.emit(enabled_item)
            pal._list_widget.itemActivated.emit(enabled_item)
            assert calls == ["enabled"]
        finally:
            pal.close()
            pal.deleteLater()
            qt_app.processEvents()

        # H5: BipolarDbSlider Shift+drag takes focus & cancel_fine_drag stops further updates
        slider = BipolarDbSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(-240, 60)
        slider.setValue(0)
        slider.resize(200, 24)
        slider.show()
        qt_app.processEvents()
        try:
            pt0 = QtCore.QPointF(100.0, 12.0)
            slider.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    pt0,
                    pt0,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.ShiftModifier,
                )
            )
            assert slider.isSliderDown()
            anchor_before = slider._fine_anchor_x
            assert anchor_before is not None
            slider.cancel_fine_drag()
            assert not slider.isSliderDown()
            assert slider._fine_anchor_x is None
            val_before = slider.value()
            pt1 = QtCore.QPointF(160.0, 12.0)
            slider.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove,
                    pt1,
                    pt1,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.ShiftModifier,
                )
            )
            assert slider.value() == val_before
        finally:
            slider.close()
            slider.deleteLater()
            qt_app.processEvents()

        # H10: StereoLevelMeterWidget rejects NaN/Inf without latching clip LED
        meter = StereoLevelMeterWidget()
        try:
            meter.set_levels(float("nan"), float("inf"))
            assert meter._left_level == 0.0
            assert meter._right_level == 0.0
            assert not meter.is_clipped
        finally:
            meter.close()
            meter.deleteLater()

        # H7, H8, H9, H10 on MashupMainWindow with real MashupMixer
        provider = _TmpDirectoryProvider(tmp_path / "h7_root")
        with MashupMixer(sample_rate_hz=sr) as live_mixer:
            win = MashupMainWindow(
                directory_provider=provider,
                mixer=live_mixer,
                no_audio=True,
                device=device,
                adapter=adapter,
            )
            try:
                win.load_demo_showcase(tmp_path / "demo_h7")
                proj_end = win._project_end_frame(win.manifest)
                assert proj_end > sr * 4

                # H7a: Loop end > project_end wraps at project_end instead of stopping!
                win.timeline_widget.set_loop_region(sr, proj_end + sr * 4, enabled=True)
                win._is_playing = True
                win._playback_anchor_frame = proj_end + 100
                win._playback_anchor_mono = time.monotonic() - 0.01
                win._on_playhead_tick()
                assert win.is_playing is True
                assert win.timeline_widget.state.playhead_frame == sr
                win._is_playing = False

                # H7b: Live mixer loop wrap does NOT re-seek while stats.playhead_frame >= loop_end
                seek_calls: list[int] = []
                orig_seek = live_mixer.seek

                def _spy_seek(frame: int) -> None:
                    seek_calls.append(int(frame))
                    orig_seek(frame)

                monkeypatch.setattr(live_mixer, "seek", _spy_seek)

                class _FakeStats:
                    def __init__(self, ph: int) -> None:
                        self.playhead_frame = ph
                        self.vocal_presence = 0.0

                fake_stats = _FakeStats(sr * 3 + 50)
                monkeypatch.setattr(type(live_mixer), "stats", property(lambda _s: fake_stats))
                win.timeline_widget.set_loop_region(sr, sr * 3, enabled=True)
                win._is_playing = True
                win._mixer_stream_active = True
                win._on_playhead_tick()
                win._on_playhead_tick()
                win._on_playhead_tick()
                # Only ONE seek emitted until stats.playhead_frame actually catches up!
                assert seek_calls == [sr]
                fake_stats.playhead_frame = sr + 200
                win._on_playhead_tick()
                assert win._pending_loop_seek_target is None
                win._is_playing = False
                win._mixer_stream_active = False
                monkeypatch.undo()

                # H8: new_project(), open_project(), and load_demo_showcase() reset loop & toast
                win.timeline_widget.set_loop_region(sr, sr * 3, enabled=True)
                win.timeline_workspace.toast_overlay.show_toast("Looping")
                win.new_project()
                assert win.timeline_widget.state.loop_enabled is False
                assert win.timeline_widget.state.loop_start_frame == 0
                assert win.timeline_widget.state.loop_end_frame == 0

                win.load_demo_showcase(tmp_path / "demo_h8_2")
                win.timeline_widget.set_loop_region(sr, sr * 3, enabled=True)
                saved_p = tmp_path / "saved_h8.mashup"
                assert win.save_project(saved_p) is True
                assert win.open_project(saved_p) is True
                assert win.timeline_widget.state.loop_enabled is False

                win.timeline_widget.set_loop_region(sr, sr * 3, enabled=True)
                win.load_demo_showcase(tmp_path / "demo_h8_3")
                assert win.timeline_widget.state.loop_enabled is False

                # H9: Defer mixer lane rebuild during DRAGGING_CLIP_OUT; flush on drag_finished!
                rem_calls: list[str] = []
                orig_rem = live_mixer.remove_lane

                def _spy_rem(lid: str) -> None:
                    rem_calls.append(lid)
                    orig_rem(lid)

                monkeypatch.setattr(live_mixer, "remove_lane", _spy_rem)
                drums = win.timeline_widget.state.clip_by_id("clip-inst-drums")
                assert drums is not None
                win.timeline_widget.state.interaction_mode = (
                    TimelineInteractionMode.DRAGGING_CLIP_OUT
                )
                win.timeline_widget.controller.trim_clip_out(
                    "clip-inst-drums",
                    drums.timeline_offset_frames + drums.source_out_frame - sr,
                    fine_nudge=True,
                    record_undo=False,
                )
                win._sync_mixer_from_manifest(win.manifest)
                assert "clip-inst-drums" not in rem_calls
                win.timeline_widget.state.interaction_mode = TimelineInteractionMode.IDLE
                win.timeline_widget.drag_finished.emit()
                qt_app.processEvents()
                assert "clip-inst-drums" in rem_calls

                # H9b: register_track_stem_audio clears stale lane in mixer
                rem_calls.clear()
                new_audio = np.full((drums.source_out_frame, 2), 0.1, dtype=np.float32)
                win.register_track_stem_audio(drums.track_id, drums.stem_kind, new_audio)
                assert "clip-inst-drums" in rem_calls
                monkeypatch.undo()

                # H10: _update_live_level_meter on warped vocal clip with leading silence -> finite!
                trk_v = SourceTrackRef(
                    track_id="trk-v-lead",
                    audio_sha256=_sha("v-lead"),
                    original_filename="v_lead.wav",
                    duration_frames=sr * 2,
                    sample_rate_hz=sr,
                )
                clip_v = StemClip(
                    clip_id="clip-v-lead",
                    track_id="trk-v-lead",
                    stem_kind=StemKind.VOCALS,
                    source_in_frame=0,
                    source_out_frame=sr,
                    timeline_offset_frames=0,
                    time_map=(
                        WarpAnchor(0, 20_000, pinned=True),
                        WarpAnchor(sr, sr + 20_000, pinned=True),
                    ),
                )
                m_v = MashupProjectManifest(
                    project_id="proj-h10",
                    title="Leading Silence Vocal",
                    sample_rate_hz=sr,
                    tracks=(trk_v,),
                    clips=(clip_v,),
                )
                win.timeline_widget.set_manifest(m_v, reset_undo=True, record_undo=False)
                vox_buf = np.full((sr, 2), 0.5, dtype=np.float32)
                win.register_clip_audio("clip-v-lead", vox_buf)
                # Playhead at 5_000 and 19_900 (inside leading silence -> negative v_src!)
                for test_f in (5_000, 19_900):
                    win._update_live_level_meter(test_f)
                    assert math.isfinite(win.transport_dock._level_meter._left_level)
                    assert win.transport_dock._level_meter._left_level == 0.0
                    assert win.transport_dock._level_meter.is_clipped is False
            finally:
                win.dispose()
                win.close()
                qt_app.processEvents()

    def test_h11_h12_h13_h14_m8_to_m14_l1_to_l10_shell_regressions(
        self,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """H11-H14, M8-M14, L1-L2, L4, L7, L9-L10 comprehensive shell regressions."""
        import threading

        from mashup_studio.contracts import CueKind, CueMarker, MipmapDType
        from mashup_studio.gui_models import ModelCatalogTableModel
        from mashup_studio.gui_widgets import (
            CamelotBadgeDelegate,
            IsolatorCurveWidget,
            TapTempoTracker,
        )
        from mashup_studio.mipmap import MipmapCacheKey, MipmapCacheStore

        adapter, device = wgpu_device
        sr48 = 48_000
        sr44 = 44_100

        # L1: TapTempoTracker rejects NaN/Inf without wedging
        tapper = TapTempoTracker(timeout_s=2.0)
        assert tapper.tap(float("nan")) is None
        assert tapper.tap(float("inf")) is None
        assert tapper.tap(10.0) is None
        assert tapper.tap(10.5) == pytest.approx(120.0, abs=0.2)

        # L2: IsolatorCurveWidget renders cleanly with custom crossovers
        curve = IsolatorCurveWidget()
        try:
            curve.set_isolator(IsolatorSettings(low_crossover_hz=180.0, high_crossover_hz=4200.0))
            pm_curve = curve.grab()
            assert pm_curve.width() > 0
            assert pm_curve.height() > 0
        finally:
            curve.close()
            curve.deleteLater()

        # L4: CamelotBadgeDelegate on tiny 4x4 rect paints without negative geometry
        delegate = CamelotBadgeDelegate()
        img = QtGui.QImage(16, 16, QtGui.QImage.Format.Format_ARGB32)
        painter = QtGui.QPainter(img)
        try:
            opt = QtWidgets.QStyleOptionViewItem()
            opt.rect = QtCore.QRect(0, 0, 4, 4)
            delegate.paint(painter, opt, QtCore.QModelIndex())
        finally:
            painter.end()

        # L7: MIME RecursionError, duplicate SHA dedupe, & ModelCatalog fingerprint invalidation
        assert decode_track_mime_payload((b"[" * 10_000) + (b"]" * 10_000)) == ()

        rec_a1 = SourceTrackRef(
            track_id="t-dup-1",
            audio_sha256=_sha("dup-sha"),
            original_filename="dup1.wav",
            duration_frames=sr48,
            sample_rate_hz=sr48,
        )
        rec_a2 = replace(rec_a1, track_id="t-dup-2", original_filename="dup2.wav")
        tbl_model = TrackLibraryTableModel([rec_a1, rec_a2])
        assert tbl_model.rowCount() == 1
        assert (
            tbl_model.data(tbl_model.index(0, 0), QtCore.Qt.ItemDataRole.DisplayRole) == "dup2.wav"
        )

        prov_l7 = _TmpDirectoryProvider(tmp_path / "l7_root")
        mm_l7 = ModelManager(layout=prov_l7.resolve())
        custom_l7 = tmp_path / "custom_l7.onnx"
        custom_l7.write_bytes(b"original-onnx-v1")
        inst_l7 = mm_l7.install_custom_onnx(custom_l7)
        cat_model = ModelCatalogTableModel(mm_l7)
        cat_model.mark_model_status(inst_l7.model_id, ModelStatusKind.VERIFIED_OK)
        assert cat_model.status_for_model(inst_l7.model_id) is ModelStatusKind.VERIFIED_OK
        # Modify installed file on disk -> refresh_from_manager must demote VERIFIED_OK!
        (mm_l7.models_dir / inst_l7.entry.filename).write_bytes(b"modified-onnx-v2-different-size!")
        cat_model.refresh_from_manager()
        assert cat_model.status_for_model(inst_l7.model_id) is ModelStatusKind.INSTALLED_UNVERIFIED

        # M10: Offline DSP hard-zero at <= -95.9 dB (parity with _rt_audio.cpp)
        from mashup_studio.gui_main import _db_to_linear_gain

        assert _db_to_linear_gain(-96.0) == 0.0
        assert _db_to_linear_gain(-95.9) == 0.0
        assert _db_to_linear_gain(0.0) == pytest.approx(1.0)
        tone = np.full((2048, 2), 0.5, dtype=np.float32)
        clip_iso_zero = StemClip(
            clip_id="c-m10-iso",
            track_id="t-m10",
            stem_kind=StemKind.OTHER,
            source_out_frame=2048,
            isolator=IsolatorSettings(low_gain_db=-96.0, mid_gain_db=-96.0, high_gain_db=-96.0),
        )
        zeroed_iso = _apply_offline_clip_dsp(
            tone, clip_iso_zero, sample_rate_hz=sr48, master_bpm=120.0
        )
        assert float(np.max(np.abs(zeroed_iso))) == 0.0

        # H11, H12, H13, H14, M8, M9, M11, M12, M14, L9, L10 on MashupMainWindow
        provider = _TmpDirectoryProvider(tmp_path / "h11_root")
        with MashupMixer(sample_rate_hz=sr44) as mixer44:
            win = MashupMainWindow(
                manifest=MashupProjectManifest(
                    project_id="proj-441-h11",
                    title="44.1k Project",
                    sample_rate_hz=sr44,
                    master_bpm=120.0,
                ),
                directory_provider=provider,
                mixer=mixer44,
                no_audio=True,
                device=device,
                adapter=adapter,
            )
            try:
                # H11: Adding a 48 kHz library track to a 44.1 kHz project resamples cleanly!
                wav48 = tmp_path / "lib_48k.wav"
                t48 = np.arange(sr48, dtype=np.float64) / float(sr48)
                sig48 = np.column_stack(
                    [
                        (0.3 * np.sin(2.0 * np.pi * 440.0 * t48)).astype(np.float32),
                        (0.3 * np.sin(2.0 * np.pi * 440.0 * t48)).astype(np.float32),
                    ]
                )
                soundfile.write(str(wav48), sig48, sr48, subtype="FLOAT")
                sha48 = hashlib.sha256(wav48.read_bytes()).hexdigest()
                trk48 = SourceTrackRef(
                    track_id="trk-48k",
                    audio_sha256=sha48,
                    original_filename="lib_48k.wav",
                    duration_frames=sr48,
                    sample_rate_hz=sr48,
                    beat_grid=_make_beat_grid(sr48, bpm=120.0, sr=sr48),
                    source_path=str(wav48),
                )
                clip_added = win.add_track_to_timeline(trk48)
                added_trk = win.timeline_widget.state.track_by_id(clip_added.track_id)
                assert added_trk is not None
                assert added_trk.sample_rate_hz == sr44
                assert abs(added_trk.duration_frames - sr44) <= 16
                assert clip_added.source_out_frame == added_trk.duration_frames
                assert clip_added.clip_id in mixer44.lane_ids

                # H12: MipmapCacheStore separates 44.1k vs 48k keys and auto-rebuilds corrupt .msmp!
                mm_dir = win._resolve_mipmap_cache_dir()
                store = MipmapCacheStore(mipmaps_dir=mm_dir)
                k44 = MipmapCacheKey(
                    source_digest=added_trk.audio_sha256,
                    stem_kind=StemKind.FULL_MIX,
                    sample_rate_hz=sr44,
                    dtype=MipmapDType.FLOAT32,
                )
                k48 = MipmapCacheKey(
                    source_digest=added_trk.audio_sha256,
                    stem_kind=StemKind.FULL_MIX,
                    sample_rate_hz=sr48,
                    dtype=MipmapDType.FLOAT32,
                )
                assert store.resolve_path(k44) != store.resolve_path(k48)
                p44 = store.resolve_path(k44)
                assert p44.is_file()
                # Corrupt on-disk .msmp -> _try_bind_cached_mipmap returns None and rebuild works!
                p44.write_bytes(b"CORRUPT_HEADER_DATA")
                assert win._try_bind_cached_mipmap(added_trk, StemKind.FULL_MIX) is None
                rebuilt = win._build_and_bind_track_mipmap(
                    added_trk,
                    StemKind.FULL_MIX,
                    np.zeros((added_trk.duration_frames, 2), dtype=np.float32),
                )
                assert rebuilt is not None
                assert rebuilt.header.sample_rate_hz == sr44

                # H13: import_audio_files_async snapshots BeatThis path on GUI thread (not worker!)
                gui_tid = threading.get_ident()
                manager_access_tids: list[int] = []
                orig_list_models = win.model_manager.list_models

                def _spy_list_models(
                    *, task: ModelTask | None = None
                ) -> tuple[ModelCatalogEntry, ...]:
                    manager_access_tids.append(threading.get_ident())
                    return orig_list_models(task=task)

                monkeypatch.setattr(win.model_manager, "list_models", _spy_list_models)
                assert win.import_audio_files_async([wav48], zoom_to_fit=False) is True
                deadline = time.monotonic() + 10.0
                while win._active_import_handles and time.monotonic() < deadline:
                    qt_app.processEvents()
                    time.sleep(0.01)
                qt_app.processEvents()
                assert all(tid == gui_tid for tid in manager_access_tids)
                monkeypatch.undo()

                # H14: drop_cue_at_playhead, create_cue_markers_dialog phrase presets, & Jump-to-Cue
                #      all agree under tempo_automation!
                tempo_auto = (
                    TempoAutomationPoint(position_beats=0.0, bpm=120.0),
                    TempoAutomationPoint(position_beats=4.0, bpm=180.0),
                )
                # Beat 8 = 2.0s (at 120) + 1.3333s (at 180) = 3.3333s = round(sr44 * 10 / 3)
                beat8_frame = round(sr44 * (10.0 / 3.0))
                trk_h14 = SourceTrackRef(
                    track_id="trk-h14",
                    audio_sha256=_sha("h14-tempo"),
                    original_filename="h14.wav",
                    duration_frames=sr44 * 8,
                    sample_rate_hz=sr44,
                    phrases=(
                        PhraseSegment(
                            label=PhraseLabel.CHORUS,
                            start_seconds=beat8_frame / float(sr44),
                            end_seconds=6.0,
                            start_frame=beat8_frame,
                            end_frame=sr44 * 6,
                            start_bar=2,
                            end_bar=4,
                        ),
                    ),
                )
                m_h14 = MashupProjectManifest(
                    project_id="proj-h14",
                    title="Tempo Cues",
                    sample_rate_hz=sr44,
                    master_bpm=120.0,
                    tracks=(trk_h14,),
                    clips=(StemClip("c-h14", "trk-h14", StemKind.FULL_MIX, sr44 * 8),),
                    tempo_automation=tempo_auto,
                    cue_markers=(
                        CueMarker(
                            cue_id="cue-b8",
                            label="Beat8",
                            position_beats=8.0,
                            kind=CueKind.HOT_CUE,
                        ),
                    ),
                )
                win.timeline_widget.set_manifest(m_h14, reset_undo=True, record_undo=False)
                cue_dlg_h14 = win.create_cue_markers_dialog()
                try:
                    assert len(cue_dlg_h14._phrase_presets) == 1
                    assert cue_dlg_h14._phrase_presets[0][1] == pytest.approx(8.0, abs=0.05)
                finally:
                    cue_dlg_h14.close()
                    cue_dlg_h14.deleteLater()
                pal_items = win.build_command_palette_items()
                jump_b8 = next(it for it in pal_items if it.command_id == "jump.cue.cue-b8")
                jump_b8.callback()
                assert abs(win.timeline_widget.state.playhead_frame - beat8_frame) <= 4

                # L10: Command palette callbacks read live manifest (not stale open-time closure!)
                mono_cmd = next(it for it in pal_items if it.command_id == "transport.mono")
                assert not win.manifest.mono_club_check
                # Mutate manifest AFTER building palette items
                win.set_mono_club_check(True)
                assert bool(win.manifest.mono_club_check) is True
                mono_cmd.callback()
                assert not win.manifest.mono_club_check

                # L9: Phrase loop request does NOT double-seek the mixer!
                seek_log: list[int] = []
                orig_seek44 = mixer44.seek

                def _spy_seek44(frame: int) -> None:
                    seek_log.append(int(frame))
                    orig_seek44(frame)

                monkeypatch.setattr(mixer44, "seek", _spy_seek44)
                win._on_phrase_loop_requested(sr44, sr44 * 3)
                assert seek_log == []
                monkeypatch.undo()

                # M8: Bare Tab on timeline toggles Focus Mode; Tab in QLineEdit does NOT!
                win.resize(1440, 900)
                win.show()
                qt_app.processEvents()
                win.timeline_widget.setFocus()
                qt_app.processEvents()
                assert not win.is_focus_mode
                tab_ev = QtGui.QKeyEvent(
                    QtCore.QEvent.Type.KeyPress,
                    QtCore.Qt.Key.Key_Tab,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
                QtWidgets.QApplication.sendEvent(win.timeline_widget, tab_ev)
                assert bool(win.is_focus_mode) is True
                # Tab when focused on library search_edit must NOT toggle Focus Mode
                monkeypatch.setattr(
                    QtWidgets.QApplication, "focusWidget", lambda: win.library_dock.search_edit
                )
                tab_ev2 = QtGui.QKeyEvent(
                    QtCore.QEvent.Type.KeyPress,
                    QtCore.Qt.Key.Key_Tab,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
                QtWidgets.QApplication.sendEvent(win, tab_ev2)
                assert bool(win.is_focus_mode) is True
                monkeypatch.undo()
                win.toggle_focus_mode()  # Restore normal docks

                # M12: Repeated load_demo_showcase_interactive() cleans up prior demo temp dir!
                win.load_demo_showcase_interactive()
                first_demo_dir = win._demo_temp_dir
                assert first_demo_dir is not None
                first_path = Path(first_demo_dir.name)
                assert first_path.is_dir()
                win.load_demo_showcase_interactive()
                assert not first_path.exists()

                # M9: StemSeparationDialog stages temp WAV off the GUI thread!
                onnx_m9 = tmp_path / "m9_async_stage.onnx"
                onnx_m9.write_bytes(_build_minimal_time_mid_side_onnx_bytes())
                inst_m9 = win.model_manager.install_custom_onnx(
                    onnx_m9,
                    task=ModelTask.VOCAL_SEPARATION,
                    output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
                )
                sep_m9 = win.create_stem_separation_dialog("track-inst")
                assert sep_m9 is not None
                stage_tids: list[int] = []
                orig_stage = sep_m9._ensure_source_wav_path

                def _spy_stage() -> Path:
                    stage_tids.append(threading.get_ident())
                    return orig_stage()

                monkeypatch.setattr(sep_m9, "_ensure_source_wav_path", _spy_stage)
                try:
                    for idx in range(sep_m9.model_combo.count()):
                        ent = sep_m9.model_combo.itemData(idx)
                        if ent is not None and ent.model_id == inst_m9.model_id:
                            sep_m9.model_combo.setCurrentIndex(idx)
                            break
                    assert sep_m9.start_separation() is True
                    # Immediately after start_separation(), GUI thread did NOT write temp WAV!
                    deadline = time.monotonic() + 20.0
                    while sep_m9.is_running and time.monotonic() < deadline:
                        qt_app.processEvents()
                        time.sleep(0.02)
                    qt_app.processEvents()
                    assert len(stage_tids) == 1
                    assert stage_tids[0] != gui_tid
                finally:
                    sep_m9.close()
                    sep_m9.deleteLater()
                    qt_app.processEvents()
                monkeypatch.undo()

                # M11, M14: StemSeparationDialog guards deleted C++ dialog & stale project_gen!
                sep_dlg = win.create_stem_separation_dialog("track-inst")
                assert sep_dlg is not None
                try:
                    # M14: Switch project -> stale separation_completed must NOT mutate new project
                    win.new_project(title="Fresh After Sep")
                    sep_dlg.separation_completed.emit(
                        "track-inst",
                        {StemKind.VOCALS: np.zeros((1024, 2), dtype=np.float32)},
                        "stale-model",
                    )
                    qt_app.processEvents()
                    assert win.manifest.title == "Fresh After Sep"
                    assert win.manifest.clips == ()

                    # M11: Alive flag drops to False when dialog is destroyed
                    alive_ref = sep_dlg._alive_flag
                    assert alive_ref[0] is True
                finally:
                    sep_dlg.close()
                    sep_dlg.deleteLater()
                    qt_app.processEvents()
                    qt_app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
                    qt_app.processEvents()
                assert alive_ref[0] is False
            finally:
                # M12: dispose() clears _bound_mipmaps & _track_source_paths
                win.dispose()
                assert len(win._bound_mipmaps) == 0
                assert len(win._track_source_paths) == 0
                win.close()
                qt_app.processEvents()


def test_pass2_h1_h2_h4_m1_l5_gui_main_regressions(
    qt_app: QtWidgets.QApplication,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    tmp_path: Path,
) -> None:
    """Pass-2 H1, H2, H4 (dock), M1, L5 regressions in gui_main.py."""
    from types import SimpleNamespace

    from mashup_studio.gui_main import _resample_track_metadata_to_sample_rate

    _adapter, device = wgpu_device

    # H1-a: _resample_track_metadata_to_sample_rate handles bumped first downbeat cleanly
    # At 48k -> 44.1k (scale=0.91875): round(6*scale)=6 and round(7*scale)=6 -> downbeat bumps to 7!
    bumped_grid = BeatGrid(
        sample_rate_hz=48_000,
        total_frames=48_000,
        nominal_bpm=120.0,
        beats=(
            BeatMarker(6.0 / 48_000.0, 6, 4, 0, False, 0.9),
            BeatMarker(7.0 / 48_000.0, 7, 1, 1, True, 0.95),
        ),
        beats_per_bar=4,
        first_downbeat_frame=7,
    )
    trk_bumped = SourceTrackRef(
        track_id="trk-h1-bump",
        audio_sha256=_sha("h1-bump"),
        original_filename="bump.wav",
        duration_frames=48_000,
        sample_rate_hz=48_000,
        beat_grid=bumped_grid,
    )
    res_bumped = _resample_track_metadata_to_sample_rate(trk_bumped, 44_100)
    assert res_bumped.beat_grid is not None
    assert res_bumped.beat_grid.sample_rate_hz == 44_100
    assert res_bumped.beat_grid.first_downbeat_frame == 7
    assert res_bumped.beat_grid.beats[1].sample_frame == 7

    # H1-b: _resample_track_metadata_to_sample_rate preserves BeatGrid when beats=()
    empty_grid = BeatGrid(
        sample_rate_hz=48_000,
        total_frames=48_000,
        nominal_bpm=126.0,
        beats=(),
        beats_per_bar=4,
        first_downbeat_frame=1000,
    )
    trk_empty_bg = SourceTrackRef(
        track_id="trk-h1-empty",
        audio_sha256=_sha("h1-empty"),
        original_filename="empty_bg.wav",
        duration_frames=48_000,
        sample_rate_hz=48_000,
        beat_grid=empty_grid,
    )
    res_empty = _resample_track_metadata_to_sample_rate(trk_empty_bg, 44_100)
    assert res_empty.beat_grid is not None
    assert res_empty.beat_grid.beats == ()
    assert res_empty.beat_grid.sample_rate_hz == 44_100
    assert res_empty.beat_grid.total_frames == res_empty.duration_frames

    # Build a real window to verify H2, H4 (dock), M1, and L5 end-to-end
    sr44 = 44_100
    sr48 = 48_000
    provider = _TmpDirectoryProvider(tmp_path / "pass2_shell")
    layout = provider.resolve()
    layout.data_dir.mkdir(parents=True, exist_ok=True)
    layout.cache_dir.mkdir(parents=True, exist_ok=True)
    layout.config_dir.mkdir(parents=True, exist_ok=True)

    with TrackAnalysisStore(directory_provider=provider) as store:
        model_mgr = ModelManager(directory_provider=provider)
        win = MashupMainWindow(
            manifest=MashupProjectManifest(
                project_id="p-pass2", title="Pass2", sample_rate_hz=sr44
            ),
            store=store,
            model_manager=model_mgr,
            directory_provider=provider,
            device=device,
            adapter=_adapter,
            no_audio=True,
        )
        try:
            # H2-a: predecoded_stereo path shrinks existing track & clamps sibling clips!
            short44_wav = tmp_path / "h2_short44.wav"
            short44_n = sr44 // 2  # 22_050 frames (< 48_000)
            sig44 = np.zeros((short44_n, 2), dtype=np.float32)
            soundfile.write(str(short44_wav), sig44, sr44, subtype="FLOAT")

            trk_h2a = SourceTrackRef(
                track_id="trk-h2a",
                audio_sha256=_sha("h2a"),
                original_filename="h2a.wav",
                duration_frames=sr48,
                sample_rate_hz=sr48,
                source_path=str(short44_wav),
            )
            sibling_h2a = StemClip(
                clip_id="clip-h2a-sib",
                track_id="trk-h2a",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=0,
                source_out_frame=sr48,
                time_map=(WarpAnchor(0, 0), WarpAnchor(sr48, sr48)),
            )
            m_h2a = MashupProjectManifest(
                project_id="p-h2a",
                title="H2 Predecode",
                sample_rate_hz=sr44,
                tracks=(trk_h2a,),
                clips=(sibling_h2a,),
            )
            win.timeline_widget.set_manifest(m_h2a, reset_undo=True, record_undo=False)
            added_h2a = win.add_track_to_timeline(trk_h2a, stem_kind=StemKind.VOCALS)
            assert added_h2a.source_out_frame == short44_n
            cur_trk_h2a = win.timeline_widget.state.track_by_id("trk-h2a")
            cur_sib_h2a = win.timeline_widget.state.clip_by_id("clip-h2a-sib")
            assert cur_trk_h2a is not None
            assert cur_trk_h2a.duration_frames == short44_n
            assert cur_sib_h2a is not None
            assert cur_sib_h2a.source_out_frame == short44_n
            assert cur_sib_h2a.time_map == ()

            # H2-b: post-add disk rehydration path shrinks existing track & clamps sibling clips!
            short48_wav = tmp_path / "h2_short48.wav"
            short48_n = sr48 // 2  # 24_000 frames (< 48_000)
            sig48 = np.zeros((short48_n, 2), dtype=np.float32)
            soundfile.write(str(short48_wav), sig48, sr48, subtype="FLOAT")

            trk_h2b = SourceTrackRef(
                track_id="trk-h2b",
                audio_sha256=_sha("h2b"),
                original_filename="h2b.wav",
                duration_frames=sr48,
                sample_rate_hz=sr48,
                source_path=str(short48_wav),
            )
            sibling_h2b = StemClip(
                clip_id="clip-h2b-sib",
                track_id="trk-h2b",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=0,
                source_out_frame=sr48,
                time_map=(WarpAnchor(0, 0), WarpAnchor(sr48, sr48)),
            )
            m_h2b = MashupProjectManifest(
                project_id="p-h2b",
                title="H2 Rehydrate",
                sample_rate_hz=sr48,
                tracks=(trk_h2b,),
                clips=(sibling_h2b,),
            )
            win.timeline_widget.set_manifest(m_h2b, reset_undo=True, record_undo=False)
            added_h2b = win.add_track_to_timeline(trk_h2b, stem_kind=StemKind.VOCALS)
            assert added_h2b.source_out_frame == short48_n
            cur_trk_h2b = win.timeline_widget.state.track_by_id("trk-h2b")
            cur_sib_h2b = win.timeline_widget.state.clip_by_id("clip-h2b-sib")
            assert cur_trk_h2b is not None
            assert cur_trk_h2b.duration_frames == short48_n
            assert cur_sib_h2b is not None
            assert cur_sib_h2b.source_out_frame == short48_n
            assert cur_sib_h2b.time_map == ()

            # H4 (dock): focusOut on BipolarDbSlider commits open dock undo transaction cleanly!
            def _in_txn() -> bool:
                return win.timeline_widget.controller.undo_stack.in_transaction

            win.timeline_widget.controller.set_selected_clip(added_h2b.clip_id)
            win.timeline_widget.clip_selected.emit(added_h2b.clip_id)
            qt_app.processEvents()
            low_sl = win.transport_dock.low_slider
            pt0 = QtCore.QPointF(40.0, 10.0)
            low_sl.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    pt0,
                    pt0,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.ShiftModifier,
                )
            )
            assert win.transport_dock.has_active_slider_transaction() is True
            assert _in_txn() is True
            low_sl.focusOutEvent(QtGui.QFocusEvent(QtCore.QEvent.Type.FocusOut))
            qt_app.processEvents()
            assert win.transport_dock.has_active_slider_transaction() is False
            assert _in_txn() is False

            # Explicit Escape on dock slider still rolls back without committing!
            undo_before_esc = win.timeline_widget.controller.undo_stack.undo_count
            low_sl.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    pt0,
                    pt0,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.ShiftModifier,
                )
            )
            low_sl.setValue(-40)
            qt_app.processEvents()
            assert win.transport_dock.has_active_slider_transaction() is True
            assert _in_txn() is True
            esc_ev = QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
            QtWidgets.QApplication.sendEvent(low_sl, esc_ev)
            qt_app.processEvents()
            assert win.transport_dock.has_active_slider_transaction() is False
            assert _in_txn() is False
            assert win.timeline_widget.controller.undo_stack.undo_count == undo_before_esc
            cur_h2b_after_esc = win.timeline_widget.state.clip_by_id(added_h2b.clip_id)
            assert cur_h2b_after_esc is not None
            assert cur_h2b_after_esc.isolator.low_gain_db == pytest.approx(0.0)

            # M1: relink_track_audio to a SHORTER WAV shrinks duration_frames, beat_grid & phrases!
            long_n = sr48 * 2  # 96_000
            short_relink_n = sr48 // 2  # 24_000
            grid_long = _make_beat_grid(long_n, bpm=120.0, sr=sr48)
            phrases_long = (
                PhraseSegment(
                    label=PhraseLabel.INTRO,
                    start_seconds=0.0,
                    end_seconds=1.0,
                    start_frame=0,
                    end_frame=sr48,
                    start_bar=0,
                    end_bar=1,
                ),
                PhraseSegment(
                    label=PhraseLabel.CHORUS,
                    start_seconds=1.0,
                    end_seconds=2.0,
                    start_frame=sr48,
                    end_frame=long_n,
                    start_bar=1,
                    end_bar=2,
                ),
            )
            trk_m1 = SourceTrackRef(
                track_id="trk-m1-shrink",
                audio_sha256=_sha("m1-orig"),
                original_filename="long.wav",
                duration_frames=long_n,
                sample_rate_hz=sr48,
                beat_grid=grid_long,
                phrases=phrases_long,
            )
            clip_m1 = StemClip("clip-m1", "trk-m1-shrink", StemKind.FULL_MIX, long_n)
            m_m1 = MashupProjectManifest(
                project_id="p-m1",
                title="Relink Shrink M1",
                sample_rate_hz=sr48,
                tracks=(trk_m1,),
                clips=(clip_m1,),
            )
            win.timeline_widget.set_manifest(m_m1, reset_undo=True, record_undo=False)
            assert win.relink_track_audio("trk-m1-shrink", short48_wav) is True
            relinked = win.timeline_widget.state.track_by_id("trk-m1-shrink")
            relinked_clip = win.timeline_widget.state.clip_by_id("clip-m1")
            assert relinked is not None
            assert relinked.duration_frames == short_relink_n
            assert relinked.beat_grid is not None
            assert relinked.beat_grid.total_frames == short_relink_n
            assert all(b.sample_frame < short_relink_n for b in relinked.beat_grid.beats)
            assert len(relinked.phrases) == 1
            assert relinked.phrases[0].end_frame == short_relink_n
            assert relinked_clip is not None
            assert relinked_clip.source_out_frame == short_relink_n

            # L5: _on_audio_device_selected clears pending loop seek & prefers pending_target
            def _pending_seek() -> tuple[int | None, int | None]:
                return (win._pending_loop_seek_target, win._pending_loop_seek_end)

            win._pending_loop_seek_target = 12_000
            win._pending_loop_seek_end = 48_000
            fake_mixer = SimpleNamespace(
                is_closed=False,
                stats=SimpleNamespace(playhead_frame=49_500),
                stop_audio_stream=lambda: None,
                stop_feeder=lambda: None,
            )
            orig_mixer = win._mixer
            orig_active = win._mixer_stream_active
            try:
                win._mixer = cast("MashupMixer", fake_mixer)
                win._mixer_stream_active = True
                win._selected_audio_device_index = 0
                win._on_audio_device_selected(1)
                assert _pending_seek() == (None, None)
                assert win._playback_anchor_frame == 12_000
            finally:
                win._mixer = orig_mixer
                win._mixer_stream_active = orig_active
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()


def test_pass3_high1_high2_medium1_shell_mid_drag_commits_and_slider_clip_switch(
    qt_app: QtWidgets.QApplication,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    tmp_path: Path,
) -> None:
    """Pass-3 HIGH-1, HIGH-2, MEDIUM-1: Mid-drag edits, non-Shift Escape, & Shift clip switch."""
    from mashup_studio.gui_widgets import BipolarDbSlider
    from mashup_studio.timeline_state import TimelineInteractionMode

    adapter, device = wgpu_device
    sr = DEFAULT_SAMPLE_RATE_HZ
    frames = sr * 4
    provider = _TmpDirectoryProvider(tmp_path / "pass3_shell")
    layout = provider.resolve()
    layout.data_dir.mkdir(parents=True, exist_ok=True)
    layout.cache_dir.mkdir(parents=True, exist_ok=True)
    layout.config_dir.mkdir(parents=True, exist_ok=True)

    trk_a = SourceTrackRef(
        track_id="trk-p3-a",
        audio_sha256=_sha("p3-a"),
        original_filename="clip_a.wav",
        duration_frames=frames,
        sample_rate_hz=sr,
    )
    trk_b = SourceTrackRef(
        track_id="trk-p3-b",
        audio_sha256=_sha("p3-b"),
        original_filename="clip_b.wav",
        duration_frames=frames,
        sample_rate_hz=sr,
    )
    clip_a = StemClip(
        clip_id="clip-p3-a",
        track_id="trk-p3-a",
        stem_kind=StemKind.FULL_MIX,
        source_out_frame=frames,
        isolator=IsolatorSettings(low_gain_db=-6.0),
    )
    clip_b = StemClip(
        clip_id="clip-p3-b",
        track_id="trk-p3-b",
        stem_kind=StemKind.VOCALS,
        source_out_frame=frames,
        isolator=IsolatorSettings(low_gain_db=3.0),
    )
    manifest = MashupProjectManifest(
        project_id="proj-p3",
        title="Pass3 Shell",
        sample_rate_hz=sr,
        master_bpm=124.0,
        tracks=(trk_a, trk_b),
        clips=(clip_a, clip_b),
    )

    with TrackAnalysisStore(directory_provider=provider) as store:
        model_mgr = ModelManager(directory_provider=provider)
        win = MashupMainWindow(
            manifest=manifest,
            store=store,
            model_manager=model_mgr,
            directory_provider=provider,
            device=device,
            adapter=adapter,
            no_audio=True,
        )
        win.resize(1280, 760)
        win.show()
        qt_app.processEvents()
        try:
            tw = win.timeline_widget
            td = win.transport_dock
            low_sl = td.low_slider
            assert isinstance(low_sl, BipolarDbSlider)

            def _mode() -> TimelineInteractionMode:
                return tw.state.interaction_mode

            def _owns_txn() -> bool:
                return tw._drag_owns_transaction

            def _fine_anchor() -> float | None:
                return low_sl._fine_anchor_x

            # 1. HIGH-1: _commit_manifest_edit & _apply_separated_stems_to_track mid-drag
            tl_layout = tw.state.compute_layout()
            vp = tw.state.viewport
            lane0 = tl_layout.lanes[0]
            drag_pt = QtCore.QPointF(
                vp.frame_to_x(float(frames // 2)),
                lane0.y + lane0.height * 0.5,
            )
            tw.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    drag_pt,
                    drag_pt,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            assert _mode() is TimelineInteractionMode.DRAGGING_CLIP
            assert _owns_txn() is True
            assert tw.controller.undo_stack.in_transaction is True

            win._commit_manifest_edit(
                replace(win.manifest, master_bpm=130.0),
                "Set master BPM (130.0)",
            )
            assert _mode() is TimelineInteractionMode.IDLE
            assert tw._active_drag_button is None
            assert _owns_txn() is False
            assert tw.controller.undo_stack.can_undo is True
            assert tw.controller.undo_stack.undo_description == "Set master BPM (130.0)"

            # Start another clip drag and apply separated stems mid-drag
            tw.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    drag_pt,
                    drag_pt,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            assert _mode() is TimelineInteractionMode.DRAGGING_CLIP
            stems_payload = {
                StemKind.VOCALS: np.zeros((frames, 2), dtype=np.float32),
                StemKind.INSTRUMENTAL: np.zeros((frames, 2), dtype=np.float32),
            }
            created = win._apply_separated_stems_to_track("trk-p3-a", stems_payload, "test-sep")
            assert len(created) == 2
            assert _mode() is TimelineInteractionMode.IDLE
            assert tw._active_drag_button is None
            assert _owns_txn() is False
            assert tw.controller.undo_stack.can_undo is True
            assert (tw.controller.undo_stack.undo_description or "").startswith("Separate stems")
            assert tw.undo() is True
            assert tw.state.clip_by_id("clip-p3-a") is not None

            # 2. HIGH-2: Non-Shift handle drag + Escape in TransportIsolatorDock prevents
            #    subsequent mouseMoveEvent from moving slider or recording spurious undo edits
            tw.controller.set_selected_clip("clip-p3-b")
            tw.clip_selected.emit("clip-p3-b")
            qt_app.processEvents()
            assert low_sl.value() == 30  # +3.0 dB

            opt = QtWidgets.QStyleOptionSlider()
            low_sl.initStyleOption(opt)
            hrect = low_sl.style().subControlRect(
                QtWidgets.QStyle.ComplexControl.CC_Slider,
                opt,
                QtWidgets.QStyle.SubControl.SC_SliderHandle,
                low_sl,
            )
            hpt = QtCore.QPointF(hrect.center())
            undo_before_esc = tw.controller.undo_stack.undo_count
            low_sl.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    hpt,
                    hpt,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            assert low_sl.isSliderDown() is True
            assert td.has_active_slider_transaction() is True
            move_pt = QtCore.QPointF(hpt.x() - 35.0, hpt.y())
            low_sl.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove,
                    move_pt,
                    move_pt,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            qt_app.processEvents()
            c_b_mid = tw.state.clip_by_id("clip-p3-b")
            assert c_b_mid is not None
            assert c_b_mid.isolator.low_gain_db != pytest.approx(3.0)

            esc_ev = QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
            QtWidgets.QApplication.sendEvent(low_sl, esc_ev)
            qt_app.processEvents()
            assert low_sl.isSliderDown() is False
            assert td.has_active_slider_transaction() is False
            assert tw.controller.undo_stack.undo_count == undo_before_esc
            c_b_reverted = tw.state.clip_by_id("clip-p3-b")
            assert c_b_reverted is not None
            assert c_b_reverted.isolator.low_gain_db == pytest.approx(3.0)

            # Subsequent mouseMoveEvent with LeftButton held must NOT move slider or record undo!
            stale_pt = QtCore.QPointF(hpt.x() - 50.0, hpt.y())
            low_sl.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove,
                    stale_pt,
                    stale_pt,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            qt_app.processEvents()
            c_b_after_stale = tw.state.clip_by_id("clip-p3-b")
            assert c_b_after_stale is not None
            assert c_b_after_stale.isolator.low_gain_db == pytest.approx(3.0)
            assert tw.controller.undo_stack.undo_count == undo_before_esc

            # 3. MEDIUM-1: Switching selected clip mid-Shift-drag cancels fine-drag cleanly
            #    without jumping clip_B to clip_A's value!
            tw.controller.set_selected_clip("clip-p3-a")
            tw.clip_selected.emit("clip-p3-a")
            qt_app.processEvents()
            assert low_sl.value() == -60  # -6.0 dB

            shift_pt0 = QtCore.QPointF(40.0, 10.0)
            low_sl.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    shift_pt0,
                    shift_pt0,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.ShiftModifier,
                )
            )
            assert low_sl.isSliderDown() is True
            assert _fine_anchor() is not None
            shift_pt1 = QtCore.QPointF(60.0, 10.0)
            low_sl.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove,
                    shift_pt1,
                    shift_pt1,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.ShiftModifier,
                )
            )
            qt_app.processEvents()
            c_a_dragged = tw.state.clip_by_id("clip-p3-a")
            assert c_a_dragged is not None
            assert c_a_dragged.isolator.low_gain_db == pytest.approx(-5.0)

            # Switch to clip_B mid-Shift-drag (no mouseReleaseEvent!)
            tw.controller.set_selected_clip("clip-p3-b")
            tw.clip_selected.emit("clip-p3-b")
            qt_app.processEvents()
            assert low_sl.isSliderDown() is False
            assert _fine_anchor() is None
            assert low_sl.value() == 30  # +3.0 dB (clip_B's own value)

            # Continued Shift mouseMoveEvent must NOT jump clip_B toward clip_A's anchor (-6.0 dB)!
            shift_pt2 = QtCore.QPointF(70.0, 10.0)
            low_sl.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove,
                    shift_pt2,
                    shift_pt2,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.ShiftModifier,
                )
            )
            qt_app.processEvents()
            c_b_final = tw.state.clip_by_id("clip-p3-b")
            assert c_b_final is not None
            assert c_b_final.isolator.low_gain_db == pytest.approx(3.0)
            assert low_sl.value() == 30
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()


def test_one_click_recommended_pack_download_in_model_manager_and_separation_dialog(
    qt_app: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    """Verify 1-click Track-B Recommended Pack download works in both dialogs cleanly."""
    from mashup_studio.model_manager import RECOMMENDED_PACK_MODEL_IDS

    models_dir = tmp_path / "models"
    mm = ModelManager(models_dir=models_dir)
    # Override recommended pack entries with tiny local payloads matching SHA-256
    payloads: dict[str, bytes] = {}
    for mid in RECOMMENDED_PACK_MODEL_IDS:
        orig = mm.get_entry(mid)
        raw = f"verified-pack-payload-{mid}".encode()
        payloads[mid] = raw
        mm.register_model(
            ModelCatalogEntry(
                checkpoint=ModelCheckpointRef(
                    model_id=orig.model_id,
                    filename=orig.filename,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    code_license=orig.checkpoint.code_license,
                    weights_tier=orig.weights_tier,
                    attribution=orig.attribution,
                ),
                display_name=orig.display_name,
                family=orig.family,
                task=orig.task,
                output_stems=orig.output_stems,
                download_url=orig.download_url,
                compliance_note=orig.compliance_note,
                license_notice=orig.license_notice,
                approx_size_mb=orig.approx_size_mb,
                inference_profile=orig.inference_profile,
            ),
            overwrite=True,
        )

    def _fake_dl(entry: ModelCatalogEntry, dst: Path) -> None:
        dst.write_bytes(payloads[entry.model_id])

    # 1. StemSeparationDialog one-click pack install unlocks Separate Stems with SCNet first
    sr = 48_000
    trk = SourceTrackRef(
        track_id="trk-pack-test",
        audio_sha256="a" * 64,
        original_filename="Club_Mix_128.wav",
        duration_frames=sr,
        sample_rate_hz=sr,
    )
    audio = np.zeros((sr, 2), dtype=np.float32)
    sdlg = StemSeparationDialog(trk, audio, mm)
    try:
        assert sdlg.separate_button.isEnabled() is False
        assert sdlg.download_best_models_button.isEnabled() is True
        assert sdlg.start_download_recommended_pack_async(downloader=_fake_dl) is True
        deadline = time.monotonic() + 5.0
        while sdlg.is_running and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.01)
        qt_app.processEvents()
        assert sdlg.separate_button.isEnabled() is True
        selected = sdlg.selected_entry()
        assert selected is not None
        assert selected.model_id == "scnet-4stem-onnx"
    finally:
        sdlg.close()
        sdlg.deleteLater()
        qt_app.processEvents()

    # 2. Recommended Pack verifies SHA-256 and auto-heals a corrupted checkpoint!
    corrupt_target = models_dir / mm.get_entry(RECOMMENDED_PACK_MODEL_IDS[0]).filename
    corrupt_target.write_bytes(b"corrupted-tampered-checkpoint-bytes")
    dl_calls: list[str] = []

    def _tracking_dl(entry: ModelCatalogEntry, dst: Path) -> None:
        dl_calls.append(entry.model_id)
        dst.write_bytes(payloads[entry.model_id])

    mdlg = ModelManagerDialog(mm, downloader=_tracking_dl)
    try:
        done_events: list[tuple[bool, str]] = []
        mdlg.download_finished.connect(lambda ok, mid: done_events.append((ok, mid)))
        assert mdlg.download_recommended_pack_button.isEnabled() is True
        assert mdlg.start_download_recommended_pack_async() is True
        deadline = time.monotonic() + 5.0
        while mdlg.is_downloading and time.monotonic() < deadline:
            qt_app.processEvents()
            time.sleep(0.01)
        qt_app.processEvents()
        assert done_events == [(True, "__recommended_pack__")]
        # Only the corrupted model was re-downloaded; the other 4 valid models were cache hits!
        assert dl_calls == [RECOMMENDED_PACK_MODEL_IDS[0]]
        assert mm.verify_installed(RECOMMENDED_PACK_MODEL_IDS[0]).is_file()
        assert (
            mdlg.catalog_model.status_for_model(RECOMMENDED_PACK_MODEL_IDS[0])
            is ModelStatusKind.VERIFIED_OK
        )
        assert "Ready (5/5)" in mdlg.download_recommended_pack_button.text()
        assert mdlg.download_recommended_pack_button.objectName() == "ReadyPackButton"
    finally:
        mdlg.close()
        mdlg.deleteLater()
        qt_app.processEvents()


def test_goal1_premier_ux_direct_manipulation_interactive_eq_and_dialogs(
    qt_app: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    """Verify Goal 1 premier UX upgrades end-to-end across widgets, timeline, & dialogs."""
    from mashup_studio.gui_models import ModelCatalogTableModel
    from mashup_studio.model_manager import RECOMMENDED_PACK_MODEL_IDS

    provider = _TmpDirectoryProvider(tmp_path / "goal1_ux")
    win = MashupMainWindow(directory_provider=provider, no_audio=True)
    try:
        win.resize(1440, 900)
        win.show()
        qt_app.processEvents()

        # 1. Empty workspace shows guided workflow & live readiness telemetry pills
        assert win.timeline_workspace.empty_state_overlay.isVisible() is True
        assert "0 AI Models" in win._telemetry_models_btn.text()
        assert "Headless" in win._telemetry_audio_btn.text()

        # 2. Load demo showcase: live Active Phrase Pill updates across Intro -> Verse -> Drop
        win.load_demo_showcase(tmp_path / "demo_mm")
        qt_app.processEvents()
        win.set_playhead_frame(48_000 * 1)
        qt_app.processEvents()
        assert win.timeline_workspace.active_phrase_pill.text() == "INTRO"
        win.set_playhead_frame(48_000 * 10)
        qt_app.processEvents()
        assert win.timeline_workspace.active_phrase_pill.text() == "VERSE"

        # 3. Direct-manipulation WebGPU [M] / [S] lane header buttons toggle clip mix + undo
        layout = win.timeline_widget.state.compute_layout()
        drums_lane = next(
            (
                ln
                for ln in layout.lanes
                if not ln.is_track_header and ln.stem_kind is StemKind.DRUMS
            ),
            None,
        )
        assert drums_lane is not None
        mix_rects = layout.lane_mix_button_rects(drums_lane)
        assert mix_rects is not None
        m_rect, s_rect = mix_rects
        assert s_rect.right < 118.0  # Strictly inside dark right margin scissor invariant
        m_center = QtCore.QPointF(m_rect.x + 0.5 * m_rect.width, m_rect.y + 0.5 * m_rect.height)
        win.timeline_widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                m_center,
                m_center,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()
        drums_clip_id = drums_lane.layers[0].clip.clip_id
        drums_after = win.timeline_widget.state.clip_by_id(drums_clip_id)
        assert drums_after is not None
        assert drums_after.muted is True
        win.timeline_widget.undo()
        qt_app.processEvents()
        drums_undone = win.timeline_widget.state.clip_by_id(drums_clip_id)
        assert drums_undone is not None
        assert drums_undone.muted is False

        # 4. FabFilter-style interactive EQ curve node drag + right-click kill + DJ EQ presets
        win.timeline_widget.controller.set_selected_clip("clip-vox-lead")
        win.timeline_widget.clip_selected.emit("clip-vox-lead")
        qt_app.processEvents()
        curve = win.transport_dock.isolator_curve
        curve.resize(200, 120)
        plot = curve._plot_rect()
        high_spec = next(spec for spec in curve._band_node_specs(plot) if spec[0] == "high")
        high_pt = high_spec[6]
        assert curve.hit_test_band_node(high_pt) == "high"
        # Drag High node up -> boosts High gain & updates slider + manifest
        curve.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                high_pt,
                high_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        up_pt = QtCore.QPointF(high_pt.x(), high_pt.y() - 18.0)
        curve.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                up_pt,
                up_pt,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        curve.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                up_pt,
                up_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()
        vox_boosted = win.timeline_widget.state.clip_by_id("clip-vox-lead")
        assert vox_boosted is not None
        assert vox_boosted.isolator.high_gain_db > 1.0
        # Right-click High node -> toggles HIGH KILL
        plot2 = curve._plot_rect()
        high_pt2 = next(spec for spec in curve._band_node_specs(plot2) if spec[0] == "high")[6]
        curve.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                high_pt2,
                high_pt2,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()
        vox_killed = win.timeline_widget.state.clip_by_id("clip-vox-lead")
        assert vox_killed is not None
        assert vox_killed.isolator.high_kill is True
        # One-click DJ EQ preset "vocal_air" sets +3.0 dB high & clears kill
        assert win.apply_eq_preset("vocal_air") is True
        vox_air = win.timeline_widget.state.clip_by_id("clip-vox-lead")
        assert vox_air is not None
        assert vox_air.isolator.high_kill is False
        assert vox_air.isolator.high_gain_db == pytest.approx(3.0, abs=1e-4)

        # 5. CueMarkersDialog renders Title Case kinds, auto-selects row 0, and jumps playhead
        cues_dlg = win.create_cue_markers_dialog()
        try:
            assert cues_dlg.table.rowCount() >= 3
            assert cues_dlg.table.currentRow() == 0
            kind_cell = cues_dlg.table.item(0, 2)
            assert kind_cell is not None
            assert kind_cell.text() == "Vocal In"
            cues_dlg.table.selectRow(2)  # Drop @ beat 48
            cues_dlg._jump_to_selected_cue()
            qt_app.processEvents()
            assert win.timeline_widget.state.playhead_frame > 48_000 * 15
        finally:
            cues_dlg.close()
            cues_dlg.deleteLater()

        # 6. Searchable Shortcuts Dialog filters cards cleanly
        sc_dlg = win.create_shortcuts_dialog()
        try:
            sc_dlg.search_edit.setText("Camelot")
            qt_app.processEvents()
            assert "1 matching" in sc_dlg._match_lbl.text()
            sc_dlg.search_edit.clear()
            qt_app.processEvents()
            assert "26 shortcuts" in sc_dlg._match_lbl.text()
        finally:
            sc_dlg.close()
            sc_dlg.deleteLater()

        # 7. ExportMashupDialog live summary reflects mastering & Rekordbox XML toggles
        exp_dlg = win.create_export_dialog()
        try:
            assert "WAV 24-bit" in exp_dlg._export_summary_label.text()
            assert "-14.0 LUFS" in exp_dlg._export_summary_label.text()
            exp_dlg.rekordbox_xml_check.setChecked(True)
            qt_app.processEvents()
            assert "Rekordbox XML" in exp_dlg._export_summary_label.text()
        finally:
            exp_dlg.close()
            exp_dlg.deleteLater()

        # 8. Verified SHA-256 receipt persistence + tamper invalidation in ModelManager
        mm = ModelManager(layout=provider.resolve())
        first_mid = RECOMMENDED_PACK_MODEL_IDS[0]
        ent = mm.get_entry(first_mid)
        payload = b"goal1-verified-onnx-receipt-payload"
        patched_sha = hashlib.sha256(payload).hexdigest()
        mm.register_model(
            replace(ent, checkpoint=replace(ent.checkpoint, sha256=patched_sha)),
            overwrite=True,
        )
        src_onnx = tmp_path / "receipt_test.onnx"
        src_onnx.write_bytes(payload)
        mm.install_from_file(first_mid, src_onnx)
        assert mm.has_valid_verification_receipt(first_mid) is True
        # Fresh ModelManager + ModelCatalogTableModel immediately shows VERIFIED_OK via receipt
        mm_reloaded = ModelManager(layout=provider.resolve())
        mm_reloaded.register_model(
            replace(ent, checkpoint=replace(ent.checkpoint, sha256=patched_sha)),
            overwrite=True,
        )
        cat_reloaded = ModelCatalogTableModel(mm_reloaded)
        assert cat_reloaded.status_for_model(first_mid) is ModelStatusKind.VERIFIED_OK
        # Modifying file on disk immediately invalidates receipt -> INSTALLED_UNVERIFIED
        (mm_reloaded.models_dir / ent.filename).write_bytes(payload + b"-tampered")
        assert mm_reloaded.has_valid_verification_receipt(first_mid) is False
        cat_reloaded.refresh_from_manager()
        assert cat_reloaded.status_for_model(first_mid) is ModelStatusKind.INSTALLED_UNVERIFIED
    finally:
        win.dispose()
        win.close()
        qt_app.processEvents()


def test_goal2_slice_c_shell_regressions_all_fixes(
    qt_app: QtWidgets.QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Goal 2 Slice C shell fixes (#1, #2, #3, #4, #9, #10, #11, #12, #13, #16)."""
    from mashup_studio.contracts import CueMarker, MasteringPreset
    from mashup_studio.gui_main import CueMarkersDialog
    from mashup_studio.model_manager import RECOMMENDED_PACK_MODEL_IDS, ModelManager

    provider = _TmpDirectoryProvider(tmp_path / "goal2_slice_c")
    win = MashupMainWindow(directory_provider=provider, no_audio=True)
    try:
        win.resize(1440, 900)
        win.show()
        qt_app.processEvents()
        win.load_demo_showcase(tmp_path / "demo_slice_c")
        qt_app.processEvents()

        # ---- #13: set_active_phrase(None) resets active_phrase_pill text to "—" ----
        win.timeline_workspace.set_active_phrase(PhraseLabel.DROP)
        assert win.timeline_workspace.active_phrase_pill.text() == "DROP"
        win.timeline_workspace.set_active_phrase(None)
        assert win.timeline_workspace.active_phrase_pill.text() == "—"
        assert win.timeline_workspace.active_phrase_pill.isVisible() is False

        # ---- #16: Mute/Solo from TransportIsolatorDock immediately syncs minimap ----
        win.timeline_widget.controller.set_selected_clip("clip-vox-lead")
        win.timeline_widget.clip_selected.emit("clip-vox-lead")
        qt_app.processEvents()
        win.transport_dock.mute_button.setChecked(True)
        qt_app.processEvents()
        mm_manifest = win.timeline_workspace.minimap_bar._manifest
        assert mm_manifest is not None
        mm_vox = next(c for c in mm_manifest.clips if c.clip_id == "clip-vox-lead")
        assert mm_vox.muted is True
        win.transport_dock.mute_button.setChecked(False)
        qt_app.processEvents()

        # ---- #3 end-to-end: Escape during EQ curve drag cancels transaction & restores Kill ----
        # First set low_gain_db=-2.0 and low_kill=True on clip-vox-lead
        win.timeline_widget.set_clip_isolator(
            "clip-vox-lead",
            IsolatorSettings(low_gain_db=-2.0, low_kill=True),
            record_undo=False,
        )
        win.timeline_widget.clip_selected.emit("clip-vox-lead")
        qt_app.processEvents()
        undo_before = win.timeline_widget.controller.undo_stack.undo_count
        curve = win.transport_dock.isolator_curve
        curve.resize(200, 120)
        low_pt = next(s[6] for s in curve._band_node_specs(curve._plot_rect()) if s[0] == "low")
        curve.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                low_pt,
                low_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        up_pt = QtCore.QPointF(low_pt.x(), low_pt.y() - 22.0)
        curve.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                up_pt,
                up_pt,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()

        def _in_txn() -> bool:
            return win.timeline_widget.controller.undo_stack.in_transaction

        def _curve_band() -> str | None:
            return curve.active_drag_band

        assert _in_txn() is True
        vox_mid = win.timeline_widget.state.clip_by_id("clip-vox-lead")
        assert vox_mid is not None
        assert vox_mid.isolator.low_kill is False

        # Send Escape via Qt event system so TransportIsolatorDock.eventFilter handles it
        esc_ev = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Escape,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(curve, esc_ev)
        qt_app.processEvents()
        assert _in_txn() is False
        assert win.timeline_widget.controller.undo_stack.undo_count == undo_before
        assert _curve_band() is None
        vox_restored = win.timeline_widget.state.clip_by_id("clip-vox-lead")
        assert vox_restored is not None
        assert vox_restored.isolator.low_kill is True
        assert vox_restored.isolator.low_gain_db == pytest.approx(-2.0, abs=1e-4)

        # ---- #2: Switching selected clip mid-drag on EQ curve clears _drag_band safely ----
        all_clip_ids = [c.clip_id for c in win.timeline_widget.manifest.clips]
        other_cid = next(cid for cid in all_clip_ids if cid != "clip-vox-lead")
        other_before = win.timeline_widget.state.clip_by_id(other_cid)
        assert other_before is not None
        other_orig_iso = other_before.isolator

        low_pt2 = next(s[6] for s in curve._band_node_specs(curve._plot_rect()) if s[0] == "low")
        curve.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                low_pt2,
                low_pt2,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _curve_band() == "low"
        # Switch selected clip mid-drag!
        win.timeline_widget.controller.set_selected_clip(other_cid)
        win.timeline_widget.clip_selected.emit(other_cid)
        qt_app.processEvents()
        assert _curve_band() is None
        assert _in_txn() is False
        # Stray mouseMoveEvent on curve must NOT mutate the newly selected clip
        curve.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(low_pt2.x(), low_pt2.y() - 30.0),
                QtCore.QPointF(low_pt2.x(), low_pt2.y() - 30.0),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()
        other_after = win.timeline_widget.state.clip_by_id(other_cid)
        assert other_after is not None
        assert other_after.isolator == other_orig_iso

        # ---- #1 end-to-end: Hiding EQ curve (resize < 1060px) mid-drag closes transaction ----
        win.timeline_widget.controller.set_selected_clip("clip-vox-lead")
        win.timeline_widget.clip_selected.emit("clip-vox-lead")
        qt_app.processEvents()
        curve.show()
        qt_app.processEvents()
        low_pt3 = next(s[6] for s in curve._band_node_specs(curve._plot_rect()) if s[0] == "low")
        curve.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                low_pt3,
                low_pt3,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _in_txn() is True
        win.transport_dock.resize(980, win.transport_dock.height())
        qt_app.processEvents()
        assert _curve_band() is None
        assert _in_txn() is False
        win.transport_dock.resize(1440, win.transport_dock.height())
        qt_app.processEvents()

        # ---- #4 end-to-end: COLLAPSED multi-stem lane [M]/[S] toggles ALL clips atomically ----
        # Find a track with >1 clips in demo showcase and collapse it
        track_clip_counts: dict[str, list[str]] = {}
        for clip in win.timeline_widget.manifest.clips:
            track_clip_counts.setdefault(clip.track_id, []).append(clip.clip_id)
        multi_tid, multi_cids = next(
            (tid, cids) for tid, cids in track_clip_counts.items() if len(cids) >= 2
        )
        win.timeline_widget.set_track_lane_mode(multi_tid, LaneDisplayMode.COLLAPSED)
        qt_app.processEvents()
        layout = win.timeline_widget.state.compute_layout()
        multi_lane = next(
            ln for ln in layout.lanes if (not ln.is_track_header) and ln.track_id == multi_tid
        )
        m_rect, s_rect = layout.lane_mix_button_rects(multi_lane) or (None, None)
        assert m_rect is not None
        assert s_rect is not None
        # Partially mute only first clip; clicking [M] must mute ALL clips in one undo step
        win.timeline_widget.set_clip_mix_state(multi_cids[0], muted=True, record_undo=False)
        undo_depth_m = win.timeline_widget.controller.undo_stack.undo_count
        m_center = QtCore.QPointF(m_rect.x + 6.0, m_rect.y + 6.0)
        win.timeline_widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                m_center,
                m_center,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()
        assert all(
            (c := win.timeline_widget.state.clip_by_id(cid)) is not None and c.muted
            for cid in multi_cids
        )
        assert win.timeline_widget.controller.undo_stack.undo_count == undo_depth_m + 1
        # Clicking [M] again when all are muted -> unmutes ALL clips in one undo step
        win.timeline_widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                m_center,
                m_center,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()
        assert all(
            (c := win.timeline_widget.state.clip_by_id(cid)) is not None and (not c.muted)
            for cid in multi_cids
        )
        # Single undo restores all-muted state atomically!
        win.timeline_widget.undo()
        qt_app.processEvents()
        assert all(
            (c := win.timeline_widget.state.clip_by_id(cid)) is not None and c.muted
            for cid in multi_cids
        )
        # Now test [S]: solo all -> unsolo all when any soloed
        s_center = QtCore.QPointF(s_rect.x + 6.0, s_rect.y + 6.0)
        win.timeline_widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                s_center,
                s_center,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()
        assert all(
            (c := win.timeline_widget.state.clip_by_id(cid)) is not None and c.solo
            for cid in multi_cids
        )
        # Unsolo all except one; clicking [S] must unsolo all (since any(solo) is True)
        win.timeline_widget.set_clip_mix_state(multi_cids[0], solo=False, record_undo=False)
        win.timeline_widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                s_center,
                s_center,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        qt_app.processEvents()
        assert all(
            (c := win.timeline_widget.state.clip_by_id(cid)) is not None and (not c.solo)
            for cid in multi_cids
        )

        # ---- #11: ExportMashupDialog._on_target_lufs_edited updates summary under CUSTOM ----
        exp_dlg = win.create_export_dialog()
        try:
            exp_dlg.set_selected_mastering_preset(MasteringPreset.CUSTOM)
            exp_dlg.target_lufs_spin.setValue(-11.5)
            qt_app.processEvents()
            assert "-11.5 LUFS" in exp_dlg._export_summary_label.text()
            exp_dlg.target_lufs_spin.setValue(-8.5)
            qt_app.processEvents()
            assert "-8.5 LUFS" in exp_dlg._export_summary_label.text()
        finally:
            exp_dlg.close()
            exp_dlg.deleteLater()

        # ---- #12: CueMarkersDialog keeps selection/form synced on sort, add, & delete ----
        cues = (
            CueMarker("cue-a", "Alpha", 8.0, CueKind.HOT_CUE, "#38BDF8"),
            CueMarker("cue-b", "Beta", 32.0, CueKind.PHRASE, "#F87171"),
        )
        cdlg = CueMarkersDialog(cues, playhead_beats=0.0)
        try:
            assert cdlg.table.currentRow() == 0
            assert cdlg.label_edit.text() == "Alpha"
            assert cdlg._jump_btn.isEnabled() is True
            # Move Alpha past Beta (beat 64.0) -> sort puts Alpha at row 1, selection follows!
            cdlg.beat_spin.setValue(64.0)
            assert cdlg.update_selected_cue_from_inputs() is True
            assert cdlg.table.currentRow() == 1
            assert cdlg.label_edit.text() == "Alpha"
            assert cdlg.beat_spin.value() == pytest.approx(64.0)
            # Add a new cue at beat 16.0 -> sorted to row 0, selected & form synced
            cdlg.label_edit.setText("Gamma")
            cdlg.beat_spin.setValue(16.0)
            assert cdlg.add_cue_from_inputs() is True
            assert cdlg.table.currentRow() == 0
            assert cdlg.label_edit.text() == "Gamma"
            # Delete all cues -> jump button disabled and no valid row
            while cdlg.cue_markers:
                assert cdlg.delete_selected_cue() is True
            assert cdlg.table.currentRow() == -1
            assert cdlg._jump_btn.isEnabled() is False
        finally:
            cdlg.close()
            cdlg.deleteLater()

        # ---- #9 & #10: ModelManagerDialog pack button refresh & custom ONNX receipt reload ----
        mm_dir = tmp_path / "mm_pack_dir"
        mm = ModelManager(models_dir=mm_dir)
        mm_dir.mkdir(parents=True, exist_ok=True)
        # Patch SHA-256 of all recommended pack models so local files verify cleanly
        payloads: dict[str, bytes] = {}
        for idx, mid in enumerate(RECOMMENDED_PACK_MODEL_IDS):
            ent = mm.get_entry(mid)
            data = f"pack-payload-{idx}".encode()
            payloads[mid] = data
            mm.register_model(
                replace(
                    ent,
                    checkpoint=replace(ent.checkpoint, sha256=hashlib.sha256(data).hexdigest()),
                ),
                overwrite=True,
            )
            (mm_dir / ent.filename).write_bytes(data)

        mm_dlg = ModelManagerDialog(mm)
        try:
            total = len(RECOMMENDED_PACK_MODEL_IDS)
            # Installed unverified -> "Verify Recommended Pack (N/N)"
            assert f"Verify Recommended Pack ({total}/{total})" in (
                mm_dlg.download_recommended_pack_button.text()
            )
            # Bulk verify via synchronous verify_all_installed_models -> auto-refreshes to Ready!
            assert mm_dlg.verify_all_installed_models() == total
            assert f"Recommended Pack Ready ({total}/{total})" in (
                mm_dlg.download_recommended_pack_button.text()
            )
            assert mm_dlg.download_recommended_pack_button.objectName() == "ReadyPackButton"

            # #10: start_register_custom_onnx_async calls reload_verified_receipts before refresh
            call_order: list[str] = []
            orig_refresh = mm_dlg.catalog_model.refresh_from_manager

            def _tracked_reload() -> None:
                call_order.append("reload_verified_receipts")

            def _tracked_refresh() -> None:
                call_order.append("refresh_from_manager")
                orig_refresh()

            monkeypatch.setattr(
                mm_dlg.model_manager, "reload_verified_receipts", _tracked_reload, raising=False
            )
            monkeypatch.setattr(mm_dlg.catalog_model, "refresh_from_manager", _tracked_refresh)

            custom_onnx = tmp_path / "custom_trackb_model.onnx"
            custom_onnx.write_bytes(b"custom-onnx-weights-slice-c")
            monkeypatch.setattr(
                QtWidgets.QFileDialog,
                "getOpenFileName",
                lambda *_args, **_kwargs: (str(custom_onnx), "ONNX Model (*.onnx)"),
            )
            done_events: list[tuple[bool, str]] = []
            mm_dlg.download_finished.connect(lambda ok, mid: done_events.append((ok, mid)))
            assert mm_dlg.start_register_custom_onnx_async() is True
            deadline = time.monotonic() + 10.0
            while not done_events and time.monotonic() < deadline:
                qt_app.processEvents()
                time.sleep(0.01)
            assert done_events
            assert done_events[0][0] is True
            assert "reload_verified_receipts" in call_order
            assert "refresh_from_manager" in call_order
            assert call_order.index("reload_verified_receipts") < call_order.index(
                "refresh_from_manager"
            )
        finally:
            mm_dlg.close()
            mm_dlg.deleteLater()
            qt_app.processEvents()
    finally:
        win.dispose()
        win.close()
        qt_app.processEvents()


def test_pass2_slice_c_rehydrate_pack_reconcile_and_new_project(
    qt_app: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    """Verify Pass-2 Slice C fixes #1, #2, and #4 (rehydrate, pack reconciliation, new_project)."""
    import shutil

    from mashup_studio.contracts import StemCacheKey, StemSeparationParams
    from mashup_studio.model_manager import RECOMMENDED_PACK_MODEL_IDS, ModelManager
    from mashup_studio.sep_worker import DiskStemCacheStore

    provider = _TmpDirectoryProvider(tmp_path / "pass2_slice_c")
    win = MashupMainWindow(directory_provider=provider, no_audio=True)
    try:
        win.resize(1440, 900)
        win.show()
        qt_app.processEvents()

        # ---- #1: _rehydrate_manifest_audio binds FULL_MIX mipmap & clip audio when uncached ----
        sr = 48_000
        t = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
        mix_wave = np.stack([0.45 * np.sin(2.0 * np.pi * 220.0 * t)] * 2, axis=1)
        wav_path = tmp_path / "rehydrate_full_mix.wav"
        soundfile.write(str(wav_path), mix_wave, sr, subtype="FLOAT")

        clip = win.import_audio_file_to_timeline(wav_path)
        assert clip is not None
        assert clip.stem_kind is StemKind.FULL_MIX
        proj_path = tmp_path / "rehydrate_full_mix.mashup"
        assert win.save_project(proj_path) is True

        # Wipe cached .msmp mipmaps so open_project must rebuild via _rehydrate_manifest_audio
        mm_dir = provider.resolve().mipmaps_cache_dir
        if mm_dir.is_dir():
            shutil.rmtree(mm_dir)

        assert win.open_project(proj_path) is True
        assert clip.clip_id in win._clip_audio_buffers
        assert (clip.track_id, StemKind.FULL_MIX) in win._bound_mipmaps

        # Cached separated stem clip must retain its stem audio (never overwritten with FULL_MIX)
        trk = win.timeline_widget.state.track_by_id(clip.track_id)
        assert trk is not None
        stem_params = StemSeparationParams(
            model_id="scnet-4stem-onnx",
            model_sha256="b" * 64,
            sample_rate_hz=sr,
        )
        vox_key = StemCacheKey(
            source_audio_sha256=trk.audio_sha256,
            stem_kind=StemKind.VOCALS,
            params=stem_params,
        )
        vox_audio = np.full((sr // 2, 2), 0.125, dtype=np.float32)
        cache_dir = provider.resolve().cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        DiskStemCacheStore(cache_dir=cache_dir).put_stem(vox_key, vox_audio)

        vox_clip = StemClip(
            clip_id="clip-cached-vox",
            track_id=trk.track_id,
            stem_kind=StemKind.VOCALS,
            source_in_frame=0,
            source_out_frame=sr // 2,
            timeline_offset_frames=0,
            stem_cache_key=vox_key,
        )
        evicted_key = StemCacheKey(
            source_audio_sha256=trk.audio_sha256,
            stem_kind=StemKind.DRUMS,
            params=stem_params,
        )
        evicted_clip = StemClip(
            clip_id="clip-evicted-drums",
            track_id=trk.track_id,
            stem_kind=StemKind.DRUMS,
            source_in_frame=0,
            source_out_frame=sr // 2,
            timeline_offset_frames=0,
            stem_cache_key=evicted_key,
        )
        mixed_manifest = replace(
            win.timeline_widget.manifest,
            clips=(clip, vox_clip, evicted_clip),
        )
        win.timeline_widget.set_manifest(mixed_manifest, reset_undo=False, record_undo=False)
        mixed_proj = tmp_path / "rehydrate_mixed.mashup"
        assert win.save_project(mixed_proj) is True
        if mm_dir.is_dir():
            shutil.rmtree(mm_dir)

        assert win.open_project(mixed_proj) is True
        assert clip.clip_id in win._clip_audio_buffers
        assert (trk.track_id, StemKind.FULL_MIX) in win._bound_mipmaps
        assert vox_clip.clip_id in win._clip_audio_buffers
        assert np.allclose(win._clip_audio_buffers[vox_clip.clip_id], 0.125, atol=1e-5)
        assert (trk.track_id, StemKind.VOCALS) in win._bound_mipmaps
        assert evicted_clip.clip_id not in win._clip_audio_buffers
        assert (trk.track_id, StemKind.DRUMS) not in win._track_stem_audio_buffers

        # ---- #4: new_project resets horizontal pan/zoom back to frame 0 via zoom_to_fit ----
        win.timeline_widget.set_viewport_range(500_000.0, 520_000.0)
        assert win.timeline_widget.state.viewport.start_frame > 100_000.0
        old_fpp = win.timeline_widget.state.viewport.frames_per_pixel
        win.new_project()
        qt_app.processEvents()
        assert win.timeline_widget.state.viewport.start_frame == pytest.approx(0.0)
        assert win.timeline_widget.state.viewport.frames_per_pixel > old_fpp

        # ---- #2: Pack button gating & start_download_recommended_pack_async reconciliation ----
        models_dir = tmp_path / "pack_reconcile_models"
        models_dir.mkdir(parents=True, exist_ok=True)
        mm = ModelManager(models_dir=models_dir)
        payloads: dict[str, bytes] = {}
        for idx, mid in enumerate(RECOMMENDED_PACK_MODEL_IDS):
            ent = mm.get_entry(mid)
            raw = f"slice-c-pack-{idx}".encode()
            payloads[mid] = raw
            mm.register_model(
                replace(
                    ent,
                    checkpoint=replace(ent.checkpoint, sha256=hashlib.sha256(raw).hexdigest()),
                ),
                overwrite=True,
            )
            (models_dir / ent.filename).write_bytes(raw)

        dl_mode = {"fail_mode": "io"}

        def _failing_downloader(entry: ModelCatalogEntry, _dst: Path) -> None:
            if dl_mode["fail_mode"] == "runtime":
                raise RuntimeError(f"unexpected crash for {entry.model_id}")
            raise OSError(f"offline network error for {entry.model_id}")

        dlg = ModelManagerDialog(mm, downloader=_failing_downloader)
        try:
            total = len(RECOMMENDED_PACK_MODEL_IDS)
            assert dlg.verify_all_installed_models() == total
            assert dlg.download_recommended_pack_button.objectName() == "ReadyPackButton"

            # Delete file 0 on disk while catalog still says VERIFIED_OK: button must NOT stay Ready
            mid0 = RECOMMENDED_PACK_MODEL_IDS[0]
            ent0 = mm.get_entry(mid0)
            (models_dir / ent0.filename).unlink()
            dlg._refresh_recommended_pack_button()
            assert dlg.download_recommended_pack_button.objectName() != "ReadyPackButton"
            assert dlg.download_recommended_pack_button.text() == "Download Recommended Pack"

            # Restore & verify, then tamper file 0 and fail download (_on_ok failure path)
            (models_dir / ent0.filename).write_bytes(payloads[mid0])
            assert dlg.verify_all_installed_models() == total
            assert dlg.download_recommended_pack_button.objectName() == "ReadyPackButton"
            (models_dir / ent0.filename).write_bytes(b"tampered-bytes-on-disk")

            done_events: list[tuple[bool, str]] = []
            dlg.download_finished.connect(lambda ok, mid: done_events.append((ok, mid)))
            assert dlg.start_download_recommended_pack_async() is True
            deadline = time.monotonic() + 5.0
            while not done_events and time.monotonic() < deadline:
                qt_app.processEvents()
                time.sleep(0.01)
            assert done_events == [(False, "__recommended_pack__")]
            assert dlg.catalog_model.status_for_model(mid0) is ModelStatusKind.CORRUPTED
            for other_mid in RECOMMENDED_PACK_MODEL_IDS[1:]:
                assert dlg.catalog_model.status_for_model(other_mid) is ModelStatusKind.VERIFIED_OK
            assert dlg.download_recommended_pack_button.objectName() != "ReadyPackButton"

            # Restore & verify, then tamper file 1 and crash downloader (_on_err path)
            (models_dir / ent0.filename).write_bytes(payloads[mid0])
            assert dlg.verify_all_installed_models() == total
            mid1 = RECOMMENDED_PACK_MODEL_IDS[1]
            ent1 = mm.get_entry(mid1)
            (models_dir / ent1.filename).write_bytes(b"tampered-for-err-path")
            dl_mode["fail_mode"] = "runtime"
            done_events.clear()
            assert dlg.start_download_recommended_pack_async() is True
            deadline = time.monotonic() + 5.0
            while not done_events and time.monotonic() < deadline:
                qt_app.processEvents()
                time.sleep(0.01)
            assert done_events == [(False, "__recommended_pack__")]
            assert dlg.catalog_model.status_for_model(mid1) is ModelStatusKind.CORRUPTED
            assert dlg.download_recommended_pack_button.objectName() != "ReadyPackButton"
        finally:
            dlg.close()
            dlg.deleteLater()
            qt_app.processEvents()
    finally:
        win.dispose()
        win.close()
        qt_app.processEvents()
