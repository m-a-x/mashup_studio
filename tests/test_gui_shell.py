"""Comprehensive headless-Qt + real-WebGPU tests for Phase 5 Step 3 GUI shell.

Zero mocks replacing PySide6 widgets, Qt models, or WebGPU shaders: tests run
against a real ``QApplication`` (``QT_QPA_PLATFORM=offscreen``), real
``TrackAnalysisStore`` SQLite databases, real ``ModelManager`` SHA-256 verification,
real ``MashupMixer`` C++ DSP state, real ``BesselRgbMipmapBuilder`` pyramids, and
real ``WaveformTimelineWidget`` / ``wgpu`` rendering.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from typing import TYPE_CHECKING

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
    StemClip,
    StemKind,
    VocalShiftTier,
    net_semitone_shift,
    tuning_offset_cents,
)
from mashup_studio.gui_main import (
    AtomicProjectManifestStore,
    MashupMainWindow,
    ModelManagerDialog,
    capture_window_screenshot,
    create_clip_for_track,
    create_demo_showcase_workspace,
    format_playhead_readout,
)
from mashup_studio.gui_models import (
    TRACK_MIME_TYPE,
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
from mashup_studio.storage import TrackAnalysisRecord, TrackAnalysisStore
from mashup_studio.timeline_state import LaneDisplayMode, compute_eq_rgb_multipliers
from mashup_studio.timeline_wgpu import create_wgpu_device

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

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
        tmp_path: Path,
    ) -> None:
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
