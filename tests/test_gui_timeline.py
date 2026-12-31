"""Phase 5 Step 4 end-to-end verification suite: mipmap DSP, WebGPU WGSL, and PySide6 GUI.

Zero mocks and zero skipped tests: every test executes real 4th-order Bessel RGB mipmap
generation, real ``numpy.memmap`` I/O and ``spawn`` subprocesses, real ``wgpu`` inline
WGSL shader passes, real ``PySide6`` dockable widgets and SQLite-backed virtualized
models, real ``ModelManager`` SHA-256 checks, real ``MashupMixer`` DSP state, and real
``pixi run app`` OS subprocesses.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import soundfile as sf
from PySide6 import QtCore, QtGui, QtWidgets

from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.contracts import (
    DEFAULT_SAMPLE_RATE_HZ,
    DEFAULT_VOCAL_HPF_HZ,
    EXCLUDED_COPYLEFT_PACKAGES,
    EXCLUDED_NONCOMMERCIAL_MODELS,
    MIPMAP_SUMMARY_CHANNELS,
    AppDirectoryLayout,
    BeatGrid,
    BeatMarker,
    BpmRangePreset,
    CacheIntegrityError,
    CamelotKey,
    ContractValidationError,
    DirectoryProvider,
    IsolatorSettings,
    KeyAnalysis,
    KeyCandidate,
    KeyProfile,
    LicenseComplianceError,
    LicenseTrack,
    MashupProjectManifest,
    MipmapBuilder,
    MipmapDType,
    ModelCheckpointRef,
    ModelLicenseTier,
    PhraseLabel,
    PhraseSegment,
    ProjectManifestStore,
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
    create_clip_for_track,
)
from mashup_studio.gui_models import (
    TRACK_MIME_TYPE,
    ModelCatalogRole,
    ModelStatusKind,
    TrackLibraryFilterProxyModel,
    TrackLibraryTableModel,
)
from mashup_studio.mipmap import (
    MIPMAP_CHANNEL_B,
    MIPMAP_CHANNEL_G,
    MIPMAP_CHANNEL_MAX,
    MIPMAP_CHANNEL_MIN,
    MIPMAP_CHANNEL_R,
    MIPMAP_CHANNEL_RMS,
    MIPMAP_PAYLOAD_ALIGNMENT,
    BackgroundMipmapWorker,
    BesselRgbMipmapBuilder,
    MemoryMappedMipmap,
    MipmapCancelledError,
    MipmapJobState,
    MipmapWorkerPool,
    StreamingBesselRgbAccumulator,
)
from mashup_studio.mixer import MashupMixer, write_stem_memmap
from mashup_studio.model_manager import (
    UVR_MANDATORY_CREDIT,
    ModelCatalogEntry,
    ModelManager,
    ModelTask,
)
from mashup_studio.storage import TrackAnalysisStore
from mashup_studio.timeline_state import (
    FOUR_STEM_ORDER,
    LaneDisplayMode,
    MagneticSnapConfig,
    TimelineState,
    TimelineViewport,
)
from mashup_studio.timeline_wgpu import (
    OffscreenTimelineRenderer,
    WaveformTimelineWidget,
    create_wgpu_device,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    import wgpu
    from numpy.typing import NDArray


SR = DEFAULT_SAMPLE_RATE_HZ
REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Shared Real-Qt, Real-WebGPU, & Deterministic Synthetic Helpers (Zero Mocks)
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


@pytest.fixture(scope="module")
def offscreen_renderer(
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
) -> Generator[OffscreenTimelineRenderer]:
    _adapter, device = wgpu_device
    with OffscreenTimelineRenderer(device=device, width=640, height=320) as renderer:
        yield renderer


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _sine_stereo(
    freq_hz: float,
    frames: int,
    *,
    amplitude: float = 0.8,
    sr: int = SR,
) -> NDArray[np.float32]:
    t = np.arange(frames, dtype=np.float64) / float(sr)
    wave = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    return np.ascontiguousarray(np.column_stack([wave, wave]), dtype=np.float32)


def _triband_stereo(
    frames: int,
    *,
    amp_per_band: float = 0.30,
    sr: int = SR,
) -> NDArray[np.float32]:
    """Equal-energy 120 Hz + 1.5 kHz + 8 kHz stereo signal lighting up R, G, and B."""
    t = np.arange(frames, dtype=np.float64) / float(sr)
    wave = (
        amp_per_band * np.sin(2.0 * math.pi * 120.0 * t)
        + amp_per_band * np.sin(2.0 * math.pi * 1_500.0 * t)
        + amp_per_band * np.sin(2.0 * math.pi * 8_000.0 * t)
    ).astype(np.float32)
    return np.ascontiguousarray(np.column_stack([wave, wave]), dtype=np.float32)


def _unpack_levels(
    level_counts: tuple[int, ...],
    payload: bytes,
    dtype: MipmapDType,
) -> list[NDArray[np.float32]]:
    np_dtype = np.dtype("<f4") if dtype is MipmapDType.FLOAT32 else np.dtype("<f2")
    flat = np.frombuffer(payload, dtype=np_dtype).reshape(-1, MIPMAP_SUMMARY_CHANNELS)
    levels: list[NDArray[np.float32]] = []
    pos = 0
    for count in level_counts:
        levels.append(flat[pos : pos + count].astype(np.float32))
        pos += count
    assert pos == flat.shape[0]
    return levels


def _make_beat_grid(
    total_frames: int,
    *,
    bpm: float = 128.0,
    beats_per_bar: int = 4,
    sr: int = SR,
    slip_offset_frames: int = 0,
) -> BeatGrid:
    beat_frames = (60.0 / bpm) * float(sr)
    beats: list[BeatMarker] = []
    idx = 0
    while True:
        frame = round(idx * beat_frames)
        if frame >= total_frames:
            break
        beat_in_bar = (idx % beats_per_bar) + 1
        beats.append(
            BeatMarker(
                time_seconds=frame / float(sr),
                sample_frame=frame,
                beat_in_bar=beat_in_bar,
                bar_index=idx // beats_per_bar,
                is_downbeat=(beat_in_bar == 1),
                confidence=0.96,
            )
        )
        idx += 1
    return BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=tuple(beats),
        beats_per_bar=beats_per_bar,
        first_downbeat_frame=0,
        slip_offset_frames=slip_offset_frames,
        range_preset=BpmRangePreset.BPM_70_140,
    )


def _make_key(camelot_code: str, *, tuning_hz: float = 440.0) -> KeyAnalysis:
    ckey = CamelotKey.parse(camelot_code)
    return KeyAnalysis(
        primary=KeyCandidate(ckey.canonical_tonic, ckey.mode, ckey, 0.92),
        tuning_frequency_hz=tuning_hz,
        detuning_cents=tuning_offset_cents(tuning_hz, 440.0),
        confidence=0.92,
        first_to_second_relative_strength=0.41,
        profile=KeyProfile.EDMA,
    )


def _make_track(
    track_id: str,
    filename: str,
    *,
    bpm: float | None = 128.0,
    camelot: str | None = "8A",
    tuning_hz: float = 440.0,
    duration_frames: int = SR * 16,
    with_phrases: bool = False,
) -> SourceTrackRef:
    grid = _make_beat_grid(duration_frames, bpm=bpm) if bpm is not None else None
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
                end_seconds=duration_frames / float(SR),
                start_frame=db4,
                end_frame=duration_frames,
                start_bar=4,
                end_bar=8,
            ),
        )
    return SourceTrackRef(
        track_id=track_id,
        audio_sha256=_sha(f"{track_id}:{filename}"),
        original_filename=filename,
        duration_frames=duration_frames,
        sample_rate_hz=SR,
        channels=2,
        integrated_lufs=-14.2,
        loudness_range_lu=5.0,
        beat_grid=grid,
        phrases=phrases,
        key_analysis=_make_key(camelot, tuning_hz=tuning_hz) if camelot is not None else None,
    )


def _lane_core_median_rgb(
    rgba: NDArray[np.uint8],
    *,
    lane_x: float,
    lane_y: float,
    lane_w: float,
    lane_h: float,
    x_frac_range: tuple[float, float] = (0.18, 0.82),
    y_core_half_frac: float = 0.14,
) -> tuple[float, float, float]:
    """Sample median (R, G, B) inside the inner RMS core band of a waveform lane."""
    h, w, _ = rgba.shape
    x0 = max(0, min(w - 1, round(lane_x + lane_w * x_frac_range[0])))
    x1 = max(x0 + 1, min(w, round(lane_x + lane_w * x_frac_range[1])))
    cy = lane_y + 0.5 * lane_h
    dy = max(2.0, lane_h * y_core_half_frac)
    y0 = max(0, min(h - 1, round(cy - dy)))
    y1 = max(y0 + 1, min(h, round(cy + dy)))
    patch = rgba[y0:y1, x0:x1, :3]
    return (
        float(np.median(patch[:, :, 0])),
        float(np.median(patch[:, :, 1])),
        float(np.median(patch[:, :, 2])),
    )


def _qimage_to_rgba_array(path: Path) -> NDArray[np.uint8]:
    img = QtGui.QImage(str(path))
    assert not img.isNull(), f"Failed to decode PNG image: {path}"
    rgba_img = img.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    w, h = rgba_img.width(), rgba_img.height()
    bpl = rgba_img.bytesPerLine()
    raw = bytes(rgba_img.constBits())
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, bpl)
    return np.array(rows[:, : w * 4].reshape(h, w, 4), copy=True)


# ===========================================================================
# Part A: Quantitative Mipmap Accuracy & Real Spawn Subprocess Verification
# ===========================================================================


class TestQuantitativeMipmapAccuracyE2E:
    def test_ten_level_4min_48khz_exact_bytes_and_zero_copy_memmap(self, tmp_path: Path) -> None:
        four_min_frames = SR * 240  # 11,520,000 stereo frames (4:00 @ 48 kHz)
        chunk_frames = 65_536
        tile = _triband_stereo(chunk_frames, amp_per_band=0.25)
        digest = _sha("four-min-exact-sizing")

        acc_f32 = StreamingBesselRgbAccumulator(sample_rate_hz=SR)
        acc_f16 = StreamingBesselRgbAccumulator(sample_rate_hz=SR)
        remaining = four_min_frames
        while remaining > 0:
            n = min(chunk_frames, remaining)
            piece = tile if n == chunk_frames else tile[:n]
            acc_f32.feed(piece)
            acc_f16.feed(piece)
            remaining -= n

        f32_path = tmp_path / "four_min_f32.msmp"
        f16_path = tmp_path / "four_min_f16.msmp"
        hdr_f32 = acc_f32.finalize_to_file(
            f32_path,
            source_digest=digest,
            stem_kind=StemKind.FULL_MIX,
            dtype=MipmapDType.FLOAT32,
        )
        hdr_f16 = acc_f16.finalize_to_file(
            f16_path,
            source_digest=digest,
            stem_kind=StemKind.FULL_MIX,
            dtype=MipmapDType.FLOAT16,
        )

        # Exact 10-level power-of-two step progression (64 .. 32,768)
        expected_steps = tuple(64 * (2**i) for i in range(10))
        expected_counts = tuple(math.ceil(four_min_frames / step) for step in expected_steps)
        assert expected_steps == (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
        assert sum(expected_counts) == 359_651

        for hdr, expected_bytes, expected_mib, path, exp_np_dtype in (
            (hdr_f32, 8_631_624, 8.23, f32_path, np.dtype("<f4")),
            (hdr_f16, 4_315_812, 4.12, f16_path, np.dtype("<f2")),
        ):
            assert hdr.total_frames == four_min_frames
            assert len(hdr.levels) == 10
            assert tuple(lv.frames_per_bucket for lv in hdr.levels) == expected_steps
            assert tuple(lv.bucket_count for lv in hdr.levels) == expected_counts
            assert hdr.total_buckets == 359_651
            assert hdr.total_payload_bytes == expected_bytes
            assert (hdr.total_payload_bytes / (1024.0 * 1024.0)) == pytest.approx(
                expected_mib, abs=0.01
            )

            with MemoryMappedMipmap.open(
                path,
                expected_source_digest=digest,
                verify_payload=True,
            ) as mm:
                assert mm.payload_offset % MIPMAP_PAYLOAD_ALIGNMENT == 0
                assert path.stat().st_size == mm.payload_offset + hdr.total_payload_bytes
                assert isinstance(mm.raw_memmap, np.memmap)
                assert mm.raw_memmap.dtype == exp_np_dtype
                assert mm.raw_memmap.flags.writeable is False

                # Zero-copy views share backing memmap memory directly
                lvl0 = mm.level_view(0, copy=False)
                assert lvl0.shape == (expected_counts[0], MIPMAP_SUMMARY_CHANNELS)
                assert np.shares_memory(lvl0, mm.raw_memmap)
                q_slice = mm.query_frame_range(
                    SR * 60,
                    SR * 90,
                    frames_per_pixel=1_024.0,
                    copy=False,
                )
                assert not q_slice.is_empty
                assert np.shares_memory(q_slice.buckets, mm.raw_memmap)
                with q_slice.as_bytes_view() as mv:
                    assert mv.nbytes == q_slice.byte_length
            assert mm.is_closed is True

    def test_transients_partial_tail_rms_bessel_rgb_antiphase_and_pre_norm_aggregation(
        self,
    ) -> None:
        builder = BesselRgbMipmapBuilder()
        digest = _sha("quantitative-dsp")

        # 1. Exact single-sample transient peak preservation through Level 9 (32,768 frames/bucket)
        impulse_audio = np.zeros((100_000, 2), dtype=np.float32)
        pos_idx = 65_777
        neg_idx = 18_432
        impulse_audio[pos_idx, 0] = 0.985
        impulse_audio[neg_idx, 1] = -0.945
        hdr_imp, pay_imp = builder.build_pyramid(
            impulse_audio,
            source_digest=digest,
            stem_kind=StemKind.DRUMS,
            sample_rate_hz=SR,
        )
        lv_imp = _unpack_levels(
            tuple(lv.bucket_count for lv in hdr_imp.levels), pay_imp, hdr_imp.dtype
        )
        for lv_hdr, arr in zip(hdr_imp.levels, lv_imp, strict=True):
            fpb = lv_hdr.frames_per_bucket
            assert arr[pos_idx // fpb, MIPMAP_CHANNEL_MAX] == pytest.approx(0.985, abs=1e-6)
            assert arr[neg_idx // fpb, MIPMAP_CHANNEL_MIN] == pytest.approx(-0.945, abs=1e-6)

        # 2. Exact sample-weighted RMS on partial tail buckets (65 frames & 16,385 frames)
        for base_n in (64, 16_384):
            tail_sig = np.zeros((base_n + 1, 1), dtype=np.float32)
            tail_sig[:base_n, 0] = 0.25
            tail_sig[base_n, 0] = 1.0
            expected_rms = math.sqrt((base_n * (0.25**2) + 1.0**2) / float(base_n + 1))
            hdr_t, pay_t = builder.build_pyramid(
                tail_sig,
                source_digest=digest,
                stem_kind=StemKind.DRUMS,
                sample_rate_hz=SR,
            )
            lv_t = _unpack_levels(tuple(lv.bucket_count for lv in hdr_t.levels), pay_t, hdr_t.dtype)
            # Level 0 (for 65) or Level 8 (for 16,385) holds [full_bucket, 1-sample tail];
            # Level 9 merges both into 1 bucket with exact base_n:1 sample-weighted RMS.
            if base_n == 16_384:
                assert lv_t[8].shape == (2, 6)
                assert lv_t[8][0, MIPMAP_CHANNEL_RMS] == pytest.approx(0.25, abs=1e-6)
                assert lv_t[8][1, MIPMAP_CHANNEL_RMS] == pytest.approx(1.0, abs=1e-6)
            assert lv_t[9].shape == (1, 6)
            assert lv_t[9][0, MIPMAP_CHANNEL_RMS] == pytest.approx(expected_rms, abs=1e-6)

        # 3. 4th-order Bessel 3-band RGB separation (120 Hz -> R, 1.5 kHz -> G, 8 kHz -> B;
        #    600 Hz -> balanced Yellow, 4 kHz -> balanced Cyan)
        def _steady_rgb(freq_hz: float) -> tuple[float, float, float]:
            hdr_f, pay_f = builder.build_pyramid(
                _sine_stereo(freq_hz, SR, amplitude=0.8),
                source_digest=digest,
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=SR,
            )
            lv0 = _unpack_levels(tuple(lv.bucket_count for lv in hdr_f.levels), pay_f, hdr_f.dtype)[
                0
            ]
            tail = lv0[len(lv0) // 2 :]
            return (
                float(np.median(tail[:, MIPMAP_CHANNEL_R])),
                float(np.median(tail[:, MIPMAP_CHANNEL_G])),
                float(np.median(tail[:, MIPMAP_CHANNEL_B])),
            )

        r_lo, g_lo, b_lo = _steady_rgb(120.0)
        assert r_lo == pytest.approx(1.0, abs=1e-5)
        assert g_lo < 0.02
        assert b_lo < 0.005

        r_mid, g_mid, b_mid = _steady_rgb(1_500.0)
        assert g_mid == pytest.approx(1.0, abs=1e-5)
        assert r_mid < 0.15
        assert b_mid < 0.12

        r_hi, g_hi, b_hi = _steady_rgb(8_000.0)
        assert b_hi == pytest.approx(1.0, abs=1e-5)
        assert r_hi < 0.005
        assert g_hi < 0.15

        r_x1, g_x1, b_x1 = _steady_rgb(600.0)
        assert abs(r_x1 - g_x1) < 0.04
        assert b_x1 < 0.02

        r_x2, g_x2, b_x2 = _steady_rgb(4_000.0)
        assert abs(g_x2 - b_x2) < 0.04
        assert r_x2 < 0.02

        # 4. Anti-phase stereo preservation (L = +s, R = -s must NOT cancel!)
        t = np.arange(8_192, dtype=np.float64) / float(SR)
        mono = (0.80 * np.sin(2.0 * math.pi * 1_500.0 * t)).astype(np.float32)
        antiphase = np.ascontiguousarray(np.column_stack([mono, -mono]), dtype=np.float32)
        hdr_ap, pay_ap = builder.build_pyramid(
            antiphase,
            source_digest=digest,
            stem_kind=StemKind.VOCALS,
            sample_rate_hz=SR,
        )
        lv_ap = _unpack_levels(
            tuple(lv.bucket_count for lv in hdr_ap.levels), pay_ap, hdr_ap.dtype
        )[0]
        assert float(np.max(lv_ap[:, MIPMAP_CHANNEL_MAX])) == pytest.approx(0.80, abs=1e-3)
        assert float(np.min(lv_ap[:, MIPMAP_CHANNEL_MIN])) == pytest.approx(-0.80, abs=1e-3)
        assert float(np.median(lv_ap[16:, MIPMAP_CHANNEL_RMS])) == pytest.approx(
            0.80 / math.sqrt(2.0), abs=2e-2
        )
        assert float(np.median(lv_ap[16:, MIPMAP_CHANNEL_G])) == pytest.approx(1.0, abs=1e-5)

        # 5. Multi-level band-energy aggregation BEFORE RGB normalization
        half = 16_384
        combined = np.concatenate(
            [
                _sine_stereo(8_000.0, half, amplitude=0.02),
                _sine_stereo(120.0, half, amplitude=0.90),
            ],
            axis=0,
        )
        hdr_agg, pay_agg = builder.build_pyramid(
            combined,
            source_digest=digest,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=SR,
        )
        lv_agg = _unpack_levels(
            tuple(lv.bucket_count for lv in hdr_agg.levels), pay_agg, hdr_agg.dtype
        )
        assert lv_agg[8][0, MIPMAP_CHANNEL_B] == pytest.approx(1.0, abs=1e-5)
        assert lv_agg[8][1, MIPMAP_CHANNEL_R] == pytest.approx(1.0, abs=1e-5)
        assert lv_agg[9][0, MIPMAP_CHANNEL_R] == pytest.approx(1.0, abs=1e-5)
        assert lv_agg[9][0, MIPMAP_CHANNEL_B] < 0.05

    def test_memmap_corruption_rejection_and_spawn_subprocess_build_and_cancel(
        self, tmp_path: Path
    ) -> None:
        # 1. Build a valid .msmp and verify 5 corruption modes all raise CacheIntegrityError
        builder = BesselRgbMipmapBuilder()
        digest = _sha("corruption-audit")
        audio = _triband_stereo(SR * 2, amp_per_band=0.25)
        good_msmp = tmp_path / "good.msmp"
        builder.build_to_file(
            audio,
            good_msmp,
            source_digest=digest,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=SR,
        )
        raw_good = good_msmp.read_bytes()
        with MemoryMappedMipmap.open(good_msmp, verify_payload=True) as mm_good:
            payload_off = mm_good.payload_offset

        # (a) Magic corruption
        bad_magic = tmp_path / "bad_magic.msmp"
        bad_magic.write_bytes(b"NOPE" + raw_good[4:])
        with pytest.raises(CacheIntegrityError):
            MemoryMappedMipmap.open(bad_magic)

        # (b) Header SHA-256 tamper
        bad_hdr_sha = tmp_path / "bad_hdr_sha.msmp"
        tampered_hdr = bytearray(raw_good)
        tampered_hdr[40] ^= 0xFF
        bad_hdr_sha.write_bytes(bytes(tampered_hdr))
        with pytest.raises(CacheIntegrityError):
            MemoryMappedMipmap.open(bad_hdr_sha)

        # (c) Single-bit payload flip (caught by verify_payload=True AND verify_payload_integrity())
        bad_payload = tmp_path / "bad_payload.msmp"
        tampered_pay = bytearray(raw_good)
        tampered_pay[payload_off + 12] ^= 0x01
        bad_payload.write_bytes(bytes(tampered_pay))
        with pytest.raises(CacheIntegrityError):
            MemoryMappedMipmap.open(bad_payload, verify_payload=True)
        with (
            MemoryMappedMipmap.open(bad_payload, verify_payload=False) as mm_lazy,
            pytest.raises(CacheIntegrityError),
        ):
            mm_lazy.verify_payload_integrity()

        # (d) Truncated payload
        truncated = tmp_path / "truncated.msmp"
        truncated.write_bytes(raw_good[:-64])
        with pytest.raises(CacheIntegrityError):
            MemoryMappedMipmap.open(truncated)

        # (e) Expected source digest mismatch
        with pytest.raises(CacheIntegrityError):
            MemoryMappedMipmap.open(good_msmp, expected_source_digest=_sha("wrong-digest"))

        # 2. Real spawn subprocess build via BackgroundMipmapWorker + cache-hit short-circuit
        wav_path = tmp_path / "spawn_input.wav"
        sf.write(wav_path, audio, SR, subtype="FLOAT")
        provider = _TmpDirectoryProvider(tmp_path / "app_dirs")
        with BackgroundMipmapWorker(directory_provider=provider, max_workers=1) as worker:
            job1 = worker.submit(
                source_path=wav_path,
                source_digest=digest,
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=SR,
            )
            res1 = job1.result(timeout=30.0)
            assert res1.worker_pid != os.getpid()
            assert res1.output_path.is_file()
            with (
                res1.open_memmap(verify_payload=True) as mm_sub,
                MemoryMappedMipmap.open(good_msmp, verify_payload=True) as mm_ref,
            ):
                assert mm_sub.header == mm_ref.header
                np.testing.assert_array_equal(mm_sub.raw_memmap, mm_ref.raw_memmap)

            # Second submit hits disk cache without spawning a child process
            job2 = worker.submit(
                source_path=wav_path,
                source_digest=digest,
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=SR,
            )
            res2 = job2.result(timeout=10.0)
            assert res2.worker_pid == os.getpid()
            assert res2.output_path == res1.output_path

        # 3. Real spawn mid-flight cancellation leaving zero zombie processes or partial files
        tile_1s = _sine_stereo(220.0, SR, amplitude=0.5)
        large_f32 = tmp_path / "large_6min.f32"
        tile_bytes = memoryview(tile_1s).cast("B")
        with large_f32.open("wb") as fh:
            for _ in range(360):  # 6 min stereo float32 (~132 MiB)
                fh.write(tile_bytes)

        small_f32 = write_stem_memmap(tmp_path / "small.f32", tile_1s[:4_096], ensure_stereo=True)
        cancel_dir = tmp_path / "cancel_cache"
        cancel_out = tmp_path / "cancel_out" / "aborted.msmp"

        with MipmapWorkerPool(max_workers=1) as pool:
            active_job = pool.submit(
                source_path=large_f32,
                source_digest=_sha("cancel-large"),
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=SR,
                mipmaps_dir=cancel_dir,
                chunk_frames=16_384,
                output_path=cancel_out,
            )
            assert active_job.wait_until_running(timeout=15.0)
            deadline = time.monotonic() + 10.0
            while (
                active_job.progress[0] == 0
                and not active_job.is_done
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)

            worker_pid = active_job.worker_pid
            assert worker_pid is not None
            assert worker_pid != os.getpid()
            assert active_job.progress[0] > 0
            assert not active_job.is_done

            assert active_job.cancel(grace_seconds=1.0) is True
            assert active_job.state is MipmapJobState.CANCELLED
            with pytest.raises(MipmapCancelledError):
                active_job.result(timeout=5.0)

            if os.name == "posix":
                with pytest.raises(ProcessLookupError):
                    os.kill(worker_pid, 0)

            assert not cancel_out.exists()
            if cancel_out.parent.exists():
                assert list(cancel_out.parent.rglob("*.tmp")) == []
            if cancel_dir.exists():
                assert list(cancel_dir.rglob("*.tmp")) == []

            # Pool stays healthy for subsequent jobs
            followup = pool.submit(
                source_path=small_f32,
                source_digest=_sha("cancel-followup"),
                stem_kind=StemKind.DRUMS,
                sample_rate_hz=SR,
                mipmaps_dir=cancel_dir,
            )
            res_ok = followup.result(timeout=30.0)
            with res_ok.open_memmap(verify_payload=True) as mm_ok:
                assert mm_ok.header.total_frames == 4_096


# ===========================================================================
# Part B: Headless Offscreen wgpu Rendering & Timeline Interactions E2E
# ===========================================================================


class TestHeadlessWgpuRenderingAndInteractionsE2E:
    def test_real_multiband_mipmap_eq_rgb_shader_dimming_and_outer_peak_vs_rms_core(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        del qt_app
        adapter, device = wgpu_device
        frames = SR * 4
        builder = BesselRgbMipmapBuilder()

        # 1. Real tri-band (120 Hz + 1.5 kHz + 8 kHz) pyramid -> EQ-linked RGB pixel dimming
        tri_audio = _triband_stereo(frames, amp_per_band=0.30)
        tri_path = tmp_path / "triband.msmp"
        tri_sha = _sha("triband-eq-dimming")
        builder.build_to_file(
            tri_audio,
            tri_path,
            source_digest=tri_sha,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=SR,
        )

        # 2. High-crest transient burst signal (sharp +-0.96 peaks + 0.22 steady carrier)
        t = np.arange(frames, dtype=np.float64) / float(SR)
        crest_mono = (0.22 * np.sin(2.0 * math.pi * 1_500.0 * t)).astype(np.float32)
        crest_mono[::256] = 0.96
        crest_mono[128::256] = -0.96
        crest_audio = np.ascontiguousarray(
            np.column_stack([crest_mono, crest_mono]), dtype=np.float32
        )
        crest_path = tmp_path / "crest.msmp"
        crest_sha = _sha("crest-peak-vs-rms")
        builder.build_to_file(
            crest_audio,
            crest_path,
            source_digest=crest_sha,
            stem_kind=StemKind.DRUMS,
            sample_rate_hz=SR,
        )

        track_tri = SourceTrackRef(
            track_id="trk-tri",
            audio_sha256=tri_sha,
            original_filename="triband.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
        )
        clip_tri = StemClip(
            clip_id="clip-tri",
            track_id="trk-tri",
            stem_kind=StemKind.FULL_MIX,
            source_out_frame=frames,
        )
        manifest = MashupProjectManifest(
            project_id="proj-eq",
            title="EQ Dimming Proof",
            sample_rate_hz=SR,
            tracks=(track_tri,),
            clips=(clip_tri,),
        )
        vp = TimelineViewport(
            sample_rate_hz=SR,
            start_frame=0.0,
            frames_per_pixel=400.0,
            viewport_width_px=640.0,
            viewport_height_px=220.0,
            timeline_left_px=132.0,
        )
        state = TimelineState(manifest=manifest, viewport=vp)
        lane = state.compute_layout().lanes[0]

        with (
            MemoryMappedMipmap.open(tri_path, verify_payload=True) as mm_tri,
            MemoryMappedMipmap.open(crest_path, verify_payload=True) as mm_crest,
        ):
            widget = WaveformTimelineWidget(state, device=device, adapter=adapter)
            try:
                widget.bind_track_stem_mipmap("trk-tri", StemKind.FULL_MIX, mm_tri)

                # Verify parity between OffscreenTimelineRenderer and WaveformTimelineWidget
                rgba_off = offscreen_renderer.render_rgba(
                    state, {("trk-tri", StemKind.FULL_MIX): mm_tri}, width=640, height=220
                )
                rgba_base = widget.render_offscreen_rgba(width=640, height=220)
                assert rgba_off.shape == (220, 640, 4)
                np.testing.assert_array_equal(rgba_base, rgba_off)

                base_r, base_g, base_b = _lane_core_median_rgb(
                    rgba_base, lane_x=lane.x, lane_y=lane.y, lane_w=lane.width, lane_h=lane.height
                )
                assert base_r > 180.0
                assert base_g > 180.0
                assert base_b > 180.0

                # Low Kill -> Red collapses to near-zero while Green & Blue stay bright
                widget.set_clip_isolator("clip-tri", IsolatorSettings(low_kill=True))
                rgba_lo = widget.render_offscreen_rgba(width=640, height=220)
                lo_r, lo_g, lo_b = _lane_core_median_rgb(
                    rgba_lo, lane_x=lane.x, lane_y=lane.y, lane_w=lane.width, lane_h=lane.height
                )
                assert lo_r < 25.0
                assert lo_g > 170.0
                assert lo_b > 170.0

                # Mid Kill -> Green collapses while Red & Blue stay bright
                widget.set_clip_isolator("clip-tri", IsolatorSettings(mid_kill=True))
                rgba_mi = widget.render_offscreen_rgba(width=640, height=220)
                mi_r, mi_g, mi_b = _lane_core_median_rgb(
                    rgba_mi, lane_x=lane.x, lane_y=lane.y, lane_w=lane.width, lane_h=lane.height
                )
                assert mi_g < 25.0
                assert mi_r > 170.0
                assert mi_b > 170.0

                # High Kill -> Blue collapses while Red & Green stay bright
                widget.set_clip_isolator("clip-tri", IsolatorSettings(high_kill=True))
                rgba_hi = widget.render_offscreen_rgba(width=640, height=220)
                hi_r, hi_g, hi_b = _lane_core_median_rgb(
                    rgba_hi, lane_x=lane.x, lane_y=lane.y, lane_w=lane.width, lane_h=lane.height
                )
                assert hi_b < 25.0
                assert hi_r > 170.0
                assert hi_g > 170.0

                # Full 3-band kill -> waveform discarded cleanly to dark clip fill
                widget.set_clip_isolator(
                    "clip-tri", IsolatorSettings(low_kill=True, mid_kill=True, high_kill=True)
                )
                rgba_all = widget.render_offscreen_rgba(width=640, height=220)
                all_r, all_g, all_b = _lane_core_median_rgb(
                    rgba_all, lane_x=lane.x, lane_y=lane.y, lane_w=lane.width, lane_h=lane.height
                )
                assert all_r < 40.0
                assert all_g < 40.0
                assert all_b < 45.0
            finally:
                widget.dispose()

            # 3. Outer peak envelope vs brighter inner RMS core on high-crest signal
            track_crest = SourceTrackRef(
                track_id="trk-crest",
                audio_sha256=crest_sha,
                original_filename="crest.wav",
                duration_frames=frames,
                sample_rate_hz=SR,
            )
            clip_crest = StemClip(
                clip_id="clip-crest",
                track_id="trk-crest",
                stem_kind=StemKind.DRUMS,
                source_out_frame=frames,
            )
            st_crest = TimelineState(
                manifest=MashupProjectManifest(
                    project_id="proj-crest",
                    title="Peak vs RMS",
                    sample_rate_hz=SR,
                    tracks=(track_crest,),
                    clips=(clip_crest,),
                ),
                viewport=vp,
            )
            rgba_crest = offscreen_renderer.render_rgba(
                st_crest,
                {("trk-crest", StemKind.DRUMS): mm_crest},
                width=640,
                height=220,
            )
            c_lane = st_crest.compute_layout().lanes[0]
            x0 = round(c_lane.x + c_lane.width * 0.20)
            x1 = round(c_lane.x + c_lane.width * 0.80)
            cy = c_lane.y + 0.5 * c_lane.height
            # Inner RMS core band (within +-8% of center) vs outer peak wings (28%..38% off center)
            inner_patch = rgba_crest[round(cy - 6) : round(cy + 6), x0:x1, :3].astype(np.float64)
            outer_top = rgba_crest[
                round(cy - c_lane.height * 0.36) : round(cy - c_lane.height * 0.26), x0:x1, :3
            ].astype(np.float64)
            inner_luma = float(np.median(np.max(inner_patch, axis=-1)))
            outer_luma = float(np.median(np.max(outer_top, axis=-1)))
            assert outer_luma > 80.0, f"Expected visible outer peak envelope, got {outer_luma:.1f}"
            assert inner_luma > outer_luma + 35.0, (
                f"Expected brighter inner RMS core ({inner_luma:.1f}) > outer ({outer_luma:.1f})"
            )

    def test_collapsible_four_stem_lanes_stacked_vs_overlaid_pixel_geometry(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        adapter, device = wgpu_device
        frames = SR * 4
        builder = BesselRgbMipmapBuilder()
        track = _make_track("trk-4stem", "club_four_stems.flac", duration_frames=frames)

        # Build 4 spectrally distinct stem pyramids + full_mix
        stem_signals: dict[StemKind, NDArray[np.float32]] = {
            StemKind.FULL_MIX: _triband_stereo(frames, amp_per_band=0.28),
            StemKind.DRUMS: _sine_stereo(8_000.0, frames, amplitude=0.80),  # Blue
            StemKind.BASS: _sine_stereo(120.0, frames, amplitude=0.80),  # Red
            StemKind.OTHER: _sine_stereo(1_500.0, frames, amplitude=0.80),  # Green
            StemKind.VOCALS: _sine_stereo(4_000.0, frames, amplitude=0.80),  # Cyan (G+B)
        }
        clips = (
            StemClip("c-mix", track.track_id, StemKind.FULL_MIX, frames),
            StemClip("c-drums", track.track_id, StemKind.DRUMS, frames),
            StemClip("c-bass", track.track_id, StemKind.BASS, frames),
            StemClip("c-other", track.track_id, StemKind.OTHER, frames),
            StemClip("c-vocals", track.track_id, StemKind.VOCALS, frames),
        )
        manifest = MashupProjectManifest(
            project_id="proj-4stem",
            title="Collapsible 4-Stem Lanes",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=clips,
        )

        open_mipmaps: list[MemoryMappedMipmap] = []
        provider = _TmpDirectoryProvider(tmp_path / "dirs")
        win = MashupMainWindow(
            manifest=manifest,
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            for sk, sig in stem_signals.items():
                msmp = tmp_path / f"stem_{sk.value}.msmp"
                builder.build_to_file(
                    sig,
                    msmp,
                    source_digest=track.audio_sha256,
                    stem_kind=sk,
                    sample_rate_hz=SR,
                )
                mm = MemoryMappedMipmap.open(msmp, verify_payload=True)
                open_mipmaps.append(mm)
                win.timeline_widget.bind_track_stem_mipmap(track.track_id, sk, mm)

            win.show()
            qt_app.processEvents()
            qt_app.processEvents()
            win.timeline_widget.state.viewport = TimelineViewport(
                sample_rate_hz=SR,
                start_frame=0.0,
                frames_per_pixel=400.0,
                viewport_width_px=640.0,
                viewport_height_px=400.0,
                timeline_left_px=132.0,
            )

            # Verify bpm_preset_combo StrEnum userData wiring also updates track BeatGrid
            bpm_combo = win.timeline_workspace.bpm_preset_combo
            idx_90_180 = bpm_combo.findData(BpmRangePreset.BPM_90_180)
            assert idx_90_180 >= 0
            bpm_combo.setCurrentIndex(idx_90_180)
            qt_app.processEvents()
            updated_track = win.timeline_widget.state.track_by_id(track.track_id)
            assert updated_track is not None
            assert updated_track.beat_grid is not None
            assert updated_track.beat_grid.range_preset is BpmRangePreset.BPM_90_180

            combo = win.timeline_workspace.lane_mode_combo
            idx_collapsed = combo.findData(LaneDisplayMode.COLLAPSED)
            idx_stacked = combo.findData(LaneDisplayMode.EXPANDED_STACKED)
            idx_overlaid = combo.findData(LaneDisplayMode.OVERLAID)
            assert min(idx_collapsed, idx_stacked, idx_overlaid) >= 0

            # 1. COLLAPSED: single lane; pixels below collapsed lane are pure background
            combo.setCurrentIndex(idx_collapsed)
            qt_app.processEvents()
            lay_col = win.timeline_widget.state.compute_layout()
            assert len(lay_col.lanes) == 1
            rgba_col = win.timeline_widget.render_offscreen_rgba(width=640, height=400)
            col_r, col_g, col_b = _lane_core_median_rgb(
                rgba_col,
                lane_x=lay_col.lanes[0].x,
                lane_y=lay_col.lanes[0].y,
                lane_w=lay_col.lanes[0].width,
                lane_h=lay_col.lanes[0].height,
            )
            assert col_r > 170.0
            assert col_g > 170.0
            assert col_b > 170.0
            below_col = rgba_col[round(lay_col.lanes[0].bottom + 20) : 380, 200:560, :3]
            assert int(np.max(below_col)) < 35

            # 2. EXPANDED_STACKED: 1 track header + 4 vertical stem sub-lanes with distinct colors
            combo.setCurrentIndex(idx_stacked)
            qt_app.processEvents()
            lay_stk = win.timeline_widget.state.compute_layout()
            sublanes = [ln for ln in lay_stk.lanes if not ln.is_track_header]
            assert tuple(ln.stem_kind for ln in sublanes) == FOUR_STEM_ORDER
            rgba_stk = win.timeline_widget.render_offscreen_rgba(width=640, height=400)

            dr_r, dr_g, dr_b = _lane_core_median_rgb(
                rgba_stk,
                lane_x=sublanes[0].x,
                lane_y=sublanes[0].y,
                lane_w=sublanes[0].width,
                lane_h=sublanes[0].height,
            )
            assert dr_b > 180.0
            assert dr_b > dr_r + 120.0
            assert dr_b > dr_g + 100.0  # DRUMS = Blue

            ba_r, ba_g, ba_b = _lane_core_median_rgb(
                rgba_stk,
                lane_x=sublanes[1].x,
                lane_y=sublanes[1].y,
                lane_w=sublanes[1].width,
                lane_h=sublanes[1].height,
            )
            assert ba_r > 180.0
            assert ba_r > ba_g + 120.0
            assert ba_r > ba_b + 120.0  # BASS = Red

            ot_r, ot_g, ot_b = _lane_core_median_rgb(
                rgba_stk,
                lane_x=sublanes[2].x,
                lane_y=sublanes[2].y,
                lane_w=sublanes[2].width,
                lane_h=sublanes[2].height,
            )
            assert ot_g > 180.0
            assert ot_g > ot_r + 100.0
            assert ot_g > ot_b + 100.0  # OTHER = Green

            vx_r, vx_g, vx_b = _lane_core_median_rgb(
                rgba_stk,
                lane_x=sublanes[3].x,
                lane_y=sublanes[3].y,
                lane_w=sublanes[3].width,
                lane_h=sublanes[3].height,
            )
            assert vx_g > 170.0
            assert vx_b > 170.0
            assert vx_r < 40.0  # VOCALS = Cyan

            # 3. OVERLAID: single taller lane with composite R/G/B and ZERO white-mush saturation
            combo.setCurrentIndex(idx_overlaid)
            qt_app.processEvents()
            lay_ovl = win.timeline_widget.state.compute_layout()
            assert len(lay_ovl.lanes) == 1
            assert lay_ovl.lanes[0].is_overlaid is True
            rgba_ovl = win.timeline_widget.render_offscreen_rgba(width=640, height=400)

            ov_lane = lay_ovl.lanes[0]
            ov_r, ov_g, ov_b = _lane_core_median_rgb(
                rgba_ovl,
                lane_x=ov_lane.x,
                lane_y=ov_lane.y,
                lane_w=ov_lane.width,
                lane_h=ov_lane.height,
            )
            assert ov_r > 45.0
            assert ov_g > 90.0
            assert ov_b > 90.0
            ov_patch = rgba_ovl[
                round(ov_lane.y + 4) : round(ov_lane.bottom - 4),
                round(ov_lane.x + 12) : round(ov_lane.right - 12),
                :3,
            ]
            white_mush_pixels = int(np.sum(np.all(ov_patch >= 245, axis=-1)))
            assert white_mush_pixels == 0
            assert not np.array_equal(rgba_col, rgba_stk)
            assert not np.array_equal(rgba_stk, rgba_ovl)
            assert not np.array_equal(rgba_col, rgba_ovl)
        finally:
            win.dispose()
            win.close()
            for mm in open_mipmaps:
                mm.close()
            qt_app.processEvents()

    def test_phrase_quantized_magnetic_snapping_rendered_guide_and_alt_fine_nudge(
        self,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        del qt_app
        adapter, device = wgpu_device
        # 20 bars at 128 BPM (each bar = 90,000 frames -> 20 bars = 1,800,000 frames)
        total_frames = 1_800_000
        grid = _make_beat_grid(total_frames, bpm=128.0)
        bar_f = {db.bar_index: db.sample_frame for db in grid.downbeats}
        phrases = (
            PhraseSegment(
                PhraseLabel.INTRO, 0.0, bar_f[4] / float(SR), 0, bar_f[4], start_bar=0, end_bar=4
            ),
            PhraseSegment(
                PhraseLabel.VERSE,
                bar_f[4] / float(SR),
                bar_f[8] / float(SR),
                bar_f[4],
                bar_f[8],
                start_bar=4,
                end_bar=8,
            ),
            PhraseSegment(
                PhraseLabel.CHORUS,
                bar_f[8] / float(SR),
                bar_f[16] / float(SR),
                bar_f[8],
                bar_f[16],
                start_bar=8,
                end_bar=16,
            ),
            PhraseSegment(
                PhraseLabel.DROP,
                bar_f[16] / float(SR),
                total_frames / float(SR),
                bar_f[16],
                total_frames,
                start_bar=16,
                end_bar=20,
            ),
        )
        track_inst = SourceTrackRef(
            track_id="trk-inst",
            audio_sha256=_sha("snap-inst"),
            original_filename="inst.flac",
            duration_frames=total_frames,
            sample_rate_hz=SR,
            beat_grid=grid,
            phrases=phrases,
        )
        vox_frames = SR * 6
        track_vox = SourceTrackRef(
            track_id="trk-vox",
            audio_sha256=_sha("snap-vox"),
            original_filename="vox.wav",
            duration_frames=vox_frames,
            sample_rate_hz=SR,
        )
        manifest = MashupProjectManifest(
            project_id="proj-snap",
            title="Phrase Magnetic Snap",
            sample_rate_hz=SR,
            tracks=(track_inst, track_vox),
            clips=(
                StemClip("clip-inst", "trk-inst", StemKind.INSTRUMENTAL, total_frames),
                StemClip("clip-vox", "trk-vox", StemKind.VOCALS, vox_frames),
            ),
        )
        fpp = 4_000.0
        vp = TimelineViewport(
            sample_rate_hz=SR,
            start_frame=0.0,
            frames_per_pixel=fpp,
            viewport_width_px=640.0,
            viewport_height_px=280.0,
            timeline_left_px=132.0,
            max_timeline_frames=total_frames + SR * 30,
        )
        state = TimelineState(manifest=manifest, viewport=vp)
        widget = WaveformTimelineWidget(state, device=device, adapter=adapter)
        try:
            # 1. Verify snapping at 4-, 8-, and 16-bar phrase boundaries
            for p_bars, bar_idx in ((4, 4), (8, 8), (16, 16)):
                widget.set_snap_config(
                    MagneticSnapConfig(
                        enabled=True,
                        phrase_bars=p_bars,
                        capture_radius_px=14.0,
                        release_hysteresis_px=20.0,
                        snap_to_bar1_downbeats=False,
                    )
                )
                target_bar_frame = bar_f[bar_idx]
                near_frame = target_bar_frame + round(5.0 * fpp)  # 5 px inside 14 px capture
                updated, guide = widget.controller.move_clip(
                    "clip-vox", near_frame, fine_nudge=False
                )
                assert updated.timeline_offset_frames == target_bar_frame
                assert guide is not None
                assert guide.is_snapped is True
                assert guide.frame == target_bar_frame

                # Render and verify emerald/cyan vertical snap guide pixels at exact snapped X!
                rgba_snapped = widget.render_offscreen_rgba(width=640, height=280)
                gx = round(widget.state.viewport.frame_to_x(float(target_bar_frame)))
                guide_strip = rgba_snapped[:, max(132, gx - 2) : min(640, gx + 3), :3]
                # _SNAP_GUIDE_RGBA ~= (46, 245, 199), dashed 65% duty cycle across 280 px height
                cyan_pixels = int(
                    np.sum(
                        (guide_strip[:, :, 1] > 170)
                        & (guide_strip[:, :, 2] > 130)
                        & (guide_strip[:, :, 0] < 100)
                    )
                )
                assert cyan_pixels >= 80, (
                    f"Expected rendered snap guide at x={gx}, got {cyan_pixels}"
                )

                # 2. Hysteresis latch: +17 px (between capture=14 and release=20) stays latched;
                #    +25 px (> release=20) breaks free cleanly!
                hyst_frame = target_bar_frame + round(17.0 * fpp)
                latched_clip, guide_latched = widget.controller.move_clip(
                    "clip-vox", hyst_frame, fine_nudge=False
                )
                assert latched_clip.timeline_offset_frames == target_bar_frame
                assert guide_latched is not None
                assert guide_latched.is_snapped is True
                assert guide_latched.frame == target_bar_frame

                free_frame = target_bar_frame + round(25.0 * fpp)
                freed_clip, guide_free = widget.controller.move_clip(
                    "clip-vox", free_frame, fine_nudge=False
                )
                assert freed_clip.timeline_offset_frames == free_frame
                assert guide_free is None

                # Re-capture snap so Alt bypass proves active guide removal
                widget.controller.move_clip("clip-vox", near_frame, fine_nudge=False)

                # 3. Alt (fine_nudge=True) bypasses magnetic snap to ms pocket & clears guide
                nudge_frame = target_bar_frame + round(0.015 * SR)  # +15 ms groove pocket
                nudged, guide_alt = widget.controller.move_clip(
                    "clip-vox", nudge_frame, fine_nudge=True
                )
                assert nudged.timeline_offset_frames == nudge_frame
                assert guide_alt is None
                rgba_unsnapped = widget.render_offscreen_rgba(width=640, height=280)
                unsnapped_strip = rgba_unsnapped[:, max(132, gx - 2) : min(640, gx + 3), :3]
                cyan_after = int(
                    np.sum(
                        (unsnapped_strip[:, :, 1] > 170)
                        & (unsnapped_strip[:, :, 2] > 130)
                        & (unsnapped_strip[:, :, 0] < 100)
                    )
                )
                assert cyan_after == 0
        finally:
            widget.dispose()

        # Verify AltModifier Qt mouse gesture also performs millisecond fine nudge
        st2 = TimelineState(manifest=manifest, viewport=vp)
        w2 = WaveformTimelineWidget(st2, device=device, adapter=adapter)
        try:
            w2.resize(640, 280)
            lane_vox = w2.state.compute_layout().lanes[1]
            start_pt = QtCore.QPointF(lane_vox.x + 20.0, lane_vox.y + 40.0)
            # Move close to bar 8 WITH AltModifier held -> must NOT snap to bar_f[8]!
            dx_near_bar8 = (bar_f[8] + round(4.0 * fpp)) / fpp
            end_pt = QtCore.QPointF(start_pt.x() + dx_near_bar8, start_pt.y())
            w2.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    start_pt,
                    start_pt,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            w2.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove,
                    end_pt,
                    end_pt,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.AltModifier,
                )
            )
            w2.mouseReleaseEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonRelease,
                    end_pt,
                    end_pt,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.KeyboardModifier.AltModifier,
                )
            )
            vox_clip = w2.state.clip_by_id("clip-vox")
            assert vox_clip is not None
            assert vox_clip.timeline_offset_frames != bar_f[8]
            assert abs(vox_clip.timeline_offset_frames - (bar_f[8] + round(4.0 * fpp))) <= int(fpp)
        finally:
            w2.dispose()

    def test_beatgrid_slip_elastic_warp_anchors_scissor_safety_and_undo_pixel_parity(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        del qt_app
        adapter, device = wgpu_device
        frames = SR * 8  # 384,000 frames
        half = frames // 2  # 192,000 frames
        # First half pure Red (120 Hz), second half pure Blue (8 kHz)
        two_zone = np.concatenate(
            [
                _sine_stereo(120.0, half, amplitude=0.82),
                _sine_stereo(8_000.0, half, amplitude=0.82),
            ],
            axis=0,
        )
        msmp_path = tmp_path / "two_zone.msmp"
        digest = _sha("slip-and-warp-e2e")
        BesselRgbMipmapBuilder().build_to_file(
            two_zone,
            msmp_path,
            source_digest=digest,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=SR,
        )

        # 120 BPM => 24,000 frames/beat, 96,000 frames/bar (downbeats at 0, 96k, 192k, 288k)
        grid = _make_beat_grid(frames, bpm=120.0)
        track = SourceTrackRef(
            track_id="trk-warp",
            audio_sha256=digest,
            original_filename="two_zone.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
            beat_grid=grid,
        )
        clip = StemClip(
            clip_id="clip-warp",
            track_id="trk-warp",
            stem_kind=StemKind.FULL_MIX,
            source_out_frame=frames,
        )
        manifest = MashupProjectManifest(
            project_id="proj-warp",
            title="Beatgrid Slip & Elastic Warp",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(clip,),
        )
        fpp = 800.0
        vp = TimelineViewport(
            sample_rate_hz=SR,
            start_frame=0.0,
            frames_per_pixel=fpp,
            viewport_width_px=640.0,
            viewport_height_px=220.0,
            timeline_left_px=132.0,
        )
        state = TimelineState(manifest=manifest, viewport=vp)

        with MemoryMappedMipmap.open(msmp_path, verify_payload=True) as mm:
            widget = WaveformTimelineWidget(state, device=device, adapter=adapter)
            try:
                widget.bind_track_stem_mipmap("trk-warp", StemKind.FULL_MIX, mm)
                rgba_base = widget.render_offscreen_rgba(width=640, height=220)
                lane = widget.state.compute_layout().lanes[0]
                header_w = round(lane.x)  # 132

                # 1. Beatgrid slip shifts rendered downbeat marker pixels by exact slip / fpp px
                # Slip by half a beat (+12,000 frames = +15.0 px) so new_db1_x lands cleanly
                # in empty beat-ruler space between Beat 1 (x=252) and Beat 2 (x=282).
                old_db1_x = round(vp.frame_to_x(96_000.0))  # 132 + 120 = 252
                slip_frames = 12_000  # +15.0 px
                new_db1_x = round(vp.frame_to_x(96_000.0 + slip_frames))  # 267

                def _ruler_bright_x(rgba: NDArray[np.uint8], x_center: int) -> float:
                    # Beat ruler spans y in [28, 46); downbeat ticks are bright blue-white
                    strip = rgba[31:44, x_center - 1 : x_center + 2, 2]
                    return float(np.max(strip))

                assert _ruler_bright_x(rgba_base, old_db1_x) > 150.0
                assert _ruler_bright_x(rgba_base, new_db1_x) < 50.0

                widget.controller.set_beatgrid_slip("trk-warp", slip_frames, record_undo=True)
                rgba_slipped = widget.render_offscreen_rgba(width=640, height=220)
                assert _ruler_bright_x(rgba_slipped, old_db1_x) < 50.0
                assert _ruler_bright_x(rgba_slipped, new_db1_x) > 150.0

                # Undo slip -> exact bit-for-bit pixel parity with baseline
                assert widget.undo() is True
                rgba_unslipped = widget.render_offscreen_rgba(width=640, height=220)
                np.testing.assert_array_equal(rgba_unslipped, rgba_base)

                # 2. Elastic WarpAnchors: pin (0,0), (half, half), (frames, frames)
                widget.begin_edit_transaction("Warp clip")
                widget.controller.pin_warp_anchor("clip-warp", 0, 0, record_undo=False)
                widget.controller.pin_warp_anchor("clip-warp", half, half, record_undo=False)
                widget.controller.pin_warp_anchor("clip-warp", frames, frames, record_undo=False)

                # Non-monotonic anchor inversion MUST be rejected (or strictly clamped)
                with pytest.raises(ContractValidationError):
                    widget.controller.move_warp_anchor(
                        "clip-warp", 1, 0, clamp_to_neighbors=False, record_undo=False
                    )
                clamped = widget.controller.move_warp_anchor(
                    "clip-warp", 1, -5_000, clamp_to_neighbors=True, record_undo=False
                )
                assert clamped.time_map[1].target_frame == 1

                # Drag interior anchor by +80,000 frames (+100.0 px)
                delta_frames = 80_000
                expected_shift_px = float(delta_frames) / fpp  # 100.0 px
                widget.controller.move_warp_anchor(
                    "clip-warp", 1, half + delta_frames, clamp_to_neighbors=True, record_undo=False
                )
                assert widget.commit_edit_transaction() is True
                widget.controller.set_selected_warp_anchor(None)
                rgba_warped = widget.render_offscreen_rgba(width=640, height=220)

                # Locate Red->Blue color transition X coordinate in baseline vs warped frame
                def _red_to_blue_x(rgba: NDArray[np.uint8]) -> float:
                    cy = round(lane.y + 0.5 * lane.height)
                    band = rgba[cy - 6 : cy + 6, header_w + 10 : 600, :3].astype(np.float64)
                    col_r = np.median(band[:, :, 0], axis=0)
                    col_b = np.median(band[:, :, 2], axis=0)
                    blue_cols = np.flatnonzero((col_b - col_r) > 60.0)
                    assert blue_cols.size > 0
                    return float(header_w + 10 + int(blue_cols[0]))

                x_trans_base = _red_to_blue_x(rgba_base)
                x_trans_warped = _red_to_blue_x(rgba_warped)
                assert abs(x_trans_base - vp.frame_to_x(float(half))) <= 4.0
                assert abs((x_trans_warped - x_trans_base) - expected_shift_px) <= 4.0

                # Diamond amber pin rendered inside canvas at x = 472 with ZERO header bleed!
                pin_x = round(vp.frame_to_x(float(half + delta_frames)))
                marker_y = round(lane.y + min(14.0, lane.height * 0.25))
                pin_patch = rgba_warped[marker_y - 6 : marker_y + 7, pin_x - 6 : pin_x + 7, :3]
                amber_px = int(
                    np.sum(
                        (pin_patch[:, :, 0] > 180)
                        & (pin_patch[:, :, 1] > 110)
                        & (pin_patch[:, :, 2] < 95)
                    )
                )
                assert amber_px >= 12, f"Expected amber diamond warp pin at ({pin_x},{marker_y})"
                # Anchor 0 sits on x == lane.x == 132; left header [0:132) MUST be 100% untouched!
                np.testing.assert_array_equal(
                    rgba_warped[:, :header_w, :], rgba_base[:, :header_w, :]
                )

                # Undo restores exact baseline pixel parity; Redo restores exact warped parity
                assert widget.undo() is True
                rgba_undone = widget.render_offscreen_rgba(width=640, height=220)
                np.testing.assert_array_equal(rgba_undone, rgba_base)

                assert widget.redo() is True
                rgba_redone = widget.render_offscreen_rgba(width=640, height=220)
                np.testing.assert_array_equal(rgba_redone, rgba_warped)
            finally:
                widget.dispose()

    def test_adversarial_wgpu_corrupt_msmp_closed_mipmap_extreme_zoom_and_tiny_viewport(
        self,
        tmp_path: Path,
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        frames = SR * 4
        audio = _triband_stereo(frames, amp_per_band=0.25)
        msmp_path = tmp_path / "adv.msmp"
        digest = _sha("adversarial-wgpu")
        BesselRgbMipmapBuilder().build_to_file(
            audio,
            msmp_path,
            source_digest=digest,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=SR,
        )

        # 1. Corrupt .msmp rejected strictly before binding
        corrupt_msmp = tmp_path / "corrupt_bound.msmp"
        raw = bytearray(msmp_path.read_bytes())
        raw[-16] ^= 0xFF
        corrupt_msmp.write_bytes(bytes(raw))
        with pytest.raises(CacheIntegrityError):
            MemoryMappedMipmap.open(corrupt_msmp, verify_payload=True)

        # 2. Extreme zoom (1.0 fpp past 2^24 frames, 262,144 fpp), tiny viewports, HiDPI, closed mm
        far_offset = 17_000_000  # > 2^24 float32 precision boundary
        track = SourceTrackRef(
            track_id="trk-adv",
            audio_sha256=digest,
            original_filename="adv.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
        )
        clip = StemClip(
            clip_id="clip-adv",
            track_id="trk-adv",
            stem_kind=StemKind.FULL_MIX,
            source_out_frame=frames,
            timeline_offset_frames=far_offset,
        )
        manifest = MashupProjectManifest(
            project_id="proj-adv",
            title="Adversarial Viewports",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(clip,),
        )
        vp_zoom_in = TimelineViewport(
            sample_rate_hz=SR,
            start_frame=float(far_offset + 5_000),
            frames_per_pixel=1.0,
            viewport_width_px=640.0,
            viewport_height_px=220.0,
            max_timeline_frames=far_offset + frames + SR * 10,
        )
        state = TimelineState(manifest=manifest, viewport=vp_zoom_in)
        mm = MemoryMappedMipmap.open(msmp_path, verify_payload=True)
        try:
            vp_snap = state.viewport
            rgba_1px = offscreen_renderer.render_rgba(
                state, {("trk-adv", StemKind.FULL_MIX): mm}, width=640, height=220
            )
            assert rgba_1px.shape == (220, 640, 4)
            assert np.any(rgba_1px[:, 140:, :3] > 80)

            # Extreme zoom-out (262,144 fpp)
            state.viewport = replace(vp_zoom_in, start_frame=0.0, frames_per_pixel=262_144.0)
            rgba_out = offscreen_renderer.render_rgba(
                state, {("trk-adv", StemKind.FULL_MIX): mm}, width=640, height=220
            )
            assert rgba_out.shape == (220, 640, 4)

            # Tiny viewports (down to 1x1 physical) + HiDPI 2.0x must not mutate state
            vp_before_tiny = state.viewport
            for w, h, dpr in (
                (1, 1, 1.0),
                (32, 24, 1.0),
                (80, 200, 1.0),
                (640, 30, 1.0),
                (320, 180, 2.0),
            ):
                out = offscreen_renderer.render_rgba(
                    state,
                    {("trk-adv", StemKind.FULL_MIX): mm},
                    width=w,
                    height=h,
                    pixel_ratio=dpr,
                )
                assert out.shape == (round(h * dpr), round(w * dpr), 4)
            assert state.viewport == vp_before_tiny
            assert vp_snap != vp_before_tiny
        finally:
            mm.close()

        # Closed mipmap still bound in lookup renders cleanly without crashing
        assert mm.is_closed is True
        rgba_closed = offscreen_renderer.render_rgba(
            state, {("trk-adv", StemKind.FULL_MIX): mm}, width=320, height=180
        )
        assert rgba_closed.shape == (180, 320, 4)


# ===========================================================================
# Part C: PySide6 Dockable Main Window & `pixi run app` Closed-Loop E2E
# ===========================================================================


class TestPySide6MainWindowAndAppClosedLoopE2E:
    def test_virtualized_5000_track_sqlite_store_filtering_and_dnd_handoff(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path / "app_dirs")
        db_path = tmp_path / "library_5050.sqlite3"
        keys = [f"{(i % 12) + 1}{'A' if i % 2 == 0 else 'B'}" for i in range(24)]
        bpms: tuple[float | None, ...] = (64.0, 87.0, 124.0, 128.0, 132.0, 174.0, 256.0, None)

        # Populate a REAL SQLite TrackAnalysisStore with 5,050 tracks inside one transaction
        total_tracks = 5_050
        with TrackAnalysisStore(db_path=db_path) as store:
            with store.transaction():
                for idx in range(total_tracks):
                    bpm = bpms[idx % len(bpms)]
                    ckey = keys[idx % len(keys)] if idx % 20 != 0 else None
                    # Use lightweight beat_grid (no 1000-beat arrays) for fast realistic DB sizing
                    grid = (
                        BeatGrid(
                            sample_rate_hz=SR,
                            total_frames=SR * 180,
                            nominal_bpm=bpm,
                            beats=(),
                            range_preset=BpmRangePreset.BPM_70_140,
                        )
                        if bpm is not None
                        else None
                    )
                    track = SourceTrackRef(
                        track_id=f"lib-{idx:05d}",
                        audio_sha256=_sha(f"sqlite-5050-{idx:05d}"),
                        original_filename=f"Club_Track_{idx:05d}.flac",
                        duration_frames=SR * 180,
                        sample_rate_hz=SR,
                        channels=2,
                        integrated_lufs=-14.0,
                        loudness_range_lu=5.0,
                        beat_grid=grid,
                        key_analysis=_make_key(ckey) if ckey is not None else None,
                    )
                    store.upsert_track(track)
            assert store.count_tracks() == total_tracks

            ref_track = _make_track(
                "trk-ref", "Ref_Inst_128.flac", bpm=128.0, camelot="8A", with_phrases=True
            )
            manifest = MashupProjectManifest(
                project_id="proj-5050",
                title="5K Virtualized Library",
                sample_rate_hz=SR,
                master_bpm=128.0,
                master_key=CamelotKey.parse("8A"),
                tracks=(ref_track,),
                clips=(
                    StemClip(
                        "clip-ref", "trk-ref", StemKind.INSTRUMENTAL, ref_track.duration_frames
                    ),
                ),
            )
            win = MashupMainWindow(
                manifest=manifest,
                store=store,
                directory_provider=provider,
                no_audio=True,
                device=device,
                adapter=adapter,
            )
            try:
                win.show()
                qt_app.processEvents()

                dock = win.library_dock
                view = dock.table_view
                assert isinstance(view, QtWidgets.QTableView)
                assert not isinstance(view, QtWidgets.QTableWidget)
                assert isinstance(dock.model, TrackLibraryTableModel)
                assert isinstance(dock.proxy_model, TrackLibraryFilterProxyModel)
                assert dock.model.rowCount() == total_tracks
                assert dock.proxy_model.rowCount() == total_tracks
                # Zero per-row widgets (true Qt Model/View virtualization)
                for sample_row in (0, 1, 50, 2_500, total_tracks - 1):
                    assert view.indexWidget(dock.proxy_model.index(sample_row, 0)) is None

                # Instant text search (unique track ID) & enharmonic alias search ("G# minor" -> 1A)
                t0 = time.perf_counter()
                dock.search_edit.setText("04321")
                qt_app.processEvents()
                assert (time.perf_counter() - t0) < 0.5
                assert dock.proxy_model.rowCount() == 1

                t1 = time.perf_counter()
                dock.search_edit.setText("G# minor")
                qt_app.processEvents()
                assert (time.perf_counter() - t1) < 0.5
                assert dock.proxy_model.rowCount() > 100
                dock.search_edit.setText("")
                qt_app.processEvents()
                assert dock.proxy_model.rowCount() == total_tracks

                # BPM range + 0.5x/2x half-double-time filtering
                dock.min_bpm_spin.setValue(124.0)
                dock.max_bpm_spin.setValue(132.0)
                qt_app.processEvents()
                strict_bpm_rows = dock.proxy_model.rowCount()
                assert 0 < strict_bpm_rows < total_tracks

                dock.half_double_check.setChecked(True)
                qt_app.processEvents()
                hd_bpm_rows = dock.proxy_model.rowCount()
                # 64 BPM (x2=128) and 256 BPM (/2=128) now included!
                assert hd_bpm_rows > strict_bpm_rows

                # Camelot harmonic compatibility filtering against master key 8A
                dock.compatible_only_check.setChecked(True)
                qt_app.processEvents()
                compat_rows = dock.proxy_model.rowCount()
                assert 0 < compat_rows < hd_bpm_rows
                target_key = CamelotKey.parse("8A")
                for r in range(min(40, compat_rows)):
                    src_r = dock.proxy_model.mapToSource(dock.proxy_model.index(r, 0)).row()
                    trk = dock.model.track_at(src_r)
                    assert trk is not None
                    assert trk.key_analysis is not None
                    assert trk.key_analysis.camelot.is_harmonically_compatible(target_key)

                # Real Qt Drag-and-Drop MIME handoff from library onto WaveformTimelineWidget
                top_proxy_idx = dock.proxy_model.index(0, 0)
                top_src_idx = dock.proxy_model.mapToSource(top_proxy_idx)
                dragged_track = dock.model.track_at(top_src_idx.row())
                assert dragged_track is not None
                mime = dock.model.mimeData(
                    [
                        dock.model.index(top_src_idx.row(), c)
                        for c in range(dock.model.columnCount())
                    ]
                )
                assert mime.hasFormat(TRACK_MIME_TYPE)

                drop_pt = QtCore.QPointF(260.0, 120.0)
                enter_ev = QtGui.QDragEnterEvent(
                    drop_pt,
                    QtCore.Qt.DropAction.CopyAction,
                    mime,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
                drop_ev = QtGui.QDropEvent(
                    drop_pt,
                    QtCore.Qt.DropAction.CopyAction,
                    mime,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
                clips_before = len(win.manifest.clips)
                QtWidgets.QApplication.sendEvent(win.timeline_widget, enter_ev)
                assert enter_ev.isAccepted() is True
                QtWidgets.QApplication.sendEvent(win.timeline_widget, drop_ev)
                assert drop_ev.isAccepted() is True
                qt_app.processEvents()

                assert len(win.manifest.clips) == clips_before + 1
                assert any(
                    t.audio_sha256 == dragged_track.audio_sha256 for t in win.manifest.tracks
                )
            finally:
                win.dispose()
                win.close()
                qt_app.processEvents()

    def test_harmonic_match_badge_three_tiers_micro_tuning_and_atomic_split_transposition(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path / "app_dirs")

        def _manifest_for_keys(
            inst_key: str, vox_key: str, vox_tuning_hz: float
        ) -> MashupProjectManifest:
            t_inst = _make_track("t-inst", "inst.flac", camelot=inst_key)
            t_vox = _make_track("t-vox", "vox.wav", camelot=vox_key, tuning_hz=vox_tuning_hz)
            return MashupProjectManifest(
                project_id="proj-harm",
                title="Harmonic 3-Tier Test",
                sample_rate_hz=SR,
                master_bpm=128.0,
                master_key=CamelotKey.parse(inst_key),
                tracks=(t_inst, t_vox),
                clips=(
                    StemClip("c-drums", "t-inst", StemKind.DRUMS, t_inst.duration_frames),
                    StemClip("c-bass", "t-inst", StemKind.BASS, t_inst.duration_frames),
                    StemClip("c-other", "t-inst", StemKind.OTHER, t_inst.duration_frames),
                    StemClip(
                        "c-vox",
                        "t-vox",
                        StemKind.LEAD_VOCALS,
                        t_vox.duration_frames,
                        isolator=IsolatorSettings(
                            high_pass_enabled=True, high_pass_hz=DEFAULT_VOCAL_HPF_HZ
                        ),
                    ),
                ),
            )

        win = MashupMainWindow(
            manifest=_manifest_for_keys("8A", "3A", 432.0),  # 3A -> 8A is -1 st (Optimal)
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            win.show()
            badge = win.harmonic_badge

            # Tier 1: Optimal (0..+-2 st): 3A -> 8A (-1 st) + 432 Hz micro-tuning (+31.77c)
            win.timeline_widget.controller.set_selected_clip("c-vox")
            win.timeline_widget.clip_selected.emit("c-vox")
            qt_app.processEvents()
            state_opt = badge.badge_state
            assert state_opt is not None
            assert state_opt.badge_level == "optimal"
            assert state_opt.exact_tier is VocalShiftTier.OPTIMAL
            assert state_opt.exact_shift == -1
            assert state_opt.micro_tuning_compensation_cents == pytest.approx(31.7667, abs=0.02)
            badge.apply_exact_button.click()
            qt_app.processEvents()
            c_vox_opt = win.timeline_widget.state.clip_by_id("c-vox")
            assert c_vox_opt is not None
            assert c_vox_opt.pitch_shift.semitone_interval == -1
            assert c_vox_opt.pitch_shift.micro_tuning_cents == pytest.approx(31.7667, abs=0.02)
            assert c_vox_opt.pitch_shift.net_semitones == pytest.approx(
                net_semitone_shift(-1, 432.0, 440.0), abs=1e-4
            )
            assert badge.formant_check.isEnabled() is True

            # Tier 2: Caution (+-3 st): 11A -> 8A (+3 st) -> mandatory formant lock enforced!
            win.timeline_widget.set_manifest(
                _manifest_for_keys("8A", "11A", 432.0), reset_undo=True
            )
            win.timeline_widget.controller.set_selected_clip("c-vox")
            win.timeline_widget.clip_selected.emit("c-vox")
            qt_app.processEvents()
            state_caut = badge.badge_state
            assert state_caut is not None
            assert state_caut.badge_level == "caution"
            assert state_caut.exact_tier is VocalShiftTier.CAUTION
            assert state_caut.exact_shift == 3
            badge.apply_exact_button.click()
            qt_app.processEvents()
            c_vox_caut = win.timeline_widget.state.clip_by_id("c-vox")
            assert c_vox_caut is not None
            assert c_vox_caut.pitch_shift.semitone_interval == 3
            assert c_vox_caut.pitch_shift.formant_preserve is True
            assert badge.formant_check.isChecked() is True
            assert badge.formant_check.isEnabled() is False
            assert not badge.formant_lock_badge.isHidden()

            # Tier 3: Split-Transposition (+-4..+-6 st): 2A -> 8A (+-6 st) -> atomic undoable split
            m_split = _manifest_for_keys("8A", "2A", 432.0)
            win.timeline_widget.set_manifest(m_split, reset_undo=True)
            win.timeline_widget.controller.set_selected_clip("c-vox")
            win.timeline_widget.clip_selected.emit("c-vox")
            qt_app.processEvents()
            state_split = badge.badge_state
            assert state_split is not None
            assert state_split.badge_level == "split"
            assert state_split.exact_tier is VocalShiftTier.SPLIT_TRANSPOSITION
            assert badge.apply_split_button.isEnabled() is True

            undo_before = win.timeline_widget.controller.undo_stack.undo_count
            badge.apply_split_button.click()
            qt_app.processEvents()
            assert win.timeline_widget.controller.undo_stack.undo_count == undo_before + 1

            after_split = win.manifest
            by_id = {c.clip_id: c for c in after_split.clips}
            # Vocal protected within Optimal (+-2 st) + formant lock + micro-tuning preserved
            assert abs(by_id["c-vox"].pitch_shift.semitone_interval) <= 2
            assert by_id["c-vox"].pitch_shift.formant_preserve is True
            assert by_id["c-vox"].pitch_shift.micro_tuning_cents == pytest.approx(31.7667, abs=0.02)
            # Unpitched DRUMS stay 0 st; pitched BASS & OTHER shift together onto exact shared slot
            assert by_id["c-drums"].pitch_shift.semitone_interval == 0
            inst_st = by_id["c-bass"].pitch_shift.semitone_interval
            assert abs(inst_st) == 4
            assert by_id["c-other"].pitch_shift.semitone_interval == inst_st
            vox_landed = CamelotKey.parse("2A").transpose(
                by_id["c-vox"].pitch_shift.semitone_interval
            )
            inst_landed = CamelotKey.parse("8A").transpose(inst_st)
            assert vox_landed.number == inst_landed.number
            assert after_split.master_key == inst_landed

            # Single atomic Undo restores exact pre-split manifest; Redo re-applies cleanly
            assert win.timeline_widget.undo() is True
            qt_app.processEvents()
            assert win.manifest == m_split
            assert win.timeline_widget.redo() is True
            qt_app.processEvents()
            assert win.manifest == after_split
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_model_manager_dialog_uvr_credit_sha256_tamper_and_track_b_exclusions(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path / "app_dirs")
        models_dir = tmp_path / "models"
        weights_bytes = b"real-track-b-onnx-checkpoint-payload-for-sha256-check"
        weights_sha = hashlib.sha256(weights_bytes).hexdigest()

        custom_entry = ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="e2e-track-b-mdx",
                filename="e2e_track_b_mdx.onnx",
                sha256=weights_sha,
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
                attribution=UVR_MANDATORY_CREDIT,
            ),
            display_name="E2E Track-B MDX Vocal",
            family="uvr_mdx",
            task=ModelTask.VOCAL_SEPARATION,
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            compliance_note="MIT + Mandatory UVR credit.",
            approx_size_mb=1.0,
        )
        mgr = ModelManager(models_dir=models_dir)
        mgr.register_model(custom_entry)

        # Verify ModelManager & contracts strictly block non-commercial checkpoints under Track B
        htdemucs_ref = ModelCheckpointRef(
            model_id="htdemucs_ft",
            filename="htdemucs_ft.onnx",
            sha256=weights_sha,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        )
        with pytest.raises(LicenseComplianceError):
            htdemucs_ref.assert_track_b_allowed()
        with pytest.raises(LicenseComplianceError):
            mgr.register_model(
                ModelCatalogEntry(
                    checkpoint=htdemucs_ref,
                    display_name="Blocked HTDemucs",
                    family="htdemucs",
                    task=ModelTask.MULTI_STEM_4,
                )
            )
        with pytest.raises(LicenseComplianceError):
            mgr.register_model(
                ModelCatalogEntry(
                    checkpoint=ModelCheckpointRef(
                        model_id="becruily_roformer_nc",
                        filename="becruily.ckpt",
                        sha256=weights_sha,
                        code_license="MIT",
                        weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
                    ),
                    display_name="Blocked CC-BY-NC",
                    family="becruily",
                    task=ModelTask.VOCAL_SEPARATION,
                )
            )

        src_file = tmp_path / "good_model.onnx"
        src_file.write_bytes(weights_bytes)

        win = MashupMainWindow(
            model_manager=mgr,
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        dlg = win.create_model_manager_dialog(file_picker=lambda _e: src_file)
        try:
            dlg.show()
            qt_app.processEvents()

            # 1. Prominent visible UVR mandatory attribution in banner AND notices
            assert UVR_MANDATORY_CREDIT in dlg.uvr_banner_label.text()
            assert UVR_MANDATORY_CREDIT in dlg.notices_text.toPlainText()

            # 2. Excluded Non-Commercial Audit strictly lists all blocked model families
            exc_families = {
                entry.family.lower()
                for r in range(dlg.excluded_model.rowCount())
                if (entry := dlg.excluded_model.entry_at(r)) is not None
            }
            assert {"htdemucs", "madmom", "becruily", "sucial", "deformer"} <= exc_families
            # None of those blocked families may appear in the installable Track-B catalog
            cat_ids = {
                entry.model_id.lower()
                for r in range(dlg.catalog_model.rowCount())
                if (entry := dlg.catalog_model.entry_at(r)) is not None
            }
            for blocked in ("htdemucs", "madmom", "becruily", "sucial", "deformer"):
                assert not any(blocked in mid for mid in cat_ids)

            # 3. Install valid checkpoint -> SHA-256 VERIFIED_OK
            row = dlg.catalog_model.row_for_model_id("e2e-track-b-mdx")
            assert row is not None
            dlg.catalog_view.selectRow(row)
            assert dlg.install_selected_from_file() is True
            assert (
                dlg.catalog_model.data(
                    dlg.catalog_model.index(row, 0), int(ModelCatalogRole.STATUS_KIND)
                )
                is ModelStatusKind.VERIFIED_OK
            )
            assert dlg.verify_selected_model() is True

            # 4. Tamper on-disk bytes -> verify_selected_model() rejects, quarantines, CORRUPTED
            installed_path = models_dir / custom_entry.filename
            assert installed_path.is_file()
            installed_path.write_bytes(b"tampered-corrupt-weights")
            assert dlg.verify_selected_model() is False
            assert not installed_path.exists()
            assert (
                dlg.catalog_model.data(
                    dlg.catalog_model.index(row, 0), int(ModelCatalogRole.STATUS_KIND)
                )
                is ModelStatusKind.CORRUPTED
            )
        finally:
            dlg.close()
            dlg.deleteLater()
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_closed_loop_spawn_mipmap_ui_isolator_to_live_wgsl_pixels_hpf_mono_save_load_dispose(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path / "app_dirs")
        frames = SR * 4

        # 1. End-to-end WAV -> real spawn BackgroundMipmapWorker -> MemoryMappedMipmap
        tri_audio = _triband_stereo(frames, amp_per_band=0.30)
        wav_path = tmp_path / "triband_live.wav"
        sf.write(wav_path, tri_audio, SR, subtype="FLOAT")
        wav_sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()

        worker = BackgroundMipmapWorker(directory_provider=provider, max_workers=1)
        job = worker.submit(
            source_path=wav_path,
            source_digest=wav_sha,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=SR,
        )
        res = job.result(timeout=30.0)
        assert res.worker_pid != os.getpid()
        mm_tri = res.open_memmap(verify_payload=True)

        track_a = SourceTrackRef(
            track_id="trk-live",
            audio_sha256=wav_sha,
            original_filename=wav_path.name,
            duration_frames=frames,
            sample_rate_hz=SR,
            beat_grid=_make_beat_grid(frames, bpm=128.0),
            key_analysis=_make_key("8A"),
        )
        track_b = _make_track("trk-comp", "companion_vox.wav", duration_frames=frames, camelot="8A")
        clip_live = StemClip(
            clip_id="clip-live",
            track_id="trk-live",
            stem_kind=StemKind.FULL_MIX,
            source_out_frame=frames,
        )
        clip_comp = create_clip_for_track(
            track_b, stem_kind=StemKind.LEAD_VOCALS, clip_id="clip-vox-auto"
        )
        # Auto-100 Hz HPF on vocal clips
        assert clip_comp.isolator.high_pass_enabled is True
        assert clip_comp.isolator.high_pass_hz == pytest.approx(DEFAULT_VOCAL_HPF_HZ)

        manifest = MashupProjectManifest(
            project_id="proj-closed-loop",
            title="Closed Loop UI->WGSL Proof",
            sample_rate_hz=SR,
            master_bpm=128.0,
            master_key=CamelotKey.parse("8A"),
            tracks=(track_a, track_b),
            clips=(clip_live, clip_comp),
        )
        mixer = MashupMixer(sample_rate_hz=SR)
        mixer.add_clip(clip_live, tri_audio, auto_offline_render=False)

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
        try:
            win.register_owned_mipmap(mm_tri)
            win.timeline_widget.bind_track_stem_mipmap("trk-live", StemKind.FULL_MIX, mm_tri)
            win.timeline_widget.bind_track_stem_mipmap("trk-comp", StemKind.LEAD_VOCALS, mm_tri)
            win.show()
            qt_app.processEvents()
            qt_app.processEvents()
            win.timeline_widget.state.viewport = TimelineViewport(
                sample_rate_hz=SR,
                start_frame=0.0,
                frames_per_pixel=400.0,
                viewport_width_px=640.0,
                viewport_height_px=300.0,
                timeline_left_px=132.0,
            )
            win.timeline_widget.controller.set_selected_clip("clip-live")
            win.timeline_widget.clip_selected.emit("clip-live")
            qt_app.processEvents()

            lane0 = win.timeline_widget.state.compute_layout().lanes[0]
            lane1 = win.timeline_widget.state.compute_layout().lanes[1]

            # Prime live QRenderWidget engine and assert fast-path bucket_upload_count invariant
            win.timeline_widget._draw_frame()
            uploads_baseline = win.timeline_widget.gpu_engine.bucket_upload_count
            assert uploads_baseline >= 1

            # Baseline live rendered RGB inside clip-live
            rgba_base = win.timeline_widget.render_offscreen_rgba(width=640, height=300)
            base_r, base_g, base_b = _lane_core_median_rgb(
                rgba_base,
                lane_x=lane0.x,
                lane_y=lane0.y,
                lane_w=lane0.width,
                lane_h=lane0.height,
            )
            assert base_r > 180.0
            assert base_g > 180.0
            assert base_b > 180.0

            # Auto-100 Hz HPF on clip-vox-auto (lane1) visibly attenuates Red vs un-HPF clip-live!
            vox_r, vox_g, vox_b = _lane_core_median_rgb(
                rgba_base,
                lane_x=lane1.x,
                lane_y=lane1.y,
                lane_w=lane1.width,
                lane_h=lane1.height,
            )
            assert vox_r < base_r - 40.0
            assert vox_g > 170.0
            assert vox_b > 170.0

            td = win.transport_dock

            # 2. Click LOW KILL in TransportIsolatorDock -> clip.isolator + live WGSL Red killed!
            td.low_kill_button.click()
            qt_app.processEvents()
            c_lo = win.timeline_widget.state.clip_by_id("clip-live")
            assert c_lo is not None
            assert c_lo.isolator.low_kill is True
            win.timeline_widget._draw_frame()
            assert win.timeline_widget.gpu_engine.bucket_upload_count == uploads_baseline
            rgba_lo = win.timeline_widget.render_offscreen_rgba(width=640, height=300)
            lo_r, lo_g, lo_b = _lane_core_median_rgb(
                rgba_lo, lane_x=lane0.x, lane_y=lane0.y, lane_w=lane0.width, lane_h=lane0.height
            )
            assert lo_r < 25.0
            assert lo_g > 170.0
            assert lo_b > 170.0
            td.low_kill_button.click()
            qt_app.processEvents()

            # 3. Click MID KILL -> Green killed while Red & Blue preserved
            td.mid_kill_button.click()
            qt_app.processEvents()
            c_mi = win.timeline_widget.state.clip_by_id("clip-live")
            assert c_mi is not None
            assert c_mi.isolator.mid_kill is True
            win.timeline_widget._draw_frame()
            assert win.timeline_widget.gpu_engine.bucket_upload_count == uploads_baseline
            rgba_mi = win.timeline_widget.render_offscreen_rgba(width=640, height=300)
            mi_r, mi_g, mi_b = _lane_core_median_rgb(
                rgba_mi, lane_x=lane0.x, lane_y=lane0.y, lane_w=lane0.width, lane_h=lane0.height
            )
            assert mi_g < 25.0
            assert mi_r > 170.0
            assert mi_b > 170.0
            td.mid_kill_button.click()
            qt_app.processEvents()

            # 4. Click HIGH KILL -> Blue killed while Red & Green preserved
            td.high_kill_button.click()
            qt_app.processEvents()
            c_hi = win.timeline_widget.state.clip_by_id("clip-live")
            assert c_hi is not None
            assert c_hi.isolator.high_kill is True
            win.timeline_widget._draw_frame()
            assert win.timeline_widget.gpu_engine.bucket_upload_count == uploads_baseline
            rgba_hi = win.timeline_widget.render_offscreen_rgba(width=640, height=300)
            hi_r, hi_g, hi_b = _lane_core_median_rgb(
                rgba_hi, lane_x=lane0.x, lane_y=lane0.y, lane_w=lane0.width, lane_h=lane0.height
            )
            assert hi_b < 25.0
            assert hi_r > 170.0
            assert hi_g > 170.0
            td.high_kill_button.click()
            qt_app.processEvents()

            # Unkilling restores exact baseline RGB pixels
            rgba_restored = win.timeline_widget.render_offscreen_rgba(width=640, height=300)
            np.testing.assert_array_equal(rgba_restored, rgba_base)

            # 5. Vocal Pocket Carve (-12 dB) dims Green; 100 Hz HPF toggle dims Red; Mute/Solo dim
            td.pocket_carve_slider.setValue(-120)  # -12.0 dB
            qt_app.processEvents()
            rgba_carve = win.timeline_widget.render_offscreen_rgba(width=640, height=300)
            cv_r, cv_g, cv_b = _lane_core_median_rgb(
                rgba_carve, lane_x=lane0.x, lane_y=lane0.y, lane_w=lane0.width, lane_h=lane0.height
            )
            assert cv_g < base_g - 110.0
            assert cv_r > 170.0
            assert cv_b > 170.0
            td.pocket_carve_slider.setValue(0)
            qt_app.processEvents()

            td.hpf_checkbox.setChecked(True)
            qt_app.processEvents()
            rgba_hpf = win.timeline_widget.render_offscreen_rgba(width=640, height=300)
            hp_r, hp_g, hp_b = _lane_core_median_rgb(
                rgba_hpf, lane_x=lane0.x, lane_y=lane0.y, lane_w=lane0.width, lane_h=lane0.height
            )
            assert hp_r < base_r - 40.0
            assert hp_g > 170.0
            assert hp_b > 170.0
            td.hpf_checkbox.setChecked(False)
            qt_app.processEvents()

            td.mute_button.click()
            qt_app.processEvents()
            rgba_mute = win.timeline_widget.render_offscreen_rgba(width=640, height=300)
            mu_r, mu_g, mu_b = _lane_core_median_rgb(
                rgba_mute, lane_x=lane0.x, lane_y=lane0.y, lane_w=lane0.width, lane_h=lane0.height
            )
            assert 45.0 < mu_r < 110.0
            assert 45.0 < mu_g < 110.0
            assert 45.0 < mu_b < 115.0
            td.mute_button.click()
            qt_app.processEvents()

            # Solo clip-live -> clip-live stays bright, non-solo clip-vox-auto dims to ghost
            td.solo_button.click()
            qt_app.processEvents()
            rgba_solo = win.timeline_widget.render_offscreen_rgba(width=640, height=300)
            s0_r, _, _ = _lane_core_median_rgb(
                rgba_solo, lane_x=lane0.x, lane_y=lane0.y, lane_w=lane0.width, lane_h=lane0.height
            )
            _, s1_g, _ = _lane_core_median_rgb(
                rgba_solo, lane_x=lane1.x, lane_y=lane1.y, lane_w=lane1.width, lane_h=lane1.height
            )
            assert s0_r > 180.0
            assert s1_g < 110.0
            td.solo_button.click()
            qt_app.processEvents()

            # 6. Mono Club Check syncs to both manifest and real C++ MashupMixer
            td.mono_check_button.click()
            qt_app.processEvents()
            assert win.manifest.mono_club_check is True
            assert mixer.mono_club_check is True

            # 7. .mashup JSON save/load roundtrip + 3 classes of corrupt rejection preserving state
            proj_path = tmp_path / "closed_loop.mashup"
            saved_manifest = win.manifest
            assert win.save_project(proj_path) is True
            rgba_before_corrupt = win.timeline_widget.render_offscreen_rgba(width=640, height=300)

            # (i) Invalid UTF-8 binary file
            corrupt_bin = tmp_path / "corrupt_binary.mashup"
            corrupt_bin.write_bytes(b"\xff\xfe\xfd\x00\x80not-utf8")
            assert win.open_project(corrupt_bin) is False
            assert "failed to open" in win.statusBar().currentMessage().lower()
            assert win.manifest == saved_manifest
            np.testing.assert_array_equal(
                win.timeline_widget.render_offscreen_rgba(width=640, height=300),
                rgba_before_corrupt,
            )

            # (ii) Malformed JSON
            corrupt_json = tmp_path / "corrupt_json.mashup"
            corrupt_json.write_text("{broken: json", encoding="utf-8")
            assert win.open_project(corrupt_json) is False
            assert win.manifest == saved_manifest

            # (iii) Valid JSON violating contract invariants (BPM > 400 & dangling track_id)
            bad_contract = json.loads(proj_path.read_text(encoding="utf-8"))
            bad_contract["master_bpm"] = 999.0
            bad_contract["clips"][0]["track_id"] = "nonexistent-track-id"
            corrupt_schema = tmp_path / "corrupt_schema.mashup"
            corrupt_schema.write_text(json.dumps(bad_contract), encoding="utf-8")
            assert win.open_project(corrupt_schema) is False
            assert win.manifest == saved_manifest

            # Clean roundtrip reload after new_project()
            win.new_project(title="Temporary Empty")
            assert len(win.manifest.clips) == 0
            assert win.open_project(proj_path) is True
            assert win.manifest == saved_manifest

            # 8. Idempotent dispose() tears down every resource in safe order
            win.start_playback()
            assert bool(win.is_playing) is True
            win.dispose()
            win.dispose()
            assert bool(win.is_disposed) is True
            assert bool(win.is_playing) is False
            assert win.timeline_widget.is_disposed is True
            assert mm_tri.is_closed is True
            assert mixer.is_closed is True
            assert worker.pool.is_closed is True
            assert win.track_store is not None
            assert win.track_store.is_closed is True
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_cli_subprocess_headless_version_paths_demo_screenshot_and_corrupt_project(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
    ) -> None:
        del qt_app
        pixi_bin = shutil.which("pixi")
        assert pixi_bin is not None, "pixi binary must be on PATH for `pixi run app` verification"

        # Strip ALL display & Qt env vars so the subprocess proves true headless self-bootstrap!
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"}
        }

        # 1. `pixi run app --version`
        p_ver = subprocess.run(
            [pixi_bin, "run", "app", "--version"],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert p_ver.returncode == 0, p_ver.stderr
        assert "mashup-studio 0.1.0" in p_ver.stdout

        # 2. `pixi run app --paths`
        p_paths = subprocess.run(
            [pixi_bin, "run", "app", "--paths"],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert p_paths.returncode == 0, p_paths.stderr
        assert LicenseTrack.TRACK_B_PERMISSIVE.value in p_paths.stdout
        assert "data_dir:" in p_paths.stdout
        assert "cache_dir:" in p_paths.stdout
        assert "config_dir:" in p_paths.stdout

        # 3. `pixi run app --headless-check --no-audio --demo --screenshot <tmp.png>`
        shot_png = tmp_path / "app_headless_demo.png"
        p_demo = subprocess.run(
            [
                pixi_bin,
                "run",
                "app",
                "--headless-check",
                "--no-audio",
                "--demo",
                "--screenshot",
                str(shot_png),
            ],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert p_demo.returncode == 0, f"stdout={p_demo.stdout}\nstderr={p_demo.stderr}"
        assert "Headless check passed:" in p_demo.stdout
        assert "Screenshot captured:" in p_demo.stdout
        assert shot_png.is_file()
        assert shot_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # Decode PNG to RGBA array and prove live chromatic RGB waveforms exist in central canvas
        rgba = _qimage_to_rgba_array(shot_png)
        assert rgba.shape == (900, 1440, 4)
        # Central timeline area sits inside left dock (~355px), right dock (~315px), bottom (~195px)
        center = rgba[130:640, 420:1080, :3]
        red_dom = int(np.sum((center[:, :, 0] > 120) & (center[:, :, 0] > center[:, :, 2] + 40)))
        green_dom = int(np.sum((center[:, :, 1] > 120) & (center[:, :, 1] > center[:, :, 0] + 30)))
        blue_dom = int(np.sum((center[:, :, 2] > 120) & (center[:, :, 2] > center[:, :, 0] + 40)))
        assert red_dom > 200, f"Expected chromatic Red waveform pixels in demo PNG, got {red_dom}"
        assert green_dom > 200, (
            f"Expected chromatic Green waveform pixels in demo PNG, got {green_dom}"
        )
        assert blue_dom > 200, (
            f"Expected chromatic Blue waveform pixels in demo PNG, got {blue_dom}"
        )

        # 4. Adversarial CLI test: corrupt binary .mashup exits 2 cleanly with zero traceback
        corrupt_proj = tmp_path / "bad_binary.mashup"
        corrupt_proj.write_bytes(b"\xff\xfe\xfd\x80")
        p_bad = subprocess.run(
            [
                pixi_bin,
                "run",
                "app",
                "--headless-check",
                "--no-audio",
                "--project",
                str(corrupt_proj),
            ],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert p_bad.returncode == 2
        assert "invalid .mashup project manifest" in p_bad.stderr.lower()
        assert "traceback" not in p_bad.stderr.lower()


# ===========================================================================
# Part D: Licensing Track-B Lockfile/AST Audit & Protocol Conformance
# ===========================================================================


class TestTrackBLicenseAndContractsComplianceAudit:
    def test_track_b_lockfile_toml_all_source_ast_imports_and_protocol_conformance(self) -> None:
        banned_packages = (
            set(EXCLUDED_COPYLEFT_PACKAGES)
            | set(EXCLUDED_NONCOMMERCIAL_MODELS)
            | {"pyqt5", "pyqt6", "pyqt", "x264", "x265", "libx264", "libx265"}
        )

        # 1. Audit pixi.toml via tomllib
        toml_data = tomllib.loads((REPO_ROOT / "pixi.toml").read_text(encoding="utf-8"))
        declared_deps = {
            name.lower().replace("_", "-")
            for section in ("dependencies", "pypi-dependencies")
            for name in toml_data.get(section, {})
        }
        for banned in banned_packages:
            assert banned not in declared_deps, f"Banned Track-B dependency in pixi.toml: {banned}"
        ffmpeg_spec = toml_data["dependencies"]["ffmpeg"]
        assert isinstance(ffmpeg_spec, dict)
        assert str(ffmpeg_spec.get("build", "")).startswith("lgpl_")

        # 2. Audit pixi.lock for zero copyleft/PyQt/non-commercial packages & LGPL-only ffmpeg
        lock_text = (REPO_ROOT / "pixi.lock").read_text(encoding="utf-8")
        conda_urls = re.findall(r"conda:\s*(\S+)", lock_text)
        pypi_urls = re.findall(r"pypi:\s*(\S+)", lock_text)
        all_pkg_names: list[str] = []
        ffmpeg_files: list[str] = []
        for url in (*conda_urls, *pypi_urls):
            fname = url.rsplit("/", 1)[-1].lower()
            pkg_stem = re.split(r"[-_][0-9]", fname, maxsplit=1)[0].replace("_", "-")
            all_pkg_names.append(pkg_stem)
            if pkg_stem == "ffmpeg":
                ffmpeg_files.append(fname)

        assert len(all_pkg_names) > 20
        for pkg in all_pkg_names:
            for banned in banned_packages:
                assert pkg != banned, f"Banned Track-B package in pixi.lock: {pkg}"
                assert not pkg.startswith(f"{banned}-"), (
                    f"Banned Track-B package in pixi.lock: {pkg}"
                )
        assert len(ffmpeg_files) >= 2
        for ff in ffmpeg_files:
            assert "lgpl_" in ff, f"FFmpeg build in pixi.lock is not LGPL: {ff}"
            assert "gpl_" not in ff.replace("lgpl_", ""), f"GPL FFmpeg build found: {ff}"

        # 3. AST-audit imports across EVERY src/mashup_studio/*.py module
        src_files = sorted((REPO_ROOT / "src" / "mashup_studio").glob("*.py"))
        assert len(src_files) >= 15
        for py_file in src_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            imported_roots: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported_roots.add(alias.name.split(".")[0].lower())
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_roots.add(node.module.split(".")[0].lower())
            violations = imported_roots & banned_packages
            assert not violations, f"Banned Track-B import(s) in {py_file.name}: {violations}"

        # 4. Runtime Protocol conformance across Phase 5 concrete implementations
        assert isinstance(BesselRgbMipmapBuilder(), MipmapBuilder)
        assert isinstance(AtomicProjectManifestStore(), ProjectManifestStore)
        assert isinstance(PlatformDirectoryProvider(), DirectoryProvider)


# ===========================================================================
# Part E: Goal 2 Slice C Minimap & Tempo-Automation Parity Regressions (H6, H14, L3)
# ===========================================================================


def test_h6_h14_l3_minimap_narrow_lens_pan_ref_offset_tempo_cues_and_events(
    qt_app: QtWidgets.QApplication,
) -> None:
    """H6, H14, L3: Narrow lens pans cleanly, phrases use ref_offset, cues honor tempo_auto."""
    from mashup_studio.contracts import CueKind, CueMarker, TempoAutomationPoint
    from mashup_studio.gui_widgets import TimelineMinimapBar
    from mashup_studio.timeline_state import master_beat_to_timeline_frame

    bar = TimelineMinimapBar()
    bar.resize(400, 28)
    bar.show()
    qt_app.processEvents()
    try:
        total_frames = SR * 120  # 2 minutes
        tempo_auto = (
            TempoAutomationPoint(position_beats=0.0, bpm=120.0),
            TempoAutomationPoint(position_beats=16.0, bpm=180.0),
        )
        # Track 1 has phrases shifted by ref_clip_offset_frames = SR * 20
        track_a = SourceTrackRef(
            track_id="trk-a",
            audio_sha256=_sha("mm-a"),
            original_filename="a.wav",
            duration_frames=total_frames,
            sample_rate_hz=SR,
        )
        track_b = SourceTrackRef(
            track_id="trk-b",
            audio_sha256=_sha("mm-b"),
            original_filename="b.wav",
            duration_frames=total_frames,
            sample_rate_hz=SR,
            phrases=(
                PhraseSegment(
                    label=PhraseLabel.CHORUS,
                    start_seconds=0.0,
                    end_seconds=10.0,
                    start_frame=0,
                    end_frame=SR * 10,
                    start_bar=0,
                    end_bar=5,
                ),
            ),
        )
        cue = CueMarker(
            cue_id="cue-1",
            label="Drop",
            position_beats=32.0,
            kind=CueKind.HOT_CUE,
            color_hex="#00e5ff",
        )
        manifest = MashupProjectManifest(
            project_id="p-mm",
            title="Minimap",
            sample_rate_hz=SR,
            master_bpm=120.0,
            tracks=(track_a, track_b),
            clips=(
                StemClip("c-a", "trk-a", StemKind.FULL_MIX, total_frames),
                StemClip(
                    "c-b",
                    "trk-b",
                    StemKind.VOCALS,
                    total_frames,
                    timeline_offset_frames=SR * 20,
                ),
            ),
            tempo_automation=tempo_auto,
            cue_markers=(cue,),
        )
        # Extreme zoom-in: visible span is only 1 second out of 120s -> lens clamped to 14 px!
        bar.sync_state(
            manifest,
            max_timeline_frames=float(total_frames),
            visible_start_frame=float(SR * 40),
            visible_end_frame=float(SR * 41),
            playhead_frame=SR * 40,
            ref_track_id="trk-b",
            ref_clip_offset_frames=SR * 20,
        )
        x0, x1 = bar._lens_edges_px(bar._track_rect())
        assert (x1 - x0) == pytest.approx(14.0, abs=0.5)

        # H6: Clicking inside the 14px zoomed-in lens MUST enter "move" drag mode (not resize)!
        mid_x = 0.5 * (x0 + x1)
        press_pt = QtCore.QPointF(mid_x, 14.0)
        bar.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                press_pt,
                press_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert bar._drag_mode == "move"

        # L3: Releasing Right button mid-Left-drag must NOT cancel the Left drag!
        bar.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                press_pt,
                press_pt,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert bar._drag_mode == "move"

        # Release Left button -> idle; leaveEvent resets cursor to ArrowCursor
        bar.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                press_pt,
                press_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert bar._drag_mode == "idle"
        bar.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        bar.leaveEvent(QtCore.QEvent(QtCore.QEvent.Type.Leave))
        assert bar.cursor().shape() == QtCore.Qt.CursorShape.ArrowCursor

        # H6 & H14: Render to QImage and verify ref_clip_offset_frames phrase & tempo_auto cue
        assert bar._ref_track_id == "trk-b"
        assert bar._ref_clip_offset_frames == SR * 20
        expected_cue_frame = master_beat_to_timeline_frame(
            32.0, sample_rate_hz=SR, master_bpm=120.0, tempo_automation=tempo_auto
        )
        # First 16 beats at 120 BPM = 8.0s; next 16 beats at 180 BPM = 5.333s -> 13.333s
        assert expected_cue_frame == pytest.approx(SR * (8.0 + 16.0 / 3.0), abs=5.0)
        pm = bar.grab()
        assert pm.width() == 400
        assert pm.height() == 26
    finally:
        bar.close()
        bar.deleteLater()
        qt_app.processEvents()


# ===========================================================================
# Part F: Pass-2 Slice C Regressions (H4, M3, M4, L3, L4)
# ===========================================================================


def test_pass2_h4_bipolar_slider_focus_out_disable_and_standalone_escape(
    qt_app: QtWidgets.QApplication,
) -> None:
    """Pass-2 H4: BipolarDbSlider emits sliderReleased on focusOut/disable & reverts on Escape."""
    from mashup_studio.gui_widgets import BipolarDbSlider

    slider = BipolarDbSlider(default_value=0)
    slider.setRange(-240, 120)
    slider.setValue(-20)
    slider.resize(160, 22)
    slider.show()
    qt_app.processEvents()
    released_count = 0

    def _on_released() -> None:
        nonlocal released_count
        released_count += 1

    slider.sliderReleased.connect(_on_released)
    try:
        # 1. focusOutEvent during Shift fine-drag emits sliderReleased & clears down state
        pt0 = QtCore.QPointF(80.0, 11.0)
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
        assert slider.isSliderDown() is True
        slider.focusOutEvent(QtGui.QFocusEvent(QtCore.QEvent.Type.FocusOut))
        assert slider.isSliderDown() is False
        assert released_count == 1

        # 2. EnabledChange (disable) during Shift fine-drag emits sliderReleased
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
        assert slider.isSliderDown() is True
        slider.setEnabled(False)
        assert slider.isSliderDown() is False
        assert released_count == 2

        # 3. Standalone Escape reverts value to _fine_anchor_val and emits sliderReleased
        slider.setEnabled(True)
        slider.setValue(-20)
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
        pt1 = QtCore.QPointF(110.0, 11.0)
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
        assert slider.value() != -20
        slider.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert slider.value() == -20
        assert slider.isSliderDown() is False
        assert released_count == 3

        # 4. cancel_fine_drag(emit_released=False) suppresses sliderReleased (Escape rollback)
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
        slider.cancel_fine_drag(emit_released=False)
        assert slider.isSliderDown() is False
        assert released_count == 3
    finally:
        slider.close()
        slider.deleteLater()
        qt_app.processEvents()


def test_pass2_m3_l3_musical_semitone_wraparound_and_vocal_formant_lock() -> None:
    """Pass-2 M3 & L3: Modular cent wraparound on +-50c/clamp + mandatory vocal formant lock."""
    from mashup_studio.contracts import PitchShiftSpec
    from mashup_studio.gui_models import (
        HarmonicMatchViewModel,
        _musical_semitone_interval,
        decompose_semitone_and_micro_tuning,
    )

    # M3-a: Exact +150c banker's rounding tie (+50c vs -50c expected_rem)
    hz_tie = 440.0 * (2.0 ** (-1.5 / 12.0))
    for musical_st in (-3, -2, -1, 0, 1, 2, 3):
        st, cents = decompose_semitone_and_micro_tuning(musical_st, hz_tie, 440.0)
        spec = PitchShiftSpec(semitone_interval=st, micro_tuning_cents=cents)
        assert _musical_semitone_interval(spec, hz_tie, 440.0) == musical_st

    # M3-b: Near-clamp extreme detuning (>100c) where semitone_interval clamps at +-12
    hz_flat = 440.0 * (2.0 ** (-1.6 / 12.0))  # +160c compensation
    st_hi, cents_hi = decompose_semitone_and_micro_tuning(11, hz_flat, 440.0)
    assert st_hi == 12
    assert cents_hi == pytest.approx(60.0, abs=0.1)
    assert (
        _musical_semitone_interval(
            PitchShiftSpec(semitone_interval=st_hi, micro_tuning_cents=cents_hi),
            hz_flat,
            440.0,
        )
        == 11
    )
    hz_sharp = 440.0 * (2.0 ** (1.6 / 12.0))  # -160c compensation
    st_lo, cents_lo = decompose_semitone_and_micro_tuning(-11, hz_sharp, 440.0)
    assert st_lo == -12
    assert cents_lo == pytest.approx(-60.0, abs=0.1)
    assert (
        _musical_semitone_interval(
            PitchShiftSpec(semitone_interval=st_lo, micro_tuning_cents=cents_lo),
            hz_sharp,
            440.0,
        )
        == -11
    )

    # Uncompensated clip with 0c still returns raw pitch.semitone_interval
    hz_135 = 440.0 * (2.0 ** (-1.35 / 12.0))
    assert (
        _musical_semitone_interval(
            PitchShiftSpec(semitone_interval=2, micro_tuning_cents=0.0), hz_135, 440.0
        )
        == 2
    )

    # L3: Vocal clip under sharp tuning (470 Hz -> -114c carry) transposed +3 musical st
    # resolves to resolved_st == +2, yet MUST still force formant_preserve=True!
    ckey = CamelotKey.parse("8A")
    sharp_ka = KeyAnalysis(
        primary=KeyCandidate(ckey.canonical_tonic, ckey.mode, ckey, 0.92),
        tuning_frequency_hz=470.0,
        detuning_cents=tuning_offset_cents(470.0, 440.0),
        confidence=0.92,
        first_to_second_relative_strength=0.45,
        profile=KeyProfile.EDMA,
    )
    trk_v = SourceTrackRef(
        track_id="trk-l3-v",
        audio_sha256=_sha("l3-vocal"),
        original_filename="v.wav",
        duration_frames=SR * 4,
        sample_rate_hz=SR,
        key_analysis=sharp_ka,
    )
    clip_v = StemClip(
        clip_id="clip-l3-v",
        track_id="trk-l3-v",
        stem_kind=StemKind.VOCALS,
        source_out_frame=SR * 4,
    )
    m_v = MashupProjectManifest(
        project_id="p-l3",
        title="Vocal Formant L3",
        sample_rate_hz=SR,
        tracks=(trk_v,),
        clips=(clip_v,),
    )
    updated_m = HarmonicMatchViewModel.build_clip_pitch_manifest(
        m_v,
        "clip-l3-v",
        semitone_interval=3,
        formant_preserve=False,
        apply_micro_tuning=True,
    )
    res_clip = updated_m.clips[0]
    assert res_clip.pitch_shift.semitone_interval == 2
    assert res_clip.pitch_shift.formant_preserve is True


def test_pass2_m4_camelot_wheel_blocks_key_click_on_unpitched_drums(
    qt_app: QtWidgets.QApplication,
) -> None:
    """Pass-2 M4: CamelotWheelWidget blocks key_clicked on DRUMS but allows Shift+Click."""
    from mashup_studio.gui_models import HarmonicMatchViewModel
    from mashup_studio.gui_widgets import CamelotWheelWidget

    ckey = CamelotKey.parse("8A")
    ka = KeyAnalysis(
        primary=KeyCandidate(ckey.canonical_tonic, ckey.mode, ckey, 0.9),
        tuning_frequency_hz=440.0,
        detuning_cents=0.0,
        confidence=0.9,
        first_to_second_relative_strength=0.4,
        profile=KeyProfile.EDMA,
    )
    trk = SourceTrackRef(
        track_id="trk-m4",
        audio_sha256=_sha("m4-drums"),
        original_filename="d.wav",
        duration_frames=SR * 4,
        sample_rate_hz=SR,
        key_analysis=ka,
    )
    drum_clip = StemClip("c-drums", "trk-m4", StemKind.DRUMS, SR * 4)
    vox_clip = StemClip("c-vox", "trk-m4", StemKind.VOCALS, SR * 4)
    manifest = MashupProjectManifest(
        project_id="p-m4",
        title="M4 Wheel",
        sample_rate_hz=SR,
        master_key=CamelotKey.parse("8A"),
        tracks=(trk,),
        clips=(drum_clip, vox_clip),
    )

    wheel = CamelotWheelWidget()
    wheel.resize(180, 180)
    wheel.show()
    qt_app.processEvents()
    key_clicks: list[CamelotKey] = []
    master_clicks: list[CamelotKey] = []
    wheel.key_clicked.connect(key_clicks.append)
    wheel.master_key_clicked.connect(master_clicks.append)
    try:
        drum_state = HarmonicMatchViewModel.compute_for_manifest(manifest, "c-drums")
        assert drum_state.is_unpitched is True
        wheel.set_badge_state(drum_state)

        center, r_outer, r_mid, _r_inner = wheel._wheel_geometry()
        target_key = CamelotKey.parse("12B")
        click_pt = wheel._sector_point(target_key, 0.5 * (r_mid + r_outer), center)
        assert wheel.hit_test_key(click_pt) == target_key

        # Plain click on unpitched DRUMS must NOT emit key_clicked
        wheel.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                click_pt,
                click_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert key_clicks == []
        assert master_clicks == []

        # Shift+Click STILL emits master_key_clicked even on unpitched DRUMS!
        wheel.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                click_pt,
                click_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.ShiftModifier,
            )
        )
        assert key_clicks == []
        assert master_clicks == [target_key]

        # Pitched clip emits key_clicked normally
        vox_state = HarmonicMatchViewModel.compute_for_manifest(manifest, "c-vox")
        assert vox_state.is_unpitched is False
        wheel.set_badge_state(vox_state)
        wheel.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                click_pt,
                click_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert key_clicks == [target_key]
    finally:
        wheel.close()
        wheel.deleteLater()
        qt_app.processEvents()


def test_pass2_l4_minimap_fallback_phrase_offset_and_right_lens_bounds(
    qt_app: QtWidgets.QApplication,
) -> None:
    """Pass-2 L4: Minimap never applies mismatched ref_clip_offset and clamps zoomed right lens."""
    from mashup_studio.gui_widgets import TimelineMinimapBar

    bar = TimelineMinimapBar()
    bar.resize(400, 28)
    bar.show()
    qt_app.processEvents()
    try:
        total_frames = SR * 100
        # Track A has NO phrases and sits at offset SR * 50; Track B has a CHORUS at [0..SR*20]
        trk_a = SourceTrackRef(
            track_id="trk-l4-a",
            audio_sha256=_sha("l4-a"),
            original_filename="a.wav",
            duration_frames=total_frames,
            sample_rate_hz=SR,
        )
        trk_b = SourceTrackRef(
            track_id="trk-l4-b",
            audio_sha256=_sha("l4-b"),
            original_filename="b.wav",
            duration_frames=total_frames,
            sample_rate_hz=SR,
            phrases=(
                PhraseSegment(
                    label=PhraseLabel.CHORUS,
                    start_seconds=0.0,
                    end_seconds=20.0,
                    start_frame=0,
                    end_frame=SR * 20,
                    start_bar=0,
                    end_bar=10,
                ),
            ),
        )
        manifest = MashupProjectManifest(
            project_id="p-l4",
            title="Minimap L4",
            sample_rate_hz=SR,
            tracks=(trk_a, trk_b),
            clips=(
                StemClip(
                    "c-l4-a",
                    "trk-l4-a",
                    StemKind.FULL_MIX,
                    total_frames,
                    timeline_offset_frames=SR * 50,
                ),
                StemClip(
                    "c-l4-b",
                    "trk-l4-b",
                    StemKind.VOCALS,
                    total_frames,
                    timeline_offset_frames=0,
                ),
            ),
        )
        # Zoom tightly into the far right edge [99s..100s] with ref_track_id pointing to trk-l4-a!
        bar.sync_state(
            manifest,
            max_timeline_frames=float(total_frames),
            visible_start_frame=float(SR * 99),
            visible_end_frame=float(total_frames),
            playhead_frame=SR * 99,
            ref_track_id="trk-l4-a",
            ref_clip_offset_frames=SR * 50,
        )
        tr = bar._track_rect()
        x0, x1 = bar._lens_edges_px(tr)
        assert x0 >= tr.left() - 1e-6
        assert x1 <= tr.right() + 1e-6
        assert (x1 - x0) == pytest.approx(14.0, abs=0.1)

        # Render and verify Track B's fallback CHORUS phrase sits at [0..20s] (left), NOT [50..70s]
        img = bar.grab().toImage()
        phrase_y = round(tr.top() + 4.0)
        x_10s = round(bar._frame_to_x(float(SR * 10), tr))
        x_60s = round(bar._frame_to_x(float(SR * 60), tr))
        col_10s = img.pixelColor(x_10s, phrase_y)
        col_60s = img.pixelColor(x_60s, phrase_y)
        # CHORUS color is brighter than dark trough #080B11 at 10s; 60s stays dark trough!
        assert (col_10s.red() + col_10s.green() + col_10s.blue()) > 120
        assert (col_60s.red() + col_60s.green() + col_60s.blue()) < 70

        # Also verify zoomed-in left edge keeps full 14px width strictly within [tr.left, tr.right]
        bar.sync_state(
            manifest,
            max_timeline_frames=float(total_frames),
            visible_start_frame=0.0,
            visible_end_frame=float(SR),
            playhead_frame=0,
            ref_track_id="trk-l4-a",
            ref_clip_offset_frames=SR * 50,
        )
        lx0, lx1 = bar._lens_edges_px(tr)
        assert lx0 >= tr.left() - 1e-6
        assert lx1 <= tr.right() + 1e-6
        assert (lx1 - lx0) == pytest.approx(14.0, abs=0.1)
    finally:
        bar.close()
        bar.deleteLater()
        qt_app.processEvents()


# ===========================================================================
# Part G: Pass-3 Slice C Regressions (HIGH-2, MEDIUM-2)
# ===========================================================================


def test_pass3_high2_bipolar_slider_non_shift_handle_drag_abort(
    qt_app: QtWidgets.QApplication,
) -> None:
    """Pass-3 HIGH-2: Non-Shift handle drag + Escape/focusOut/disable aborts Qt6 pressedControl."""
    from mashup_studio.gui_widgets import BipolarDbSlider

    slider = BipolarDbSlider(default_value=0)
    slider.setRange(-240, 120)
    slider.setValue(0)
    slider.resize(160, 22)
    slider.show()
    qt_app.processEvents()

    released_count = 0
    value_changes: list[int] = []

    def _on_released() -> None:
        nonlocal released_count
        released_count += 1

    slider.sliderReleased.connect(_on_released)
    slider.valueChanged.connect(value_changes.append)

    def _handle_center() -> QtCore.QPointF:
        opt = QtWidgets.QStyleOptionSlider()
        slider.initStyleOption(opt)
        rect = slider.style().subControlRect(
            QtWidgets.QStyle.ComplexControl.CC_Slider,
            opt,
            QtWidgets.QStyle.SubControl.SC_SliderHandle,
            slider,
        )
        return QtCore.QPointF(rect.center())

    try:
        # 1. Non-Shift handle drag + Escape reverts to _drag_start_val and stops subsequent moves
        pt0 = _handle_center()
        slider.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pt0,
                pt0,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert slider.isSliderDown() is True
        move1 = QtCore.QPointF(pt0.x() + 30.0, pt0.y())
        slider.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                move1,
                move1,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert slider.value() != 0
        slider.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert slider.value() == 0
        assert slider.isSliderDown() is False
        assert released_count == 1
        value_changes.clear()
        stale_move = QtCore.QPointF(pt0.x() - 40.0, pt0.y())
        slider.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                stale_move,
                stale_move,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert slider.value() == 0
        assert value_changes == []

        # 2. Non-Shift handle drag + focusOut aborts pressedControl cleanly
        pt1 = _handle_center()
        slider.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pt1,
                pt1,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        move2 = QtCore.QPointF(pt1.x() - 35.0, pt1.y())
        slider.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                move2,
                move2,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        v_at_focus_out = slider.value()
        assert v_at_focus_out != 0
        slider.focusOutEvent(QtGui.QFocusEvent(QtCore.QEvent.Type.FocusOut))
        assert slider.isSliderDown() is False
        assert released_count == 2
        value_changes.clear()
        slider.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(pt1.x() + 25.0, pt1.y()),
                QtCore.QPointF(pt1.x() + 25.0, pt1.y()),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert slider.value() == v_at_focus_out
        assert value_changes == []

        # 3. Non-Shift handle drag + disable + re-enable aborts pressedControl cleanly
        slider.setValue(0)
        pt2 = _handle_center()
        slider.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pt2,
                pt2,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        move3 = QtCore.QPointF(pt2.x() - 25.0, pt2.y())
        slider.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                move3,
                move3,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        v_at_disable = slider.value()
        assert v_at_disable != 0
        slider.setEnabled(False)
        assert slider.isSliderDown() is False
        assert released_count == 3
        slider.setEnabled(True)
        value_changes.clear()
        slider.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(pt2.x() + 30.0, pt2.y()),
                QtCore.QPointF(pt2.x() + 30.0, pt2.y()),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert slider.value() == v_at_disable
        assert value_changes == []

        # 4. cancel_fine_drag(emit_released=False) suppresses release AND clears pressedControl
        slider.setValue(0)
        pt3 = _handle_center()
        slider.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pt3,
                pt3,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        move4 = QtCore.QPointF(pt3.x() + 20.0, pt3.y())
        slider.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                move4,
                move4,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        v_cancelled = slider.value()
        slider.cancel_fine_drag(emit_released=False)
        assert slider.isSliderDown() is False
        assert released_count == 3
        value_changes.clear()
        slider.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(pt3.x() - 35.0, pt3.y()),
                QtCore.QPointF(pt3.x() - 35.0, pt3.y()),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert slider.value() == v_cancelled
        assert value_changes == []
    finally:
        slider.close()
        slider.deleteLater()
        qt_app.processEvents()


def test_pass3_medium2_musical_semitone_untouched_415_2hz_clip() -> None:
    """Pass-3 MEDIUM-2: Untouched 8A clip at 415.2 Hz is NOT misclassified as -1 st (1A)."""
    from mashup_studio.contracts import PitchShiftSpec
    from mashup_studio.gui_models import (
        HarmonicMatchViewModel,
        _musical_semitone_interval,
        decompose_semitone_and_micro_tuning,
    )

    k8a = CamelotKey.parse("8A")
    ka_415 = KeyAnalysis(
        primary=KeyCandidate(k8a.canonical_tonic, k8a.mode, k8a, 0.94),
        tuning_frequency_hz=415.2,
        detuning_cents=tuning_offset_cents(415.2, 440.0),
        confidence=0.94,
        first_to_second_relative_strength=0.5,
        profile=KeyProfile.EDMA,
    )
    trk = SourceTrackRef(
        track_id="trk-415",
        audio_sha256=_sha("tuning-415-2"),
        original_filename="baroque_415_2hz.wav",
        duration_frames=SR * 4,
        sample_rate_hz=SR,
        key_analysis=ka_415,
    )
    clip = StemClip(
        clip_id="clip-415",
        track_id="trk-415",
        stem_kind=StemKind.VOCALS,
        source_out_frame=SR * 4,
    )
    manifest = MashupProjectManifest(
        project_id="p-415",
        title="415.2 Hz Untouched",
        sample_rate_hz=SR,
        master_key=k8a,
        tracks=(trk,),
        clips=(clip,),
    )
    badge = HarmonicMatchViewModel.compute_for_manifest(manifest, "clip-415")
    assert badge.current_semitone_shift == 0
    assert badge.current_landed_key == k8a
    assert badge.is_currently_compatible is True

    # Also verify untouched sharp clip near +100c (466.3 Hz) is not misclassified
    assert _musical_semitone_interval(PitchShiftSpec(), 466.3, 440.0) == 0

    # Compensated clips at 415.2 Hz STILL recover their exact musical semitone interval!
    for musical_st in (-2, -1, 0, 1, 2):
        st, cents = decompose_semitone_and_micro_tuning(musical_st, 415.2, 440.0)
        spec = PitchShiftSpec(semitone_interval=st, micro_tuning_cents=cents)
        assert _musical_semitone_interval(spec, 415.2, 440.0) == musical_st


def test_pass4_bipolar_slider_secondary_button_and_middle_button_escape(
    qt_app: QtWidgets.QApplication,
) -> None:
    """Pass-4 #3: RightButton during Shift-drag doesn't wedge; MiddleButton records pre-drag val."""
    from mashup_studio.gui_widgets import BipolarDbSlider

    slider = BipolarDbSlider(default_value=0)
    slider.setRange(-960, 120)
    slider.setValue(-200)
    slider.resize(160, 22)
    slider.show()
    qt_app.processEvents()

    released = 0

    def _on_rel() -> None:
        nonlocal released
        released += 1

    slider.sliderReleased.connect(_on_rel)
    try:
        pt = QtCore.QPointF(80.0, 11.0)
        # 3a: Shift+LeftButton drag + stray RightButton press -> LeftButton release still finishes!
        slider.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pt,
                pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.ShiftModifier,
            )
        )
        assert slider.isSliderDown() is True
        assert slider._fine_anchor_x is not None
        slider.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pt,
                pt,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.LeftButton | QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.KeyboardModifier.ShiftModifier,
            )
        )
        assert slider._fine_anchor_x is not None
        slider.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pt,
                pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.ShiftModifier,
            )
        )
        assert slider.isSliderDown() is False
        assert released == 1

        # 3b: MiddleButton press records _drag_start_val == -200 so Escape restores -200 (not 0)
        slider.setValue(-200)
        left_pt = QtCore.QPointF(20.0, 11.0)
        slider.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                left_pt,
                left_pt,
                QtCore.Qt.MouseButton.MiddleButton,
                QtCore.Qt.MouseButton.MiddleButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert slider._drag_start_val == -200
        if slider.isSliderDown():
            slider.keyPressEvent(
                QtGui.QKeyEvent(
                    QtCore.QEvent.Type.KeyPress,
                    QtCore.Qt.Key.Key_Escape,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            assert slider.value() == -200
            assert slider.isSliderDown() is False
    finally:
        slider.close()
        slider.deleteLater()
        qt_app.processEvents()


def test_goal1_command_palette_category_chips_and_empty_nav_safety(
    qt_app: QtWidgets.QApplication,
) -> None:
    """Verify Command Palette category filter chips, Tab cycling, and empty-match arrow safety."""
    from mashup_studio.gui_widgets import CommandPaletteItem, StudioCommandPaletteDialog

    ran: list[str] = []
    cmds = (
        CommandPaletteItem("cmd.play", "Play Mashup", "Transport", lambda: ran.append("play")),
        CommandPaletteItem("cmd.split", "Split Key", "Harmony", lambda: ran.append("split")),
        CommandPaletteItem("cmd.zoom", "Zoom Fit", "Timeline", lambda: ran.append("zoom")),
    )
    dlg = StudioCommandPaletteDialog(cmds)
    try:
        assert dlg.active_category == "All"
        assert len(dlg.visible_command_ids()) == 3

        # Tab cycles category filter chip from All -> Transport -> Harmony
        dlg.eventFilter(
            dlg.search_edit,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Tab,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        assert dlg.active_category == "Transport"
        assert dlg.visible_command_ids() == ("cmd.play",)

        # Empty match query: Down/Up arrows never raise IndexError
        dlg.search_edit.setText("zzzz_nonexistent_command")
        qt_app.processEvents()
        assert dlg.visible_command_ids() == ()
        dlg.eventFilter(
            dlg.search_edit,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Down,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        dlg.eventFilter(
            dlg.search_edit,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Up,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        assert dlg.execute_selected() is False
        assert ran == []
    finally:
        dlg.close()
        dlg.deleteLater()
        qt_app.processEvents()


def test_goal2_slice_c_isolator_curve_backtab_and_catalog_set_manager(
    qt_app: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    """Goal 2 Slice C (#1, #3 standalone, #6, #8, #15): EQ curve guards, Backtab, set_manager."""
    from mashup_studio.gui_models import ModelCatalogTableModel
    from mashup_studio.gui_widgets import (
        CommandPaletteItem,
        IsolatorCurveWidget,
        StudioCommandPaletteDialog,
    )
    from mashup_studio.model_manager import (
        RECOMMENDED_PACK_MODEL_IDS,
        ModelManager,
        ModelVerificationResult,
    )

    # ---- #1, #3 standalone, #6: IsolatorCurveWidget drag cancellation & safety ----
    curve = IsolatorCurveWidget()
    curve.resize(200, 120)
    curve.show()
    qt_app.processEvents()
    try:
        finished_count = 0
        cancelled_count = 0
        kill_toggles: list[str] = []
        gain_changes: list[tuple[str, float, bool]] = []

        def _on_fin() -> None:
            nonlocal finished_count
            finished_count += 1

        def _on_can() -> None:
            nonlocal cancelled_count
            cancelled_count += 1

        def _on_gain(band: str, db: float, commit: bool) -> None:
            gain_changes.append((band, db, commit))
            iso_cur = curve.isolator
            if band == "low":
                curve.set_isolator(
                    replace(
                        iso_cur,
                        low_gain_db=db,
                        low_kill=False if (commit or abs(db) > 0.0) else iso_cur.low_kill,
                    ),
                    has_clip=True,
                )

        def _on_kill(band: str) -> None:
            kill_toggles.append(band)
            iso_cur = curve.isolator
            if band == "low":
                curve.set_isolator(replace(iso_cur, low_kill=not iso_cur.low_kill), has_clip=True)

        curve.band_drag_finished.connect(_on_fin)
        curve.band_drag_cancelled.connect(_on_can)
        curve.band_gain_changed.connect(_on_gain)
        curve.band_kill_toggled.connect(_on_kill)

        def _drag_band() -> str | None:
            return curve.active_drag_band

        def _iso() -> IsolatorSettings:
            return curve.isolator

        start_iso = IsolatorSettings(low_gain_db=-3.0, low_kill=True)
        curve.set_isolator(start_iso, has_clip=True)
        low_pt = next(s[6] for s in curve._band_node_specs(curve._plot_rect()) if s[0] == "low")

        # Start left-button drag on killed Low band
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
        assert _drag_band() == "low"

        # #6: Right-click during active drag must be ignored (zero kill_toggled emissions!)
        curve.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                low_pt,
                low_pt,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert kill_toggles == []
        assert _drag_band() == "low"

        # Drag upward -> clears kill & changes gain
        up_pt = QtCore.QPointF(low_pt.x(), low_pt.y() - 20.0)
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
        assert _iso().low_kill is False
        assert _iso().low_gain_db != -3.0

        # #3 standalone: Escape restores BOTH initial dB AND initial Full-Kill, emits cancelled only
        curve.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _drag_band() is None
        assert cancelled_count == 1
        assert finished_count == 0
        assert _iso().low_gain_db == pytest.approx(-3.0, abs=1e-4)
        assert _iso().low_kill is True

        # #1: set_isolator(..., has_clip=False) mid-drag emits band_drag_finished & clears drag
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
        assert _drag_band() == "low"
        curve.set_isolator(IsolatorSettings(), has_clip=False)
        assert _drag_band() is None
        assert finished_count == 1

        # #1: changeEvent (disable) mid-drag emits band_drag_finished
        curve.set_isolator(IsolatorSettings(), has_clip=True)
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
        assert _drag_band() == "low"
        curve.setEnabled(False)
        qt_app.processEvents()
        assert _drag_band() is None
        assert finished_count == 2
        curve.setEnabled(True)

        # #1: hideEvent mid-drag emits band_drag_finished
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
        assert _drag_band() == "low"
        curve.hide()
        qt_app.processEvents()
        assert _drag_band() is None
        assert finished_count == 3

        # #1: cancel_active_drag(emit_finished=False) suppresses finish emission
        curve.show()
        qt_app.processEvents()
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
        curve.cancel_active_drag(emit_finished=False)
        assert _drag_band() is None
        assert finished_count == 3
    finally:
        curve.close()
        curve.deleteLater()
        qt_app.processEvents()

    # ---- #8: StudioCommandPaletteDialog Key_Backtab cycles categories backward ----
    cmds = (
        CommandPaletteItem("cmd.play", "Play Mashup", "Transport", lambda: None),
        CommandPaletteItem("cmd.split", "Split Key", "Harmony", lambda: None),
        CommandPaletteItem("cmd.zoom", "Zoom Fit", "Timeline", lambda: None),
    )
    dlg = StudioCommandPaletteDialog(cmds)
    try:
        assert dlg.active_category == "All"
        # Key_Backtab (as emitted by Qt on real desktops for Shift+Tab) wraps All -> Timeline
        assert (
            dlg.eventFilter(
                dlg.search_edit,
                QtGui.QKeyEvent(
                    QtCore.QEvent.Type.KeyPress,
                    QtCore.Qt.Key.Key_Backtab,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                ),
            )
            is True
        )
        assert dlg.active_category == "Timeline"
        # Shift+Key_Tab also cycles backward Timeline -> Harmony
        assert (
            dlg.eventFilter(
                dlg.search_edit,
                QtGui.QKeyEvent(
                    QtCore.QEvent.Type.KeyPress,
                    QtCore.Qt.Key.Key_Tab,
                    QtCore.Qt.KeyboardModifier.ShiftModifier,
                ),
            )
            is True
        )
        assert dlg.active_category == "Harmony"
    finally:
        dlg.close()
        dlg.deleteLater()
        qt_app.processEvents()

    # ---- #15: ModelCatalogTableModel.set_manager clears caches on models_dir change ----
    dir_a = tmp_path / "models_a"
    dir_b = tmp_path / "models_b"
    dir_a.mkdir()
    dir_b.mkdir()
    mgr_a = ModelManager(models_dir=dir_a)
    mgr_b = ModelManager(models_dir=dir_b)
    cat_model = ModelCatalogTableModel(mgr_a)
    target_mid = RECOMMENDED_PACK_MODEL_IDS[0]
    cat_model.mark_model_status(
        target_mid,
        ModelStatusKind.CORRUPTED,
        result=ModelVerificationResult(
            model_id=target_mid,
            path=dir_a / "fake.onnx",
            installed=False,
            expected_sha256="0" * 64,
            actual_sha256="f" * 64,
            verified=False,
            quarantined_path=dir_a / "fake.onnx.corrupted",
        ),
    )
    assert cat_model.status_for_model(target_mid) is ModelStatusKind.CORRUPTED
    cat_model.set_manager(mgr_b)
    assert cat_model.status_for_model(target_mid) is ModelStatusKind.NOT_INSTALLED
    assert cat_model._results == {}
    assert cat_model._verified_fingerprints == {}


def test_pass2_slice_c_catalog_clear_minimap_solo_and_palette_focus(
    qt_app: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    """Verify Pass-2 Slice C fixes #3, #5, and #6 (stale error clear, minimap solo, palette)."""
    from mashup_studio.gui_models import ModelCatalogTableModel
    from mashup_studio.gui_widgets import (
        CommandPaletteItem,
        StudioCommandPaletteDialog,
        TimelineMinimapBar,
    )
    from mashup_studio.model_manager import (
        RECOMMENDED_PACK_MODEL_IDS,
        ModelManager,
        ModelVerificationResult,
    )

    # ---- #3: mark_model_status(..., result=None) clears stale error unless CORRUPTED ----
    models_dir = tmp_path / "models_clear_err"
    models_dir.mkdir()
    mgr = ModelManager(models_dir=models_dir)
    cat_model = ModelCatalogTableModel(mgr)
    mid = RECOMMENDED_PACK_MODEL_IDS[0]
    row = cat_model.row_for_model_id(mid)
    assert row is not None
    idx = cat_model.index(row, 0)

    bad_res = ModelVerificationResult(
        model_id=mid,
        path=models_dir / "bad.onnx",
        installed=False,
        expected_sha256="0" * 64,
        actual_sha256="f" * 64,
        verified=False,
        quarantined_path=models_dir / "bad.onnx.corrupt",
        error="SHA-256 digest mismatch",
    )
    cat_model.mark_model_status(mid, ModelStatusKind.CORRUPTED, result=bad_res)
    tip_corrupt = cat_model.data(idx, int(QtCore.Qt.ItemDataRole.ToolTipRole))
    assert isinstance(tip_corrupt, str)
    assert "Last Error: SHA-256 digest mismatch" in tip_corrupt
    assert cat_model.data(idx, int(ModelCatalogRole.VERIFICATION_RESULT)) is bad_res

    # Re-marking CORRUPTED without a new result retains the quarantine/error details
    cat_model.mark_model_status(mid, ModelStatusKind.CORRUPTED)
    assert cat_model.data(idx, int(ModelCatalogRole.VERIFICATION_RESULT)) is bad_res

    # Recovering to VERIFIED_OK clears stale verification result & Last Error tooltip
    cat_model.mark_model_status(mid, ModelStatusKind.VERIFIED_OK)
    assert cat_model.data(idx, int(ModelCatalogRole.VERIFICATION_RESULT)) is None
    tip_ok = cat_model.data(idx, int(QtCore.Qt.ItemDataRole.ToolTipRole))
    assert isinstance(tip_ok, str)
    assert "Last Error:" not in tip_ok

    # Transitioning to NOT_INSTALLED also clears stale error result
    cat_model.mark_model_status(mid, ModelStatusKind.CORRUPTED, result=bad_res)
    cat_model.mark_model_status(mid, ModelStatusKind.NOT_INSTALLED)
    assert cat_model.data(idx, int(ModelCatalogRole.VERIFICATION_RESULT)) is None

    # ---- #5: TimelineMinimapBar dims non-soloed clips consistently with muted clips ----
    sr = DEFAULT_SAMPLE_RATE_HZ
    trk = SourceTrackRef(
        track_id="trk-mm-solo",
        audio_sha256="c" * 64,
        original_filename="Solo_Check.wav",
        duration_frames=sr * 10,
        sample_rate_hz=sr,
    )

    def _render_minimap_row_luma(
        *,
        c0_solo: bool,
        c1_muted: bool,
    ) -> tuple[float, float]:
        c0 = StemClip(
            clip_id="c0",
            track_id=trk.track_id,
            stem_kind=StemKind.VOCALS,
            source_in_frame=0,
            source_out_frame=sr * 10,
            timeline_offset_frames=0,
            solo=c0_solo,
            muted=False,
        )
        c1 = StemClip(
            clip_id="c1",
            track_id=trk.track_id,
            stem_kind=StemKind.DRUMS,
            source_in_frame=0,
            source_out_frame=sr * 10,
            timeline_offset_frames=0,
            solo=False,
            muted=c1_muted,
        )
        manifest = MashupProjectManifest(
            project_id="proj-mm-solo",
            title="Solo Minimap Test",
            sample_rate_hz=sr,
            tracks=(trk,),
            clips=(c0, c1),
        )
        bar = TimelineMinimapBar()
        try:
            bar.resize(320, 26)
            bar.sync_state(
                manifest,
                max_timeline_frames=float(sr * 10),
                visible_start_frame=0.0,
                visible_end_frame=float(sr * 10),
                playhead_frame=0,
            )
            img = QtGui.QImage(bar.size(), QtGui.QImage.Format.Format_ARGB32)
            img.fill(QtCore.Qt.GlobalColor.transparent)
            bar.render(img)
            # Sample horizontal center of track rect (away from lens edges & playhead)
            tr = bar._track_rect()
            sample_x = round(tr.center().x())
            clip_area_top = tr.top() + 8.0
            clip_area_h = max(6.0, tr.height() - 10.0)
            y0 = round(clip_area_top + 1.5)
            y1 = round(clip_area_top + (clip_area_h / 2.0) + 1.5)
            p0 = img.pixelColor(sample_x, y0)
            p1 = img.pixelColor(sample_x, y1)
            l0 = 0.2126 * p0.red() + 0.7152 * p0.green() + 0.0722 * p0.blue()
            l1 = 0.2126 * p1.red() + 0.7152 * p1.green() + 0.0722 * p1.blue()
            return (l0, l1)
        finally:
            bar.close()
            bar.deleteLater()

    l0_active, l1_active = _render_minimap_row_luma(c0_solo=False, c1_muted=False)
    l0_solo, l1_dimmed_by_solo = _render_minimap_row_luma(c0_solo=True, c1_muted=False)
    _l0_ref, l1_explicit_muted = _render_minimap_row_luma(c0_solo=False, c1_muted=True)
    # Soloed clip stays full brightness; non-soloed clip dims to match explicit mute brightness
    assert l0_solo == pytest.approx(l0_active, abs=1.0)
    assert l1_dimmed_by_solo < l1_active - 5.0
    assert l1_dimmed_by_solo == pytest.approx(l1_explicit_muted, abs=1.0)

    # ---- #6: StudioCommandPaletteDialog list widget never steals focus from search_edit ----
    cmds = (
        CommandPaletteItem("cmd.enabled", "Enabled Action", "Transport", lambda: None),
        CommandPaletteItem(
            "cmd.disabled", "Disabled Action", "Harmony", lambda: None, enabled=False
        ),
    )
    dlg = StudioCommandPaletteDialog(cmds)
    try:
        dlg.show()
        qt_app.processEvents()
        assert dlg.list_widget.focusPolicy() == QtCore.Qt.FocusPolicy.NoFocus
        dlg.search_edit.setFocus()
        qt_app.processEvents()
        # Click the disabled row inside the list viewport
        disabled_item = dlg.list_widget.item(1)
        assert disabled_item is not None
        item_rect = dlg.list_widget.visualItemRect(disabled_item)
        pt = QtCore.QPointF(item_rect.center())
        QtWidgets.QApplication.sendEvent(
            dlg.list_widget.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pt,
                pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        QtWidgets.QApplication.sendEvent(
            dlg.list_widget.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pt,
                pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        qt_app.processEvents()
        assert dlg.executed_command_id is None
        assert dlg.list_widget.hasFocus() is False
        assert dlg.focusWidget() is dlg.search_edit
    finally:
        dlg.close()
        dlg.deleteLater()
        qt_app.processEvents()

    # ---- Pass-3 #4: ModelCatalogTableModel clears stale _results across refresh & transitions ----
    mgr2 = ModelManager(models_dir=tmp_path / "models_p3", include_builtin_catalog=True)
    cat2 = ModelCatalogTableModel(mgr2)
    ent2 = mgr2.get_entry(RECOMMENDED_PACK_MODEL_IDS[0])
    model_file = mgr2.models_dir / ent2.filename
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_bytes(b"corrupt-bytes")
    cat2.refresh_from_manager()
    bad_res = ModelVerificationResult(
        model_id=ent2.model_id,
        path=model_file,
        expected_sha256=ent2.sha256,
        actual_sha256="0" * 64,
        installed=True,
        verified=False,
        error="SHA-256 digest mismatch",
    )
    cat2.mark_model_status(ent2.model_id, ModelStatusKind.CORRUPTED, result=bad_res)
    row2 = cat2.row_for_model_id(ent2.model_id)
    assert row2 is not None
    assert cat2.data(cat2.index(row2, 0), int(ModelCatalogRole.VERIFICATION_RESULT)) == bad_res
    # Delete file & refresh_from_manager -> status becomes NOT_INSTALLED and stale error clears
    model_file.unlink()
    cat2.refresh_from_manager()
    assert cat2.status_for_model(ent2.model_id) is ModelStatusKind.NOT_INSTALLED
    assert cat2.data(cat2.index(row2, 0), int(ModelCatalogRole.VERIFICATION_RESULT)) is None
    # VERIFIED_OK (verified=True) -> CORRUPTED (result=None) clears stale verified=True result
    ok_res = ModelVerificationResult(
        model_id=ent2.model_id,
        path=model_file,
        expected_sha256=ent2.sha256,
        actual_sha256=ent2.sha256,
        installed=True,
        verified=True,
    )
    cat2.mark_model_status(ent2.model_id, ModelStatusKind.VERIFIED_OK, result=ok_res)
    cat2.mark_model_status(ent2.model_id, ModelStatusKind.CORRUPTED)
    assert cat2.data(cat2.index(row2, 0), int(ModelCatalogRole.VERIFICATION_RESULT)) is None


def test_studio_combo_box_collapses_after_selection_and_blocks_closed_wheel(
    qt_app: QtWidgets.QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """StudioComboBox collapses cleanly after every selection, widens popups, and guards wheel."""
    from mashup_studio.gui_widgets import StudioComboBox

    host = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(host)
    combo = StudioComboBox(host)
    combo.setFixedWidth(110)
    combo.addItem("Short", 0)
    combo.addItem("Kim Mel-Band RoFormer (Vocals — SOTA) · 953 MB", 1)
    combo.addItem("SCNet 4-Stem (MIT) · 52 MB", 2)
    lay.addWidget(combo)
    host.resize(260, 100)
    host.show()
    qt_app.processEvents()

    activated_rows: list[int] = []
    activated_texts: list[str] = []
    hide_count = 0
    orig_hide = combo.hidePopup

    def _counting_hide() -> None:
        nonlocal hide_count
        hide_count += 1
        orig_hide()

    monkeypatch.setattr(combo, "hidePopup", _counting_hide)
    combo.activated.connect(activated_rows.append)
    combo.textActivated.connect(activated_texts.append)

    def _is_open() -> bool:
        return combo.is_popup_open

    try:
        # 1. Closed wheelEvent is ignored so scrolling docks/dialogs never changes selection
        wheel_ev = QtGui.QWheelEvent(
            QtCore.QPointF(20.0, 12.0),
            QtCore.QPointF(20.0, 12.0),
            QtCore.QPoint(0, 0),
            QtCore.QPoint(0, -120),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        combo.wheelEvent(wheel_ev)
        assert combo.currentIndex() == 0
        assert wheel_ev.isAccepted() is False

        # 2. Opening popup auto-expands view width to fit long untruncated labels
        combo.showPopup()
        qt_app.processEvents()
        assert _is_open() is True
        view = combo.view()
        assert view.minimumWidth() > combo.width()

        # 3. Press + Release on item 2 selects, collapses ONCE, emits accurate text, clears focus
        idx2 = view.model().index(2, 0)
        rect2 = view.visualRect(idx2)
        pt2 = QtCore.QPointF(rect2.center())
        hide_before = hide_count
        QtWidgets.QApplication.sendEvent(
            view.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pt2,
                pt2,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        QtWidgets.QApplication.sendEvent(
            view.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pt2,
                pt2,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        qt_app.processEvents()
        assert combo.currentIndex() == 2
        assert activated_rows[-1] == 2
        assert activated_texts[-1] == "SCNet 4-Stem (MIT) · 52 MB"
        assert hide_count == hide_before + 1
        assert _is_open() is False
        assert combo.hasFocus() is False

        # 4. Re-selecting ALREADY-active item 2 via Return collapses & snapshots textActivated
        # even if an activated slot mutates the row label.
        def _mutate_on_activate(r: int) -> None:
            if r == 1:
                combo.setItemText(1, "MUTATED")

        combo.activated.connect(_mutate_on_activate)
        combo.showPopup()
        qt_app.processEvents()
        assert _is_open() is True
        view.setCurrentIndex(view.model().index(1, 0))
        QtWidgets.QApplication.sendEvent(
            view,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Return,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        qt_app.processEvents()
        assert combo.currentIndex() == 1
        assert activated_texts[-1] == "Kim Mel-Band RoFormer (Vocals — SOTA) · 953 MB"
        assert _is_open() is False
        assert combo.hasFocus() is False

        # 5. Keyboard Escape closes open popup AND clears focus so Space transport works
        combo.setFocus()
        combo.showPopup()
        qt_app.processEvents()
        assert _is_open() is True
        QtWidgets.QApplication.sendEvent(
            view,
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            ),
        )
        qt_app.processEvents()
        assert _is_open() is False
        assert combo.hasFocus() is False

        # 6. Clicking an open StudioComboBox header collapses it instead of reopening
        combo.showPopup()
        qt_app.processEvents()
        assert _is_open() is True
        combo.showPopup()
        qt_app.processEvents()
        assert _is_open() is False
    finally:
        host.close()
        host.deleteLater()
        qt_app.processEvents()
