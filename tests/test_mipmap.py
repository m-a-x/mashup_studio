"""Comprehensive tests for Phase 5 Step 1: 10-level Bessel RGB mipmap pyramid & memmap cache.

All tests execute real DSP filtering, real ``numpy.memmap`` I/O, real binary corruption
injection, and real ``multiprocessing`` ``spawn`` OS subprocesses (zero mocks).
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import time
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import soundfile as sf
from scipy import signal as scipy_signal

from mashup_studio.contracts import (
    MIPMAP_BAND_HIGH_CROSSOVER_HZ,
    MIPMAP_BAND_LOW_CROSSOVER_HZ,
    MIPMAP_DEFAULT_BASE_BUCKET_FRAMES,
    MIPMAP_DEFAULT_LEVELS,
    MIPMAP_SUMMARY_CHANNELS,
    AppDirectoryLayout,
    AudioProcessingError,
    CacheIntegrityError,
    ContractValidationError,
    MipmapBuilder,
    MipmapDType,
    StemKind,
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
    MipmapCacheKey,
    MipmapCacheStore,
    MipmapCancelledError,
    MipmapJobState,
    MipmapSourceFormat,
    MipmapWorkerPool,
    StreamingBesselRgbAccumulator,
    design_bessel_rgb_crossovers,
    read_mipmap_header,
    write_mipmap_file,
)
from mashup_studio.mixer import open_stem_memmap, write_stem_memmap
from mashup_studio.model_manager import compute_streaming_sha256

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

SAMPLE_SHA_A = hashlib.sha256(b"mipmap-test-track-a").hexdigest()
SAMPLE_SHA_B = hashlib.sha256(b"mipmap-test-track-b").hexdigest()
SAMPLE_SHA_C = hashlib.sha256(b"mipmap-test-track-c").hexdigest()


def _sine(
    freq_hz: float,
    frames: int,
    sample_rate_hz: int = 48_000,
    *,
    amplitude: float = 0.8,
    stereo: bool = True,
) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    t = np.arange(frames, dtype=np.float64) / float(sample_rate_hz)
    wave = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    if not stereo:
        return wave
    return np.column_stack([wave, wave]).astype(np.float32)


def _unpack_levels(
    header_levels: tuple[int, ...],
    payload: bytes,
    dtype: MipmapDType,
) -> list[np.ndarray[tuple[int, ...], np.dtype[np.float32]]]:
    np_dtype = np.dtype("<f4") if dtype is MipmapDType.FLOAT32 else np.dtype("<f2")
    flat = np.frombuffer(payload, dtype=np_dtype).reshape(-1, MIPMAP_SUMMARY_CHANNELS)
    out: list[np.ndarray[tuple[int, ...], np.dtype[np.float32]]] = []
    pos = 0
    for count in header_levels:
        out.append(flat[pos : pos + count].astype(np.float32))
        pos += count
    assert pos == flat.shape[0]
    return out


# ---------------------------------------------------------------------------
# 1. Protocol Conformance, Configuration Validation, & Filter Response
# ---------------------------------------------------------------------------


def test_builder_conforms_to_mipmap_builder_protocol() -> None:
    builder = BesselRgbMipmapBuilder()
    assert isinstance(builder, MipmapBuilder)
    assert builder.num_levels == MIPMAP_DEFAULT_LEVELS
    assert builder.base_bucket_frames == MIPMAP_DEFAULT_BASE_BUCKET_FRAMES
    assert builder.low_crossover_hz == MIPMAP_BAND_LOW_CROSSOVER_HZ
    assert builder.high_crossover_hz == MIPMAP_BAND_HIGH_CROSSOVER_HZ


def test_builder_and_pool_validation_rejects_bad_parameters() -> None:
    with pytest.raises(ContractValidationError, match="num_levels"):
        BesselRgbMipmapBuilder(num_levels=0)
    with pytest.raises(ContractValidationError, match="power of two"):
        BesselRgbMipmapBuilder(base_bucket_frames=48)
    with pytest.raises(ContractValidationError, match="Crossover"):
        BesselRgbMipmapBuilder(low_crossover_hz=4_000.0, high_crossover_hz=600.0)
    with pytest.raises(ContractValidationError, match="max_workers"):
        MipmapWorkerPool(max_workers=0)
    with pytest.raises(ContractValidationError, match="max_workers"):
        MipmapWorkerPool(max_workers=4)
    with pytest.raises(ContractValidationError, match="sample_rate_hz"):
        design_bessel_rgb_crossovers(22_050)


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
def test_bessel_crossover_stability_and_frequency_response(sample_rate_hz: int) -> None:
    bank = design_bessel_rgb_crossovers(sample_rate_hz)
    assert bank.low_sos.shape == (2, 6)
    assert bank.mid_sos.shape == (4, 6)
    assert bank.high_sos.shape == (2, 6)

    # All poles strictly inside unit circle (unconditionally BIBO-stable)
    for sos in (bank.low_sos, bank.mid_sos, bank.high_sos):
        _z, poles, _k = scipy_signal.sos2zpk(sos)
        assert float(np.max(np.abs(poles))) < 0.99

    # Exact -3.01 dB (half-power) crossover points at 600 Hz and 4,000 Hz
    check_freqs = np.array([120.0, 600.0, 1_500.0, 4_000.0, 8_000.0])
    _, h_low = scipy_signal.sosfreqz(bank.low_sos, worN=check_freqs, fs=sample_rate_hz)
    _, h_mid = scipy_signal.sosfreqz(bank.mid_sos, worN=check_freqs, fs=sample_rate_hz)
    _, h_high = scipy_signal.sosfreqz(bank.high_sos, worN=check_freqs, fs=sample_rate_hz)

    db_low = 20.0 * np.log10(np.abs(h_low))
    db_mid = 20.0 * np.log10(np.abs(h_mid))
    db_high = 20.0 * np.log10(np.abs(h_high))

    # Crossover gains: -3.01 dB +/- 0.05 dB
    assert db_low[1] == pytest.approx(-3.0103, abs=0.05)
    assert db_mid[1] == pytest.approx(-3.0103, abs=0.05)
    assert db_mid[3] == pytest.approx(-3.0103, abs=0.05)
    assert db_high[3] == pytest.approx(-3.0103, abs=0.05)

    # Passband unity & strong stopband separation
    assert db_low[0] > -0.2
    assert db_mid[0] < -40.0
    assert db_high[0] < -90.0
    assert db_mid[2] == pytest.approx(0.0, abs=0.1)
    assert db_low[2] < -18.0
    assert db_high[2] < -20.0
    assert db_high[4] > -0.8
    assert db_mid[4] < -16.0
    assert db_low[4] < -70.0

    # Near-flat power sum across full audible band (20 Hz .. 20 kHz)
    grid = np.geomspace(20.0, 20_000.0, 512)
    _, hl = scipy_signal.sosfreqz(bank.low_sos, worN=grid, fs=sample_rate_hz)
    _, hm = scipy_signal.sosfreqz(bank.mid_sos, worN=grid, fs=sample_rate_hz)
    _, hh = scipy_signal.sosfreqz(bank.high_sos, worN=grid, fs=sample_rate_hz)
    power_sum_db = 10.0 * np.log10(np.abs(hl) ** 2 + np.abs(hm) ** 2 + np.abs(hh) ** 2)
    assert float(np.min(power_sum_db)) > -0.8
    assert float(np.max(power_sum_db)) < 0.3


# ---------------------------------------------------------------------------
# 2. Spectral RGB Coloring, Multi-Level Energy Aggregation, & Scale Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
def test_spectral_rgb_coloring_pure_tones_crossovers_and_dc(sample_rate_hz: int) -> None:
    builder = BesselRgbMipmapBuilder()
    frames = sample_rate_hz  # 1 second so filter startup settles well before steady-state tail

    # 120 Hz bass -> pure Red
    hdr_lo, pay_lo = builder.build_pyramid(
        _sine(120.0, frames, sample_rate_hz),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.BASS,
        sample_rate_hz=sample_rate_hz,
    )
    lv_lo = _unpack_levels(tuple(lv.bucket_count for lv in hdr_lo.levels), pay_lo, hdr_lo.dtype)
    steady_lo = lv_lo[0][len(lv_lo[0]) // 2 :]
    assert float(np.median(steady_lo[:, MIPMAP_CHANNEL_R])) == pytest.approx(1.0, abs=1e-5)
    assert float(np.median(steady_lo[:, MIPMAP_CHANNEL_G])) < 0.02
    assert float(np.median(steady_lo[:, MIPMAP_CHANNEL_B])) < 0.005

    # 1.5 kHz mid -> pure Green
    hdr_mid, pay_mid = builder.build_pyramid(
        _sine(1_500.0, frames, sample_rate_hz),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.VOCALS,
        sample_rate_hz=sample_rate_hz,
    )
    lv_mid = _unpack_levels(tuple(lv.bucket_count for lv in hdr_mid.levels), pay_mid, hdr_mid.dtype)
    steady_mid = lv_mid[0][len(lv_mid[0]) // 2 :]
    assert float(np.median(steady_mid[:, MIPMAP_CHANNEL_G])) == pytest.approx(1.0, abs=1e-5)
    assert float(np.median(steady_mid[:, MIPMAP_CHANNEL_R])) < 0.15
    assert float(np.median(steady_mid[:, MIPMAP_CHANNEL_B])) < 0.12

    # 8 kHz treble -> pure Blue
    hdr_hi, pay_hi = builder.build_pyramid(
        _sine(8_000.0, frames, sample_rate_hz),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.DRUMS,
        sample_rate_hz=sample_rate_hz,
    )
    lv_hi = _unpack_levels(tuple(lv.bucket_count for lv in hdr_hi.levels), pay_hi, hdr_hi.dtype)
    steady_hi = lv_hi[0][len(lv_hi[0]) // 2 :]
    assert float(np.median(steady_hi[:, MIPMAP_CHANNEL_B])) == pytest.approx(1.0, abs=1e-5)
    assert float(np.median(steady_hi[:, MIPMAP_CHANNEL_R])) < 0.005
    assert float(np.median(steady_hi[:, MIPMAP_CHANNEL_G])) < 0.15

    # 600 Hz crossover -> balanced Yellow (R ~= G == 1.0, B ~= 0)
    hdr_x1, pay_x1 = builder.build_pyramid(
        _sine(600.0, frames, sample_rate_hz),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sample_rate_hz,
    )
    lv_x1 = _unpack_levels(tuple(lv.bucket_count for lv in hdr_x1.levels), pay_x1, hdr_x1.dtype)
    steady_x1 = lv_x1[0][len(lv_x1[0]) // 2 :]
    assert (
        abs(
            float(np.median(steady_x1[:, MIPMAP_CHANNEL_R]))
            - float(np.median(steady_x1[:, MIPMAP_CHANNEL_G]))
        )
        < 0.04
    )
    assert float(np.median(steady_x1[:, MIPMAP_CHANNEL_B])) < 0.02

    # 4 kHz crossover -> balanced Cyan (G ~= B == 1.0, R ~= 0)
    hdr_x2, pay_x2 = builder.build_pyramid(
        _sine(4_000.0, frames, sample_rate_hz),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sample_rate_hz,
    )
    lv_x2 = _unpack_levels(tuple(lv.bucket_count for lv in hdr_x2.levels), pay_x2, hdr_x2.dtype)
    steady_x2 = lv_x2[0][len(lv_x2[0]) // 2 :]
    assert (
        abs(
            float(np.median(steady_x2[:, MIPMAP_CHANNEL_G]))
            - float(np.median(steady_x2[:, MIPMAP_CHANNEL_B]))
        )
        < 0.04
    )
    assert float(np.median(steady_x2[:, MIPMAP_CHANNEL_R])) < 0.02

    # Pure DC (+0.5) -> Red (1.0, ~0, ~0) with exact min=max=rms=0.5
    dc = np.full((frames, 2), 0.5, dtype=np.float32)
    hdr_dc, pay_dc = builder.build_pyramid(
        dc,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.OTHER,
        sample_rate_hz=sample_rate_hz,
    )
    lv_dc = _unpack_levels(tuple(lv.bucket_count for lv in hdr_dc.levels), pay_dc, hdr_dc.dtype)
    steady_dc = lv_dc[0][len(lv_dc[0]) // 2 :]
    assert np.allclose(steady_dc[:, MIPMAP_CHANNEL_MIN], 0.5, atol=1e-6)
    assert np.allclose(steady_dc[:, MIPMAP_CHANNEL_MAX], 0.5, atol=1e-6)
    assert np.allclose(steady_dc[:, MIPMAP_CHANNEL_RMS], 0.5, atol=1e-6)
    assert float(np.median(steady_dc[:, MIPMAP_CHANNEL_R])) == pytest.approx(1.0, abs=1e-5)
    assert float(np.median(steady_dc[:, MIPMAP_CHANNEL_G])) < 1e-4
    assert float(np.median(steady_dc[:, MIPMAP_CHANNEL_B])) < 1e-4


def test_rgb_is_gain_invariant_and_aggregates_band_energy_before_normalization() -> None:
    builder = BesselRgbMipmapBuilder()
    sr = 48_000
    frames = 32_768  # Exactly 1 level-9 bucket

    # Gain invariance check
    sig = _sine(120.0, frames, sr, amplitude=0.3) + _sine(1_500.0, frames, sr, amplitude=0.15)
    hdr1, pay1 = builder.build_pyramid(
        sig,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )
    hdr2, pay2 = builder.build_pyramid(
        (sig * 3.0).astype(np.float32),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )
    lv1 = _unpack_levels(tuple(lv.bucket_count for lv in hdr1.levels), pay1, hdr1.dtype)
    lv2 = _unpack_levels(tuple(lv.bucket_count for lv in hdr2.levels), pay2, hdr2.dtype)
    for l_idx in range(10):
        np.testing.assert_allclose(
            lv1[l_idx][:, MIPMAP_CHANNEL_R : MIPMAP_CHANNEL_B + 1],
            lv2[l_idx][:, MIPMAP_CHANNEL_R : MIPMAP_CHANNEL_B + 1],
            atol=1e-5,
            rtol=1e-5,
        )

    # First half: quiet 8 kHz treble (amp 0.02 -> Blue at level 0)
    # Second half: loud 120 Hz bass (amp 0.90 -> Red at level 0)
    half = frames // 2
    quiet_blue = _sine(8_000.0, half, sr, amplitude=0.02)
    loud_red = _sine(120.0, half, sr, amplitude=0.90)
    combined = np.concatenate([quiet_blue, loud_red], axis=0)

    hdr_c, pay_c = builder.build_pyramid(
        combined,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )
    lv_c = _unpack_levels(tuple(lv.bucket_count for lv in hdr_c.levels), pay_c, hdr_c.dtype)

    # Level 8 has 2 buckets: bucket 0 is pure Blue, bucket 1 is pure Red
    assert lv_c[8].shape == (2, 6)
    assert lv_c[8][0, MIPMAP_CHANNEL_B] == pytest.approx(1.0, abs=1e-5)
    assert lv_c[8][0, MIPMAP_CHANNEL_R] < 0.05
    assert lv_c[8][1, MIPMAP_CHANNEL_R] == pytest.approx(1.0, abs=1e-5)
    assert lv_c[8][1, MIPMAP_CHANNEL_B] < 0.05

    # Level 9 merges both halves: energy aggregation yields Red dominant (NOT 0.5/0.5 purple!)
    assert lv_c[9].shape == (1, 6)
    assert lv_c[9][0, MIPMAP_CHANNEL_R] == pytest.approx(1.0, abs=1e-5)
    assert lv_c[9][0, MIPMAP_CHANNEL_B] < 0.05

    # Silence + bass half merging: color remains full primary Red = 1.0 (not diluted to 0.5)
    silence_and_bass = np.concatenate([np.zeros((half, 2), dtype=np.float32), loud_red], axis=0)
    hdr_s, pay_s = builder.build_pyramid(
        silence_and_bass,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.BASS,
        sample_rate_hz=sr,
    )
    lv_s = _unpack_levels(tuple(lv.bucket_count for lv in hdr_s.levels), pay_s, hdr_s.dtype)
    assert np.all(lv_s[8][0] == 0.0)
    assert lv_s[9][0, MIPMAP_CHANNEL_R] == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# 3. Exhaustive 10-Level Ground-Truth Oracle (Non-Power-of-Two 70,003 Frames)
# ---------------------------------------------------------------------------


def test_exhaustive_ten_level_ground_truth_oracle_non_power_of_two() -> None:
    sr = 48_000
    n_frames = 70_003  # Weird length with odd bucket counts across multiple levels
    rng = np.random.default_rng(2026)

    # Rich stereo test signal: multi-band sines + asymmetric stereo + silent gap + sharp impulse
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    left = (
        0.4 * np.sin(2.0 * math.pi * 110.0 * t)
        + 0.25 * np.sin(2.0 * math.pi * 1_600.0 * t)
        + 0.15 * rng.standard_normal(n_frames)
    )
    right = (
        -0.4 * np.sin(2.0 * math.pi * 110.0 * t)  # anti-phase bass
        + 0.3 * np.sin(2.0 * math.pi * 7_500.0 * t)
        + 0.1 * rng.standard_normal(n_frames)
    )
    left[20_000:25_000] = 0.0
    right[20_000:25_000] = 0.0
    left[55_555] = 0.995
    right[12_345] = -0.985
    audio = np.column_stack([left, right]).astype(np.float32)

    builder = BesselRgbMipmapBuilder(chunk_frames=11_111)
    header, payload = builder.build_pyramid(
        audio,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
        dtype=MipmapDType.FLOAT32,
    )
    levels = _unpack_levels(tuple(lv.bucket_count for lv in header.levels), payload, header.dtype)

    # Brute-force full-length float64 reference oracle
    bank = design_bessel_rgb_crossovers(sr)
    audio_f64 = audio.astype(np.float64)
    y_low = cast(
        "NDArray[np.float64]",
        scipy_signal.sosfilt(bank.low_sos, audio_f64, axis=0),
    )
    y_mid = cast(
        "NDArray[np.float64]",
        scipy_signal.sosfilt(bank.mid_sos, audio_f64, axis=0),
    )
    y_high = cast(
        "NDArray[np.float64]",
        scipy_signal.sosfilt(bank.high_sos, audio_f64, axis=0),
    )

    assert len(levels) == 10
    for lvl_hdr, actual in zip(header.levels, levels, strict=True):
        fpb = lvl_hdr.frames_per_bucket
        expected = np.zeros((lvl_hdr.bucket_count, MIPMAP_SUMMARY_CHANNELS), dtype=np.float64)
        for b_idx in range(lvl_hdr.bucket_count):
            s = b_idx * fpb
            e = min(n_frames, s + fpb)
            seg = audio_f64[s:e]
            lo_seg = y_low[s:e]
            mi_seg = y_mid[s:e]
            hi_seg = y_high[s:e]
            rms_val = math.sqrt(float(np.mean(seg * seg)))
            rms_lo = math.sqrt(float(np.mean(lo_seg * lo_seg)))
            rms_mi = math.sqrt(float(np.mean(mi_seg * mi_seg)))
            rms_hi = math.sqrt(float(np.mean(hi_seg * hi_seg)))
            m = max(rms_lo, rms_mi, rms_hi)
            if rms_val > 1e-12 and m > 1e-12:
                r, g, b = rms_lo / m, rms_mi / m, rms_hi / m
            else:
                r = g = b = 0.0
            expected[b_idx] = (float(np.min(seg)), float(np.max(seg)), rms_val, r, g, b)

        np.testing.assert_allclose(
            actual,
            expected.astype(np.float32),
            atol=1e-6,
            rtol=1e-5,
            err_msg=f"Mismatch against brute-force oracle at level {lvl_hdr.level_index}",
        )


# ---------------------------------------------------------------------------
# 4. Transients, Partial Tails, Anti-Phase Stereo, Short Tracks, & Clamping
# ---------------------------------------------------------------------------


def test_single_sample_transients_and_partial_tail_rms_preserved_all_levels() -> None:
    sr = 48_000
    n_frames = 100_000
    audio = np.zeros((n_frames, 2), dtype=np.float32)
    pos_idx = 50_123
    neg_idx = 12_345
    audio[pos_idx, 0] = 0.97
    audio[neg_idx, 1] = -0.89

    builder = BesselRgbMipmapBuilder()
    header, payload = builder.build_pyramid(
        audio,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.DRUMS,
        sample_rate_hz=sr,
    )
    levels = _unpack_levels(tuple(lv.bucket_count for lv in header.levels), payload, header.dtype)
    for lvl_hdr, arr in zip(header.levels, levels, strict=True):
        fpb = lvl_hdr.frames_per_bucket
        assert arr[pos_idx // fpb, MIPMAP_CHANNEL_MAX] == pytest.approx(0.97, abs=1e-6)
        assert arr[neg_idx // fpb, MIPMAP_CHANNEL_MIN] == pytest.approx(-0.89, abs=1e-6)

    # Exact 64:1 weighted tail RMS check for 65-frame track
    tail65 = np.zeros((65, 1), dtype=np.float32)
    tail65[:64, 0] = 0.2
    tail65[64, 0] = 1.0
    expected_rms_65 = math.sqrt((64 * (0.2**2) + 1 * (1.0**2)) / 65.0)
    hdr65, pay65 = builder.build_pyramid(
        tail65,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.DRUMS,
        sample_rate_hz=sr,
    )
    lv65 = _unpack_levels(tuple(lv.bucket_count for lv in hdr65.levels), pay65, hdr65.dtype)
    assert lv65[0].shape == (2, 6)
    assert lv65[0][0, MIPMAP_CHANNEL_RMS] == pytest.approx(0.2, abs=1e-6)
    assert lv65[0][1, MIPMAP_CHANNEL_RMS] == pytest.approx(1.0, abs=1e-6)
    for l_idx in range(1, 10):
        assert lv65[l_idx].shape == (1, 6)
        assert lv65[l_idx][0, MIPMAP_CHANNEL_RMS] == pytest.approx(expected_rms_65, abs=1e-6)
        assert lv65[l_idx][0, MIPMAP_CHANNEL_MAX] == pytest.approx(1.0, abs=1e-6)
        assert lv65[l_idx][0, MIPMAP_CHANNEL_MIN] == pytest.approx(0.2, abs=1e-6)


def test_stereo_antiphase_hard_pan_mono_equivalence_and_short_tracks() -> None:
    builder = BesselRgbMipmapBuilder()
    sr = 48_000
    mono = _sine(1_500.0, 4_096, sr, amplitude=0.75, stereo=False)

    # Anti-phase stereo: L = +s, R = -s (naive (L+R)/2 would cancel to zero!)
    antiphase = np.column_stack([mono, -mono]).astype(np.float32)
    hdr_ap, pay_ap = builder.build_pyramid(
        antiphase,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.VOCALS,
        sample_rate_hz=sr,
    )
    lv_ap = _unpack_levels(tuple(lv.bucket_count for lv in hdr_ap.levels), pay_ap, hdr_ap.dtype)
    assert float(np.max(lv_ap[0][:, MIPMAP_CHANNEL_MAX])) == pytest.approx(0.75, abs=1e-3)
    assert float(np.min(lv_ap[0][:, MIPMAP_CHANNEL_MIN])) == pytest.approx(-0.75, abs=1e-3)
    assert float(np.median(lv_ap[0][10:, MIPMAP_CHANNEL_RMS])) == pytest.approx(
        0.75 / math.sqrt(2.0), abs=2e-2
    )
    assert float(np.median(lv_ap[0][10:, MIPMAP_CHANNEL_G])) == pytest.approx(1.0, abs=1e-5)

    # Hard-panned stereo: L = s, R = 0 -> peak preserved at 0.75, stereo RMS = mono_rms / sqrt(2)
    hard_pan = np.column_stack([mono, np.zeros_like(mono)]).astype(np.float32)
    hdr_hp, pay_hp = builder.build_pyramid(
        hard_pan,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.VOCALS,
        sample_rate_hz=sr,
    )
    lv_hp = _unpack_levels(tuple(lv.bucket_count for lv in hdr_hp.levels), pay_hp, hdr_hp.dtype)
    assert float(np.max(lv_hp[0][:, MIPMAP_CHANNEL_MAX])) == pytest.approx(0.75, abs=1e-3)
    assert float(np.median(lv_hp[0][10:, MIPMAP_CHANNEL_RMS])) == pytest.approx(
        0.75 / 2.0, abs=2e-2
    )

    # 1D mono == 2D (N, 1) mono == identical stereo (L == R)
    _, pay_1d = builder.build_pyramid(
        mono, source_digest=SAMPLE_SHA_A, stem_kind=StemKind.VOCALS, sample_rate_hz=sr
    )
    _, pay_2d1 = builder.build_pyramid(
        mono[:, None], source_digest=SAMPLE_SHA_A, stem_kind=StemKind.VOCALS, sample_rate_hz=sr
    )
    _, pay_st = builder.build_pyramid(
        np.column_stack([mono, mono]),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.VOCALS,
        sample_rate_hz=sr,
    )
    assert pay_1d == pay_2d1
    np.testing.assert_allclose(
        np.frombuffer(pay_1d, dtype="<f4"),
        np.frombuffer(pay_st, dtype="<f4"),
        atol=1e-6,
        rtol=1e-6,
    )

    # Short tracks (< 64 frames): 1, 10, 63 frames + pure silence
    for length in (1, 10, 63):
        short = np.linspace(-0.4, 0.8, length, dtype=np.float32)
        hdr_s, pay_s = builder.build_pyramid(
            short,
            source_digest=SAMPLE_SHA_A,
            stem_kind=StemKind.OTHER,
            sample_rate_hz=sr,
        )
        lv_s = _unpack_levels(tuple(lv.bucket_count for lv in hdr_s.levels), pay_s, hdr_s.dtype)
        for arr in lv_s:
            assert arr.shape == (1, 6)
            assert np.all(np.isfinite(arr))
            assert arr[0, MIPMAP_CHANNEL_MIN] == pytest.approx(float(np.min(short)), abs=1e-6)
            assert arr[0, MIPMAP_CHANNEL_MAX] == pytest.approx(float(np.max(short)), abs=1e-6)
            assert arr[0, MIPMAP_CHANNEL_RMS] == pytest.approx(
                math.sqrt(float(np.mean(short.astype(np.float64) ** 2))), abs=1e-6
            )

    # Pure silence -> exact zeros across all 10 levels
    hdr_z, pay_z = builder.build_pyramid(
        np.zeros((2_048, 2), dtype=np.float32),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )
    assert np.all(np.frombuffer(pay_z, dtype="<f4") == 0.0)
    assert hdr_z.total_frames == 2_048


def test_nan_inf_invalid_inputs_and_float16_dynamic_range_clamping() -> None:
    builder = BesselRgbMipmapBuilder()
    sr = 48_000

    for bad in (
        np.array([], dtype=np.float32),
        np.zeros((100, 3), dtype=np.float32),
        np.zeros((10, 2, 2), dtype=np.float32),
        np.zeros((100, 2), dtype=np.int16),
    ):
        with pytest.raises(AudioProcessingError):
            builder.build_pyramid(
                cast("NDArray[np.float32]", bad),
                source_digest=SAMPLE_SHA_A,
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=sr,
            )

    for bad_val in (math.nan, math.inf, -math.inf):
        arr = np.zeros((256, 2), dtype=np.float32)
        arr[100, 1] = bad_val
        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            builder.build_pyramid(
                arr,
                source_digest=SAMPLE_SHA_A,
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=sr,
            )

    # Huge float64 value exceeding float32 max (would overflow x**2 in float64)
    huge_f64 = np.zeros((128, 2), dtype=np.float64)
    huge_f64[10, 0] = 1e200
    with pytest.raises(AudioProcessingError, match="float32 dynamic range"):
        builder.build_pyramid(
            cast("NDArray[np.float32]", huge_f64),
            source_digest=SAMPLE_SHA_A,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=sr,
        )

    # Finite float32 transient > float16 max (65,504): must clamp cleanly to +/-65,504 (no Inf!)
    spike = np.zeros((256, 2), dtype=np.float32)
    spike[10, 0] = 100_000.0
    spike[20, 1] = -100_000.0
    hdr16, pay16 = builder.build_pyramid(
        spike,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.DRUMS,
        sample_rate_hz=sr,
        dtype=MipmapDType.FLOAT16,
    )
    raw16 = np.frombuffer(pay16, dtype="<f2").reshape(-1, 6)
    assert np.all(np.isfinite(raw16))
    assert float(raw16[0, MIPMAP_CHANNEL_MAX]) == pytest.approx(65_504.0, abs=1.0)
    assert float(raw16[0, MIPMAP_CHANNEL_MIN]) == pytest.approx(-65_504.0, abs=1.0)
    assert hdr16.dtype is MipmapDType.FLOAT16


# ---------------------------------------------------------------------------
# 5. Streaming Accumulator Non-Multiple-of-64 Chunk Parity & Direct File Stream
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [17, 64, 100, 777, 1_000])
def test_streaming_accumulator_non_multiple_chunk_parity(chunk_size: int) -> None:
    sr = 48_000
    rng = np.random.default_rng(7)
    audio = (
        _sine(120.0, 5_003, sr, amplitude=0.5)
        + _sine(1_800.0, 5_003, sr, amplitude=0.3)
        + (0.1 * rng.standard_normal((5_003, 2))).astype(np.float32)
    )

    builder = BesselRgbMipmapBuilder(chunk_frames=5_003)
    ref_hdr, ref_pay = builder.build_pyramid(
        audio,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )

    acc = StreamingBesselRgbAccumulator(sample_rate_hz=sr)
    # Interspersed 0-frame empty chunks must be clean no-ops
    acc.feed(np.empty((0, 2), dtype=np.float32))
    for pos in range(0, audio.shape[0], chunk_size):
        acc.feed(audio[pos : pos + chunk_size])
        if (pos // chunk_size) % 7 == 0:
            acc.feed(np.empty((0, 2), dtype=np.float32))

    stream_hdr, stream_pay = acc.finalize(
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        dtype=MipmapDType.FLOAT32,
    )
    assert stream_hdr == ref_hdr
    np.testing.assert_allclose(
        np.frombuffer(stream_pay, dtype="<f4"),
        np.frombuffer(ref_pay, dtype="<f4"),
        atol=1e-6,
        rtol=1e-6,
    )


def test_streaming_accumulator_lifecycle_and_direct_file_parity(tmp_path: Path) -> None:
    sr = 48_000
    acc_empty = StreamingBesselRgbAccumulator(sample_rate_hz=sr)
    with pytest.raises(AudioProcessingError, match="empty"):
        acc_empty.finalize(source_digest=SAMPLE_SHA_A, stem_kind=StemKind.FULL_MIX)

    acc = StreamingBesselRgbAccumulator(sample_rate_hz=sr)
    acc.feed(np.zeros((64, 1), dtype=np.float32))
    with pytest.raises(AudioProcessingError, match="Inconsistent channel count"):
        acc.feed(np.zeros((64, 2), dtype=np.float32))

    audio = _sine(1_500.0, 4_097, sr, amplitude=0.6)
    builder = BesselRgbMipmapBuilder(chunk_frames=512)
    hdr_mem, pay_mem = builder.build_pyramid(
        audio,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.VOCALS,
        sample_rate_hz=sr,
    )

    p_bytes = tmp_path / "via_bytes.msmp"
    p_stream = tmp_path / "via_stream.msmp"
    write_mipmap_file(p_bytes, hdr_mem, pay_mem)
    hdr_stream = builder.build_to_file(
        audio,
        p_stream,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.VOCALS,
        sample_rate_hz=sr,
    )
    assert hdr_stream == hdr_mem
    assert p_bytes.read_bytes() == p_stream.read_bytes()

    # Read-only numpy.memmap input works directly without full-array copy
    stem_path = write_stem_memmap(tmp_path / "ro_stem.f32", audio, ensure_stereo=True)
    ro_mm = open_stem_memmap(stem_path, channels=2)
    try:
        hdr_ro, pay_ro = builder.build_pyramid(
            ro_mm,
            source_digest=SAMPLE_SHA_A,
            stem_kind=StemKind.VOCALS,
            sample_rate_hz=sr,
        )
    finally:
        raw_ro = getattr(ro_mm, "_mmap", None)
        del ro_mm
        if raw_ro is not None:
            raw_ro.close()
    assert hdr_ro == hdr_mem
    assert pay_ro == pay_mem

    # Feeding after finalize fails cleanly
    acc2 = builder.create_accumulator(sample_rate_hz=sr)
    acc2.feed(audio[:128])
    acc2.finalize(source_digest=SAMPLE_SHA_A, stem_kind=StemKind.VOCALS)
    assert acc2.is_finalized
    with pytest.raises(AudioProcessingError, match="finalized"):
        acc2.feed(audio[128:256])


def test_streaming_accumulator_leading_empty_nan_and_noncontiguous_parity() -> None:
    sr = 48_000
    rng = np.random.default_rng(99)
    full_stereo = _sine(120.0, 2_048, sr, amplitude=0.5) + (
        0.15 * rng.standard_normal((2_048, 2))
    ).astype(np.float32)
    builder = BesselRgbMipmapBuilder()
    ref_hdr, ref_pay = builder.build_pyramid(
        full_stereo,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )

    # Leading empty (0, 1) chunk must NOT lock _channels=1 before real stereo chunks arrive
    acc = StreamingBesselRgbAccumulator(sample_rate_hz=sr)
    acc.feed(np.empty((0, 1), dtype=np.float32))
    ch_after_empty = acc.channels
    assert ch_after_empty is None
    # Leading invalid NaN chunk must NOT mutate _channels before raising
    bad_mono = np.array([math.nan, 0.1, 0.2], dtype=np.float32)
    with pytest.raises(AudioProcessingError, match="NaN or Inf"):
        acc.feed(bad_mono)
    ch_after_nan = acc.channels
    assert ch_after_nan is None
    assert acc.total_frames == 0

    acc.feed(full_stereo)
    assert acc.channels == 2
    hdr_lead, pay_lead = acc.finalize(source_digest=SAMPLE_SHA_A, stem_kind=StemKind.FULL_MIX)
    assert hdr_lead == ref_hdr
    assert pay_lead == ref_pay

    # Fortran-order (column-major) and strided stereo arrays must match C-contiguous parity
    fortran_audio = np.asfortranarray(full_stereo)
    assert not fortran_audio.flags.c_contiguous
    hdr_f, pay_f = builder.build_pyramid(
        fortran_audio,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )
    assert hdr_f == ref_hdr
    assert pay_f == ref_pay

    interleaved = np.zeros((4_096, 2), dtype=np.float32)
    interleaved[::2] = full_stereo
    strided_audio = interleaved[::2]
    assert not strided_audio.flags.c_contiguous
    hdr_s, pay_s = builder.build_pyramid(
        strided_audio,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )
    assert hdr_s == ref_hdr
    assert pay_s == ref_pay


# ---------------------------------------------------------------------------
# 6. Four-Minute 48 kHz Exact Byte Sizing (8.23 MiB float32 / 4.12 MiB float16)
# ---------------------------------------------------------------------------


def test_four_minute_48khz_exact_byte_sizes_float32_and_float16(tmp_path: Path) -> None:
    sr = 48_000
    four_min_frames = sr * 240  # 11,520,000 frames

    # Stream 4 minutes without allocating an 88 MiB RAM buffer: reuse a 1-second stereo tile
    one_sec = _sine(120.0, sr, sr, amplitude=0.5) + _sine(1_500.0, sr, sr, amplitude=0.3)
    acc32 = StreamingBesselRgbAccumulator(sample_rate_hz=sr)
    acc16 = StreamingBesselRgbAccumulator(sample_rate_hz=sr)
    for _ in range(240):
        acc32.feed(one_sec)
        acc16.feed(one_sec)

    p32 = tmp_path / "four_min_f32.msmp"
    p16 = tmp_path / "four_min_f16.msmp"
    hdr32 = acc32.finalize_to_file(
        p32,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        dtype=MipmapDType.FLOAT32,
    )
    hdr16 = acc16.finalize_to_file(
        p16,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        dtype=MipmapDType.FLOAT16,
    )

    assert hdr32.total_frames == four_min_frames
    assert len(hdr32.levels) == 10
    assert hdr32.levels[0].frames_per_bucket == 64
    assert hdr32.levels[-1].frames_per_bucket == 32_768
    assert hdr32.total_buckets == 359_651
    assert hdr32.total_payload_bytes == 359_651 * 6 * 4  # 8,631,624 B = 8.231758 MiB
    assert hdr32.total_payload_bytes / (1024 * 1024) == pytest.approx(8.231758, abs=1e-4)
    assert hdr16.total_payload_bytes == 359_651 * 6 * 2  # 4,315,812 B = 4.115879 MiB
    assert hdr16.total_payload_bytes / (1024 * 1024) == pytest.approx(4.115879, abs=1e-4)

    with MemoryMappedMipmap.open(p32, verify_payload=True) as mm32:
        assert mm32.payload_offset % MIPMAP_PAYLOAD_ALIGNMENT == 0
        assert p32.stat().st_size == mm32.payload_offset + hdr32.total_payload_bytes
        assert np.all(np.isfinite(mm32.level_view(9)))

    with MemoryMappedMipmap.open(p16, verify_payload=True) as mm16:
        assert mm16.payload_offset % MIPMAP_PAYLOAD_ALIGNMENT == 0
        assert p16.stat().st_size == mm16.payload_offset + hdr16.total_payload_bytes
        assert np.all(np.isfinite(mm16.level_view(9)))


# ---------------------------------------------------------------------------
# 7. Binary `.msmp` Format, Zero-Copy `MemoryMappedMipmap`, & GPU Slicing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "struct_fmt", "bytes_per_bucket"),
    [
        (MipmapDType.FLOAT32, "<6f", 24),
        (MipmapDType.FLOAT16, "<6e", 12),
    ],
)
def test_memmap_round_trip_alignment_zero_copy_and_gpu_slicing(
    tmp_path: Path,
    dtype: MipmapDType,
    struct_fmt: str,
    bytes_per_bucket: int,
) -> None:
    sr = 48_000
    audio = _sine(120.0, 20_000, sr, amplitude=0.7) + _sine(6_000.0, 20_000, sr, amplitude=0.2)
    builder = BesselRgbMipmapBuilder()
    msmp_path = tmp_path / f"test_{dtype.value}.msmp"
    header = builder.build_to_file(
        audio,
        msmp_path,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
        dtype=dtype,
    )

    assert read_mipmap_header(msmp_path) == header

    with MemoryMappedMipmap.open(
        msmp_path,
        expected_source_digest=SAMPLE_SHA_A,
        verify_payload=True,
    ) as mm:
        assert mm.header == header
        assert mm.dtype is dtype
        assert mm.payload_offset % MIPMAP_PAYLOAD_ALIGNMENT == 0
        assert mm.payload_offset % 64 == 0
        assert isinstance(mm.raw_memmap, np.memmap)
        assert mm.raw_memmap.flags.writeable is False
        with mm.payload_bytes_view() as full_mv:
            assert len(full_mv) == header.total_payload_bytes

        # Zero-copy level_view & slice_buckets vs independent copy=True
        lvl0 = mm.level_view(0)
        assert np.shares_memory(mm.raw_memmap, lvl0)
        lvl0_copy = mm.level_view(0, copy=True)
        assert not np.shares_memory(mm.raw_memmap, lvl0_copy)
        np.testing.assert_array_equal(lvl0, lvl0_copy)

        # Viewport query with explicit frames_per_pixel
        sl = mm.query_frame_range(500, 3_000, frames_per_pixel=150.0)
        assert sl.level.level_index == 1  # 128 <= 150 < 256
        assert sl.requested_start_frame == 500
        assert sl.requested_end_frame == 3_000
        assert sl.clamped_start_frame == 500
        assert sl.clamped_end_frame == 3_000
        assert sl.start_bucket == 500 // 128  # 3
        assert sl.end_bucket == math.ceil(3_000 / 128)  # 24
        assert sl.first_bucket_frame == 3 * 128
        assert sl.covered_end_frame == 24 * 128
        assert sl.bucket_count == 21
        assert not sl.is_empty
        assert sl.byte_length == 21 * bytes_per_bucket
        assert sl.byte_length % 4 == 0
        assert sl.byte_offset_in_payload % 4 == 0
        assert np.shares_memory(mm.raw_memmap, sl.buckets)

        # Explicit little-endian binary wire layout check (released cleanly via context manager)
        with sl.as_bytes_view() as mv:
            assert len(mv) == sl.byte_length
            assert mv.readonly
            unpacked_first = struct.unpack(struct_fmt, bytes(mv[:bytes_per_bucket]))
            np.testing.assert_allclose(
                unpacked_first,
                sl.buckets[0].astype(np.float64),
                atol=1e-6,
                rtol=1e-6,
            )

        # Viewport query via viewport_width_px
        sl_px = mm.query_frame_range(0, 20_000, viewport_width_px=20.0)
        # 20_000 / 20 = 1000 fpp -> level 3 (512 <= 1000 < 1024)
        assert sl_px.level.level_index == 3
        assert sl_px.first_bucket_frame == 0
        assert sl_px.covered_end_frame == 20_000

        # Out-of-bounds clamping (graceful, no error)
        sl_clamped = mm.query_frame_range(-500, 25_000, level_index=2)
        assert sl_clamped.clamped_start_frame == 0
        assert sl_clamped.clamped_end_frame == 20_000
        assert sl_clamped.start_bucket == 0
        assert sl_clamped.end_bucket == header.levels[2].bucket_count
        assert sl_clamped.covered_end_frame == 20_000

        # Completely out-of-bounds empty viewport
        sl_empty = mm.query_frame_range(25_000, 30_000, level_index=0)
        assert sl_empty.is_empty
        assert sl_empty.buckets.shape == (0, 6)
        assert sl_empty.byte_length == 0
        with sl_empty.as_bytes_view() as empty_mv:
            assert len(empty_mv) == 0

        # Mutually exclusive level selector validation & reversed bounds validation
        with pytest.raises(ContractValidationError, match="at most one"):
            mm.query_frame_range(0, 100, frames_per_pixel=64.0, level_index=0)
        with pytest.raises(ContractValidationError, match="end_frame"):
            mm.query_frame_range(100, 50)

        # Independent copy survives close()
        detached = mm.query_frame_range(0, 1_024, level_index=0, copy=True)
        assert not np.shares_memory(mm.raw_memmap, detached.buckets)

    # Post-close semantics & Windows-safe unlink
    assert mm.is_closed
    mm.close()  # idempotent
    with pytest.raises(AudioProcessingError, match="closed"):
        mm.level_view(0)
    with pytest.raises(AudioProcessingError, match="closed"):
        sl.as_bytes_view()
    assert detached.buckets.shape == (16, 6)
    with detached.as_bytes_view() as det_mv:
        assert len(det_mv) == 16 * bytes_per_bucket
    msmp_path.unlink()
    assert not msmp_path.exists()


def test_unreleased_memoryview_blocks_close_and_recovers_cleanly(tmp_path: Path) -> None:
    builder = BesselRgbMipmapBuilder()
    audio = _sine(440.0, 4_096, 48_000)
    msmp_path = tmp_path / "mv_guard.msmp"
    builder.build_to_file(
        audio,
        msmp_path,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
    )

    # 1. Active payload_bytes_view() blocks close() without leaking handle; release -> close OK
    mm = MemoryMappedMipmap.open(msmp_path)
    full_mv = mm.payload_bytes_view()
    with pytest.raises(AudioProcessingError, match="exported buffer views"):
        mm.close()
    still_open_1 = not mm.is_closed
    assert still_open_1  # Handle retained so retry after release works cleanly
    full_mv.release()
    mm.close()
    assert mm.is_closed

    # 2. Active MipmapSlice.as_bytes_view() blocks close(); release -> close + unlink OK
    mm2 = MemoryMappedMipmap.open(msmp_path)
    sl = mm2.query_frame_range(0, 1_024, level_index=0)
    slice_mv = sl.as_bytes_view()
    with pytest.raises(AudioProcessingError, match="exported buffer views"):
        mm2.close()
    still_open_2 = not mm2.is_closed
    assert still_open_2
    slice_mv.release()
    mm2.close()
    assert mm2.is_closed
    msmp_path.unlink()
    assert not msmp_path.exists()


def test_write_mipmap_file_rejects_non_buffer_and_non_contiguous(tmp_path: Path) -> None:
    builder = BesselRgbMipmapBuilder()
    hdr, pay = builder.build_pyramid(
        _sine(440.0, 512, 48_000),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
    )
    with pytest.raises(ContractValidationError, match="buffer protocol"):
        write_mipmap_file(tmp_path / "bad1.msmp", hdr, cast("bytes", 12345))

    non_contig = np.asfortranarray(np.frombuffer(pay, dtype="<f4").reshape(-1, 6))
    assert not non_contig.flags.c_contiguous
    with pytest.raises(ContractValidationError, match="C-contiguous"):
        write_mipmap_file(tmp_path / "bad2.msmp", hdr, cast("bytes", non_contig))


def test_msmp_corruption_and_truncation_rejected_with_cache_integrity_error(
    tmp_path: Path,
) -> None:
    builder = BesselRgbMipmapBuilder()
    audio = _sine(440.0, 2_048, 48_000)
    good_path = tmp_path / "good.msmp"
    builder.build_to_file(
        audio,
        good_path,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
    )
    good_bytes = good_path.read_bytes()

    # Missing file
    with pytest.raises(CacheIntegrityError, match="does not exist"):
        MemoryMappedMipmap.open(tmp_path / "missing.msmp")

    # Truncated < 64 bytes
    p_tiny = tmp_path / "tiny.msmp"
    p_tiny.write_bytes(good_bytes[:32])
    with pytest.raises(CacheIntegrityError, match="Truncated"):
        MemoryMappedMipmap.open(p_tiny)

    # Corrupted magic
    p_magic = tmp_path / "bad_magic.msmp"
    bad_magic = bytearray(good_bytes)
    bad_magic[0:4] = b"BAD!"
    p_magic.write_bytes(bytes(bad_magic))
    with pytest.raises(CacheIntegrityError, match="magic"):
        MemoryMappedMipmap.open(p_magic)

    # Unsupported format version
    p_ver = tmp_path / "bad_ver.msmp"
    bad_ver = bytearray(good_bytes)
    struct.pack_into("<H", bad_ver, 4, 99)
    p_ver.write_bytes(bytes(bad_ver))
    with pytest.raises(CacheIntegrityError, match="version"):
        MemoryMappedMipmap.open(p_ver)

    # Non-zero reserved flags
    p_flags = tmp_path / "bad_flags.msmp"
    bad_flags = bytearray(good_bytes)
    struct.pack_into("<H", bad_flags, 6, 1)
    p_flags.write_bytes(bytes(bad_flags))
    with pytest.raises(CacheIntegrityError, match="flags"):
        MemoryMappedMipmap.open(p_flags)

    # Misaligned / non-canonical payload_offset
    p_off = tmp_path / "bad_off.msmp"
    bad_off = bytearray(good_bytes)
    orig_off = struct.unpack_from("<Q", bad_off, 8)[0]
    struct.pack_into("<Q", bad_off, 8, orig_off + 256)
    p_off.write_bytes(bytes(bad_off))
    with pytest.raises(CacheIntegrityError, match="payload_offset"):
        MemoryMappedMipmap.open(p_off)

    # Flipped byte inside JSON metadata
    p_json = tmp_path / "bad_json.msmp"
    bad_json = bytearray(good_bytes)
    bad_json[70] ^= 0x01
    p_json.write_bytes(bytes(bad_json))
    with pytest.raises(CacheIntegrityError, match="SHA-256"):
        MemoryMappedMipmap.open(p_json)

    # Flipped byte inside zero alignment padding
    json_len = struct.unpack_from("<I", good_bytes, 24)[0]
    if 64 + json_len < orig_off:
        p_pad = tmp_path / "bad_pad.msmp"
        bad_pad = bytearray(good_bytes)
        bad_pad[64 + json_len] = 0xFF
        p_pad.write_bytes(bytes(bad_pad))
        with pytest.raises(CacheIntegrityError, match="padding"):
            MemoryMappedMipmap.open(p_pad)

    # Truncated payload
    p_trunc = tmp_path / "trunc.msmp"
    p_trunc.write_bytes(good_bytes[:-4])
    with pytest.raises(CacheIntegrityError, match="size mismatch"):
        MemoryMappedMipmap.open(p_trunc)

    # Trailing garbage appended
    p_extra = tmp_path / "extra.msmp"
    p_extra.write_bytes(good_bytes + b"\x00\x01\x02\x03")
    with pytest.raises(CacheIntegrityError, match="size mismatch"):
        MemoryMappedMipmap.open(p_extra)

    # Payload bit-flip detected by verify_payload=True and verify_payload_integrity()
    p_flip = tmp_path / "flip.msmp"
    bad_pay = bytearray(good_bytes)
    bad_pay[orig_off + 12] ^= 0x80
    p_flip.write_bytes(bytes(bad_pay))
    with pytest.raises(CacheIntegrityError, match="payload SHA-256"):
        MemoryMappedMipmap.open(p_flip, verify_payload=True)
    # Verify open(..., verify_payload=True) released its internal mmap handle cleanly on error
    with (
        MemoryMappedMipmap.open(p_flip, verify_payload=False) as mm_flip,
        pytest.raises(CacheIntegrityError, match="payload SHA-256"),
    ):
        mm_flip.verify_payload_integrity()
    p_flip.unlink()
    assert not p_flip.exists()

    # Expected source_digest mismatch
    with pytest.raises(CacheIntegrityError, match="source_digest mismatch"):
        MemoryMappedMipmap.open(good_path, expected_source_digest=SAMPLE_SHA_B)


# ---------------------------------------------------------------------------
# 8. `MipmapCacheStore`: Sharding, Cross-Key Swap Rejection, & LRU Quota
# ---------------------------------------------------------------------------


def test_mipmap_cache_store_sharding_swap_defense_and_quota(tmp_path: Path) -> None:
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    store = MipmapCacheStore(layout=layout)
    assert store.mipmaps_dir == layout.mipmaps_cache_dir

    builder = BesselRgbMipmapBuilder()
    audio = _sine(1_200.0, 4_096, 48_000)

    key_f32 = MipmapCacheKey(
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
        dtype=MipmapDType.FLOAT32,
    )
    key_f16 = MipmapCacheKey(
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
        dtype=MipmapDType.FLOAT16,
    )
    hdr_f32, pay_f32 = builder.build_pyramid(
        audio,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
        dtype=MipmapDType.FLOAT32,
    )
    hdr_f16, pay_f16 = builder.build_pyramid(
        audio,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
        dtype=MipmapDType.FLOAT16,
    )

    assert not store.contains(key_f32)
    path_f32 = store.put(key_f32, hdr_f32, pay_f32)
    path_f16 = store.put(key_f16, hdr_f16, pay_f16)
    assert path_f32.parent == layout.mipmaps_cache_dir / SAMPLE_SHA_A[:2]
    assert store.contains(key_f32)
    assert store.contains(key_f16)

    # Cross-key mismatch on put rejected
    with pytest.raises(ContractValidationError, match="do not match"):
        store.put(key_f32, hdr_f16, pay_f16)

    # Cross-key file swap on disk MUST be rejected by contains() and open()
    saved_f32_bytes = path_f32.read_bytes()
    path_f32.write_bytes(path_f16.read_bytes())
    assert not store.contains(key_f32)
    with pytest.raises(CacheIntegrityError, match="does not match requested MipmapCacheKey"):
        store.open(key_f32)
    path_f32.write_bytes(saved_f32_bytes)
    assert store.contains(key_f32)

    # Quota eviction (oldest mtime evicted first)
    single_size = path_f32.stat().st_size
    quota_store = MipmapCacheStore(
        mipmaps_dir=tmp_path / "quota_mipmaps",
        cache_quota_bytes=single_size + 512,
    )
    key_a = MipmapCacheKey(SAMPLE_SHA_A, StemKind.BASS, 48_000, MipmapDType.FLOAT32)
    key_b = MipmapCacheKey(SAMPLE_SHA_B, StemKind.DRUMS, 48_000, MipmapDType.FLOAT32)
    hdr_a, pay_a = builder.build_pyramid(
        audio, source_digest=SAMPLE_SHA_A, stem_kind=StemKind.BASS, sample_rate_hz=48_000
    )
    hdr_b, pay_b = builder.build_pyramid(
        audio, source_digest=SAMPLE_SHA_B, stem_kind=StemKind.DRUMS, sample_rate_hz=48_000
    )
    pa = quota_store.put(key_a, hdr_a, pay_a)
    # Ensure distinct mtime ordering
    os.utime(pa, (1_000_000, 1_000_000))
    pb = quota_store.put(key_b, hdr_b, pay_b)
    assert not pa.exists()
    assert pb.exists()
    assert quota_store.total_cache_bytes() <= single_size + 512


def test_cache_key_relative_path_rejects_traversal_and_invalid_extensions() -> None:
    key = MipmapCacheKey(SAMPLE_SHA_A, StemKind.FULL_MIX, 48_000, MipmapDType.FLOAT32)
    assert key.relative_cache_path(".msmp").endswith(".msmp")
    assert key.relative_cache_path(".v1.msmp").endswith(".v1.msmp")
    for bad_ext in ("..\\evil", ".", "../bad", ".msmp ", "msmp", "", ".a/b"):
        with pytest.raises(ContractValidationError, match="extension"):
            key.relative_cache_path(bad_ext)


# ---------------------------------------------------------------------------
# 9. Real OS `spawn` Subprocess Workers: WAV, FLAC, Resampling, `.f32`, & Cancel
# ---------------------------------------------------------------------------


def test_background_worker_wav_flac_resampled_and_cache_hit(tmp_path: Path) -> None:
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )

    # 1. Stereo 48 kHz WAV
    wav_audio = _sine(120.0, 16_384, 48_000, amplitude=0.6) + _sine(
        6_000.0, 16_384, 48_000, amplitude=0.2
    )
    wav_path = tmp_path / "track.wav"
    sf.write(wav_path, wav_audio, 48_000, subtype="FLOAT")
    wav_sha = compute_streaming_sha256(wav_path)

    # 2. Stereo 44.1 kHz FLAC (source_digest=None -> auto-hashed in subprocess)
    flac_audio = _sine(1_500.0, 16_384, 44_100, amplitude=0.7)
    flac_path = tmp_path / "stem.flac"
    sf.write(flac_path, flac_audio, 44_100, subtype="PCM_24")
    flac_sha = compute_streaming_sha256(flac_path)

    # 3. Non-project sample rate WAV (22,050 Hz mono -> resampled to 48,000 Hz)
    low_sr_audio = _sine(1_200.0, 4_410, 22_050, amplitude=0.6, stereo=False)
    low_sr_wav = tmp_path / "low_sr.wav"
    sf.write(low_sr_wav, low_sr_audio, 22_050, subtype="FLOAT")

    builder = BesselRgbMipmapBuilder()
    ref_hdr, ref_pay = builder.build_pyramid(
        wav_audio,
        source_digest=wav_sha,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
    )

    with BackgroundMipmapWorker(layout=layout, max_workers=2) as worker:
        # WAV job in spawned OS child
        wav_job = worker.submit(
            source_path=wav_path,
            source_digest=wav_sha,
            verify_source_digest=True,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=48_000,
        )
        wav_res = wav_job.result(timeout=30.0)
        assert wav_job.state is MipmapJobState.SUCCEEDED
        assert wav_res.worker_pid != os.getpid()
        assert wav_res.header == ref_hdr
        assert wav_res.output_path.parent == layout.mipmaps_cache_dir / wav_sha[:2]

        with wav_res.open_memmap(verify_payload=True) as mm, mm.payload_bytes_view() as full_mv:
            assert bytes(full_mv) == ref_pay

        # Second submit hits cache immediately (no subprocess spawned)
        hit_job = worker.submit(
            source_path=wav_path,
            source_digest=wav_sha,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=48_000,
        )
        hit_res = hit_job.result(timeout=5.0)
        assert hit_res.worker_pid == os.getpid()
        assert hit_res.output_path == wav_res.output_path

        # FLAC job with auto-computed source_digest
        flac_job = worker.submit(
            source_path=flac_path,
            stem_kind=StemKind.VOCALS,
            sample_rate_hz=44_100,
            dtype=MipmapDType.FLOAT16,
        )
        flac_res = flac_job.result(timeout=30.0)
        assert flac_res.worker_pid != os.getpid()
        assert flac_res.header.source_digest == flac_sha
        assert flac_res.header.dtype is MipmapDType.FLOAT16
        with flac_res.open_memmap(verify_payload=True) as mm_flac:
            lvl0_f = mm_flac.level_view(0)
            assert float(np.median(lvl0_f[10:, MIPMAP_CHANNEL_G])) == pytest.approx(1.0, abs=1e-3)

        # Resampled 22.05 kHz -> 48 kHz WAV via build_or_load
        with worker.build_or_load(
            source_path=low_sr_wav,
            stem_kind=StemKind.OTHER,
            sample_rate_hz=48_000,
            verify_payload=True,
            timeout=30.0,
        ) as mm_resamp:
            assert mm_resamp.header.sample_rate_hz == 48_000
            expected_frames = round(4_410 * 48_000 / 22_050)
            assert abs(mm_resamp.header.total_frames - expected_frames) <= 4
            lvl0_r = mm_resamp.level_view(0)
            assert float(np.median(lvl0_r[10:, MIPMAP_CHANNEL_G])) == pytest.approx(1.0, abs=1e-3)


def test_background_worker_f32_stereo_mono_logical_digest_and_errors(tmp_path: Path) -> None:
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )

    # Stereo .f32 stem using a logical StemCacheKey-like digest (distinct from raw file SHA-256!)
    stereo_audio = _sine(100.0, 8_192, 48_000, amplitude=0.75)
    f32_stereo = write_stem_memmap(tmp_path / "bass.f32", stereo_audio, ensure_stereo=True)
    logical_digest = SAMPLE_SHA_C
    assert logical_digest != compute_streaming_sha256(f32_stereo)

    # Mono .f32 stem
    mono_audio = _sine(8_000.0, 8_192, 48_000, amplitude=0.5, stereo=False)
    f32_mono = write_stem_memmap(tmp_path / "hats.f32", mono_audio, ensure_stereo=False)

    with BackgroundMipmapWorker(layout=layout, max_workers=2) as worker:
        # Logical digest succeeds without raw-file SHA mismatch
        with worker.build_or_load(
            source_path=f32_stereo,
            source_digest=logical_digest,
            stem_kind=StemKind.BASS,
            sample_rate_hz=48_000,
            verify_payload=True,
            timeout=30.0,
        ) as mm_st:
            assert mm_st.header.source_digest == logical_digest
            assert float(np.median(mm_st.level_view(0)[10:, MIPMAP_CHANNEL_R])) == pytest.approx(
                1.0, abs=1e-4
            )

        # Opt-in verify_source_digest=True catches wrong digest with CacheIntegrityError
        bad_verify_job = worker.submit(
            source_path=f32_stereo,
            source_digest=logical_digest,
            verify_source_digest=True,
            stem_kind=StemKind.BASS,
            sample_rate_hz=48_000,
            force_rebuild=True,
        )
        with pytest.raises(CacheIntegrityError, match="SHA-256 mismatch"):
            bad_verify_job.result(timeout=30.0)
        assert bad_verify_job.state is MipmapJobState.FAILED

        # Mono .f32 stem
        with worker.build_or_load(
            source_path=f32_mono,
            stem_kind=StemKind.DRUMS,
            sample_rate_hz=48_000,
            source_format=MipmapSourceFormat.RAW_F32_MEMMAP,
            raw_channels=1,
            verify_payload=True,
            timeout=30.0,
        ) as mm_mono:
            assert mm_mono.header.total_frames == 8_192
            assert float(np.median(mm_mono.level_view(0)[10:, MIPMAP_CHANNEL_B])) == pytest.approx(
                1.0, abs=1e-4
            )

        # Missing source file propagates AudioProcessingError
        missing_job = worker.submit(
            source_path=tmp_path / "does_not_exist.wav",
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=48_000,
        )
        with pytest.raises(AudioProcessingError, match="does not exist"):
            missing_job.result(timeout=30.0)

        # Corrupted .f32 byte length propagates CacheIntegrityError
        bad_f32 = tmp_path / "corrupt.f32"
        bad_f32.write_bytes(b"\x00\x01\x02")
        bad_f32_job = worker.submit(
            source_path=bad_f32,
            stem_kind=StemKind.OTHER,
            sample_rate_hz=48_000,
        )
        with pytest.raises(CacheIntegrityError, match="Corrupted stem memmap"):
            bad_f32_job.result(timeout=30.0)


def test_real_midflight_and_queued_subprocess_cancellation_leaves_zero_zombies(
    tmp_path: Path,
) -> None:
    # Build a large 6-minute stereo .f32 stem (~132 MiB) via tiled writes so mid-flight DSP
    # takes long enough with small chunk_frames to cancel deterministically mid-stream.
    sr = 48_000
    tile = _sine(220.0, sr, sr, amplitude=0.5)
    large_f32 = tmp_path / "large_stem.f32"
    tile_bytes = memoryview(tile).cast("B")
    with large_f32.open("wb") as fh:
        for _ in range(360):  # 6 minutes = 17,280,000 stereo float32 frames
            fh.write(tile_bytes)

    small_f32 = write_stem_memmap(tmp_path / "small.f32", tile[:4_096], ensure_stereo=True)
    mipmaps_dir = tmp_path / "mipmaps"
    explicit_out_dir = tmp_path / "explicit_out"
    explicit_out = explicit_out_dir / "cancelled.msmp"

    with MipmapWorkerPool(max_workers=1) as pool:
        job_active = pool.submit(
            source_path=large_f32,
            source_digest=SAMPLE_SHA_A,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=sr,
            mipmaps_dir=mipmaps_dir,
            chunk_frames=16_384,  # ~1,055 chunks so progress ticks frequently
            output_path=explicit_out,
        )
        job_queued = pool.submit(
            source_path=small_f32,
            source_digest=SAMPLE_SHA_B,
            stem_kind=StemKind.VOCALS,
            sample_rate_hz=sr,
            mipmaps_dir=mipmaps_dir,
        )

        # Wait until spawned subprocess is genuinely running and actively streaming chunks
        assert job_active.wait_until_running(timeout=15.0)
        deadline = time.monotonic() + 10.0
        while (
            job_active.progress[0] == 0 and not job_active.is_done and time.monotonic() < deadline
        ):
            time.sleep(0.01)

        worker_pid = job_active.worker_pid
        assert worker_pid is not None
        assert worker_pid != os.getpid()

        # 1. Cancel the queued job before it ever spawns
        initial_queued_state = job_queued.state
        assert initial_queued_state is MipmapJobState.QUEUED
        assert job_queued.cancel() is True
        assert job_queued.state is MipmapJobState.CANCELLED
        with pytest.raises(MipmapCancelledError):
            job_queued.result(timeout=5.0)

        # 2. Prove active job is genuinely mid-stream, then cancel mid-flight
        assert job_active.progress[0] > 0
        assert not job_active.is_done
        assert job_active.cancel(grace_seconds=1.0) is True
        assert job_active.state is MipmapJobState.CANCELLED
        with pytest.raises(MipmapCancelledError):
            job_active.result(timeout=5.0)

        # Verify OS child process was completely reaped (zero zombie process on POSIX)
        if os.name == "posix":
            with pytest.raises(ProcessLookupError):
                os.kill(worker_pid, 0)

        # Zero leftover temp or partial output files
        if explicit_out_dir.exists():
            assert list(explicit_out_dir.rglob("*.tmp")) == []
        assert not explicit_out.exists()
        if mipmaps_dir.exists():
            assert list(mipmaps_dir.rglob("*.tmp")) == []

        # Pool remains healthy and completes a subsequent job cleanly
        followup = pool.submit(
            source_path=small_f32,
            source_digest=SAMPLE_SHA_C,
            stem_kind=StemKind.DRUMS,
            sample_rate_hz=sr,
            mipmaps_dir=mipmaps_dir,
        )
        res = followup.result(timeout=30.0)
        assert res.header.total_frames == 4_096
        with res.open_memmap(verify_payload=True) as mm_ok:
            assert mm_ok.header.source_digest == SAMPLE_SHA_C


def test_background_worker_closed_validation_and_auto_digest_cache_reuse(tmp_path: Path) -> None:
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    wav_path = tmp_path / "reuse.wav"
    sf.write(wav_path, _sine(1_000.0, 8_192, 48_000, amplitude=0.5), 48_000, subtype="FLOAT")
    wav_sha = compute_streaming_sha256(wav_path)

    worker = BackgroundMipmapWorker(layout=layout, max_workers=1)
    try:
        # 1. First submit with source_digest=None hashes and builds .msmp in child
        res1 = worker.submit(
            source_path=wav_path,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=48_000,
        ).result(timeout=30.0)
        assert res1.header.source_digest == wav_sha
        inode_before = res1.output_path.stat().st_ino

        # 2. Second submit with source_digest=None reuses cached .msmp in child (no rewrite!)
        res2 = worker.submit(
            source_path=wav_path,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=48_000,
        ).result(timeout=30.0)
        assert res2.output_path == res1.output_path
        assert res2.header == res1.header
        assert res2.output_path.stat().st_ino == inode_before

        # 3. Invalid arguments rejected BEFORE cache hit lookup on explicit digest
        with pytest.raises(ContractValidationError, match="raw_channels"):
            worker.submit(
                source_path=wav_path,
                source_digest=wav_sha,
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=48_000,
                raw_channels=3,
            )
        with pytest.raises(ContractValidationError, match="chunk_frames"):
            worker.submit(
                source_path=wav_path,
                source_digest=wav_sha,
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=48_000,
                chunk_frames=0,
            )
    finally:
        worker.close()

    # 4. Submitting on a closed worker raises AudioProcessingError EVEN on an already-cached key
    with pytest.raises(AudioProcessingError, match="already shut down"):
        worker.submit(
            source_path=wav_path,
            source_digest=wav_sha,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=48_000,
        )


def test_background_mipmap_worker_downmixes_6ch_wav_and_decodes_m4a_via_ffmpeg(
    tmp_path: Path,
) -> None:
    """BackgroundMipmapWorker supports 6ch WAV surround downmix and M4A via ffmpeg fallback."""
    import shutil
    import subprocess

    sr = 48_000
    t = np.arange(sr // 2, dtype=np.float64) / float(sr)
    ch6 = np.column_stack(
        [(0.2 * np.sin(2.0 * np.pi * (110.0 * (i + 1)) * t)).astype(np.float32) for i in range(6)]
    )
    wav6 = tmp_path / "surround_6ch.wav"
    sf.write(wav6, ch6, sr, subtype="FLOAT")
    sha6 = hashlib.sha256(wav6.read_bytes()).hexdigest()

    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    with BackgroundMipmapWorker(layout=layout, max_workers=1) as worker:
        with worker.build_or_load(
            source_path=wav6,
            source_digest=sha6,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=sr,
            timeout=30.0,
        ) as mm6:
            assert mm6.header.total_frames == sr // 2
            assert float(np.max(mm6.level_view(0)[:, MIPMAP_CHANNEL_MAX])) > 0.05

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            m4a_path = tmp_path / "track.m4a"
            wav2 = tmp_path / "stereo_in.wav"
            stereo = np.column_stack(
                [
                    (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
                    (0.3 * np.sin(2.0 * np.pi * 554.0 * t)).astype(np.float32),
                ]
            )
            sf.write(wav2, stereo, sr, subtype="PCM_16")
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-v", "error", "-i", str(wav2), "-c:a", "aac", str(m4a_path)],
                capture_output=True,
                check=False,
            )
            assert proc.returncode == 0
            sha_m4a = hashlib.sha256(m4a_path.read_bytes()).hexdigest()
            with worker.build_or_load(
                source_path=m4a_path,
                source_digest=sha_m4a,
                stem_kind=StemKind.FULL_MIX,
                sample_rate_hz=sr,
                timeout=30.0,
            ) as mm_m4a:
                assert mm_m4a.header.total_frames > 0
                assert float(np.max(mm_m4a.level_view(0)[:, MIPMAP_CHANNEL_MAX])) > 0.05


# ---------------------------------------------------------------------------
# 10. Goal 2 Slice C Forensic Remediation Regression Tests (C7, C9, M5-M7, L8)
# ---------------------------------------------------------------------------


def test_c7_midstream_soundfile_error_raises_instead_of_double_feeding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C7: Mid-stream SoundFile decode error after >=1 block raises AudioProcessingError."""
    import mashup_studio.mipmap as mipmap_mod

    sr = 48_000
    wav_path = tmp_path / "corrupt_midstream.wav"
    sf.write(wav_path, _sine(440.0, 2_048, sr, amplitude=0.5), sr, subtype="FLOAT")

    real_sf_cls = sf.SoundFile
    decode_fallback_called = False

    class _MidstreamFailSoundFile:
        def __init__(self, path: str, mode: str = "r") -> None:
            self._inner = real_sf_cls(path, mode=mode)
            self.samplerate = self._inner.samplerate
            self.channels = self._inner.channels
            self.frames = self._inner.frames

        def __enter__(self) -> _MidstreamFailSoundFile:
            self._inner.__enter__()
            return self

        def __exit__(self, *args: object) -> None:
            self._inner.__exit__(*args)

        def blocks(
            self,
            blocksize: int = 1024,
            dtype: str = "float32",
            always_2d: bool = True,
        ) -> object:
            it = self._inner.blocks(
                blocksize=blocksize,
                dtype="float32" if dtype == "float32" else "float64",
                always_2d=always_2d,
            )
            yield next(it)
            raise RuntimeError("simulated mid-stream libsndfile corrupt frame")

    def _fail_if_fallback(*_args: object, **_kwargs: object) -> object:
        nonlocal decode_fallback_called
        decode_fallback_called = True
        raise AssertionError("decode_audio_file fallback must NOT run after partial feed")

    monkeypatch.setattr(sf, "SoundFile", _MidstreamFailSoundFile)
    monkeypatch.setattr(mipmap_mod, "decode_audio_file", _fail_if_fallback)

    acc = StreamingBesselRgbAccumulator(sample_rate_hz=sr)
    with pytest.raises(AudioProcessingError, match="Mid-stream"):
        mipmap_mod._stream_source_into_accumulator(
            wav_path,
            source_format=MipmapSourceFormat.SOUNDFILE,
            sample_rate_hz=sr,
            raw_channels=2,
            chunk_frames=512,
            accumulator=acc,
            progress_callback=lambda _p, _t: None,
        )
    assert decode_fallback_called is False
    assert acc.total_frames == 512


def test_c9_l8_untrusted_msmp_recursion_overflow_and_fstat_truncation(tmp_path: Path) -> None:
    """C9 & L8: Crafted .msmp headers with deep nesting or >=1024 levels fail safely."""
    import json

    from mashup_studio.contracts import MIPMAP_FORMAT_VERSION
    from mashup_studio.mipmap import (
        _MAGIC_BYTES,
        _PREAMBLE_STRUCT,
        _PREAMBLE_TOTAL_SIZE,
        _align_up,
    )

    def _pack_msmp(header_bytes: bytes, payload: bytes = b"") -> Path:
        json_len = len(header_bytes)
        payload_offset = _align_up(_PREAMBLE_TOTAL_SIZE + json_len, MIPMAP_PAYLOAD_ALIGNMENT)
        padding = b"\x00" * (payload_offset - (_PREAMBLE_TOTAL_SIZE + json_len))
        preamble_prefix = _PREAMBLE_STRUCT.pack(
            _MAGIC_BYTES,
            MIPMAP_FORMAT_VERSION,
            0,
            payload_offset,
            len(payload),
            json_len,
            0,
        )
        digest = hashlib.sha256(preamble_prefix + header_bytes + padding).digest()
        out = tmp_path / f"crafted_{hashlib.sha256(header_bytes).hexdigest()[:8]}.msmp"
        out.write_bytes(preamble_prefix + digest + header_bytes + padding + payload)
        return out

    # 1. Deeply nested JSON -> RecursionError converted to CacheIntegrityError
    nested = (b"[" * 10_000) + (b"]" * 10_000)
    p_nested = _pack_msmp(nested)
    with pytest.raises(CacheIntegrityError, match="Corrupted mipmap JSON"):
        read_mipmap_header(p_nested)

    # 2. >= 1024 levels -> OverflowError / cap converted to CacheIntegrityError
    huge_levels = [
        {
            "level_index": i,
            "frames_per_bucket": 64,
            "bucket_count": 1,
            "byte_offset": i * 24,
            "byte_length": 24,
        }
        for i in range(1_050)
    ]
    raw_1050 = json.dumps(
        {
            "format_version": MIPMAP_FORMAT_VERSION,
            "source_digest": SAMPLE_SHA_A,
            "stem_kind": StemKind.FULL_MIX.value,
            "sample_rate_hz": 48_000,
            "total_frames": 64,
            "base_bucket_frames": 64,
            "summary_channels": MIPMAP_SUMMARY_CHANNELS,
            "dtype": MipmapDType.FLOAT32.value,
            "low_crossover_hz": MIPMAP_BAND_LOW_CROSSOVER_HZ,
            "high_crossover_hz": MIPMAP_BAND_HIGH_CROSSOVER_HZ,
            "levels": huge_levels,
            "payload_sha256": hashlib.sha256(b"").hexdigest(),
        }
    ).encode("utf-8")
    p_1050 = _pack_msmp(raw_1050)
    with pytest.raises(CacheIntegrityError):
        read_mipmap_header(p_1050)

    # 3. Excessive total_frames (> 2^50) rejected as CacheIntegrityError
    raw_huge_frames = json.dumps(
        {
            "format_version": MIPMAP_FORMAT_VERSION,
            "source_digest": SAMPLE_SHA_A,
            "stem_kind": StemKind.FULL_MIX.value,
            "sample_rate_hz": 48_000,
            "total_frames": 1 << 60,
            "base_bucket_frames": 64,
            "summary_channels": MIPMAP_SUMMARY_CHANNELS,
            "dtype": MipmapDType.FLOAT32.value,
            "low_crossover_hz": MIPMAP_BAND_LOW_CROSSOVER_HZ,
            "high_crossover_hz": MIPMAP_BAND_HIGH_CROSSOVER_HZ,
            "levels": [
                {
                    "level_index": 0,
                    "frames_per_bucket": 64,
                    "bucket_count": 1,
                    "byte_offset": 0,
                    "byte_length": 24,
                }
            ],
            "payload_sha256": hashlib.sha256(b"\x00" * 24).hexdigest(),
        }
    ).encode("utf-8")
    p_huge = _pack_msmp(raw_huge_frames, payload=b"\x00" * 24)
    with pytest.raises(CacheIntegrityError):
        read_mipmap_header(p_huge)

    # 4. L8: Truncated file caught via fstat inside open file descriptor
    builder = BesselRgbMipmapBuilder()
    valid_path = tmp_path / "valid_for_trunc.msmp"
    builder.build_to_file(
        _sine(440.0, 1_024, 48_000),
        valid_path,
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
    )
    trunc_path = tmp_path / "truncated.msmp"
    trunc_path.write_bytes(valid_path.read_bytes()[:-16])
    with pytest.raises(CacheIntegrityError, match="truncated"):
        read_mipmap_header(trunc_path)


def test_m5_m6_m7_quota_lock_prewrite_check_and_job_handle_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M5, M6, M7: Windows lock stays 1 B, pre-write quota preserves cache, proc handles closed."""
    import importlib
    import types

    import mashup_studio.mipmap as mipmap_mod

    # M5: Simulated Windows msvcrt branch does NOT append extra NUL bytes across repeated locks
    real_import = importlib.import_module
    fake_msvcrt = types.SimpleNamespace(
        LK_NBLCK=1,
        LK_UNLCK=0,
        locking=lambda _fd, _mode, _nbytes: None,
    )

    def _win_import(name: str, package: str | None = None) -> object:
        if name == "fcntl":
            raise ImportError("simulated Windows without fcntl")
        if name == "msvcrt":
            return fake_msvcrt
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _win_import)
    lock_root = tmp_path / "win_quota_lock"
    for _ in range(5):
        with mipmap_mod._cross_process_quota_lock(lock_root):
            pass
    assert (lock_root / ".quota.lock").stat().st_size == 1
    monkeypatch.setattr(importlib, "import_module", real_import)

    # M6: Oversized put() and put_from_accumulator() fail BEFORE overwriting existing cache file
    sr = 48_000
    builder = BesselRgbMipmapBuilder()
    small_hdr, small_pay = builder.build_pyramid(
        _sine(440.0, 256, sr),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )
    large_hdr, large_pay = builder.build_pyramid(
        _sine(440.0, 65_536, sr),
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
    )
    key = MipmapCacheKey(
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=sr,
        dtype=MipmapDType.FLOAT32,
    )
    cache_dir = tmp_path / "quota_preserve"
    large_store = MipmapCacheStore(mipmaps_dir=cache_dir, cache_quota_bytes=10 * 1024 * 1024)
    stored_path = large_store.put(key, small_hdr, small_pay)
    original_bytes = stored_path.read_bytes()

    tight_quota = len(original_bytes) + 64
    tight_store = MipmapCacheStore(mipmaps_dir=cache_dir, cache_quota_bytes=tight_quota)
    with pytest.raises(AudioProcessingError, match="exceeds configured cache_quota_bytes"):
        tight_store.put(key, large_hdr, large_pay)
    # Existing cached artifact must remain 100% intact!
    assert stored_path.read_bytes() == original_bytes

    acc_big = builder.create_accumulator(sample_rate_hz=sr)
    acc_big.feed(_sine(440.0, 65_536, sr))
    with pytest.raises(AudioProcessingError, match="exceeds configured cache_quota_bytes"):
        tight_store.put_from_accumulator(key, acc_big)
    assert stored_path.read_bytes() == original_bytes

    # M7: Finished MipmapJob releases _process, _parent_conn, and _watcher_thread
    wav_path = tmp_path / "job_cleanup.wav"
    sf.write(wav_path, _sine(880.0, 4_096, sr), sr, subtype="FLOAT")
    with MipmapWorkerPool(max_workers=1) as pool:
        job = pool.submit(
            source_path=wav_path,
            source_digest=SAMPLE_SHA_B,
            stem_kind=StemKind.VOCALS,
            sample_rate_hz=sr,
            mipmaps_dir=tmp_path / "pool_cache",
        )
        res = job.result(timeout=30.0)
        assert res.header.total_frames == 4_096
        # Wait briefly for watcher thread's finally cleanup block to release references
        deadline = time.monotonic() + 2.0
        while (
            job._process is not None
            or job._parent_conn is not None
            or job._watcher_thread is not None
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert job._process is None
        assert job._parent_conn is None
        assert job._watcher_thread is None
