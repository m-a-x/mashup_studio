"""Zero-mock quantitative verification tests for BS.1770-4 loudness mastering."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from numpy.typing import NDArray

from mashup_studio.contracts import (
    DEFAULT_CLUB_DJ_TARGET_LUFS,
    DEFAULT_EXPORT_TARGET_LUFS,
    DEFAULT_MIXING_REFERENCE_LUFS,
    DEFAULT_TRUE_PEAK_CEILING_DBTP,
    LUFS_GATE_FLOOR,
    AudioProcessingError,
    LoudnessMasterer,
    MasteringConfig,
    MasteringPreset,
)
from mashup_studio.mastering import (
    PyloudnormMasterer,
    apply_true_peak_limiter,
    compute_loudness_range_lu,
    master_two_pass,
    match_import_gain,
    measure_loudness,
    measure_true_peak_dbtp,
)


def _stereo_sine(
    freq_hz: float,
    amplitude: float,
    sample_rate_hz: int,
    duration_s: float,
) -> NDArray[np.float32]:
    n_frames = round(sample_rate_hz * duration_s)
    t = np.arange(n_frames, dtype=np.float64) / float(sample_rate_hz)
    mono = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    return np.ascontiguousarray(np.column_stack((mono, mono)), dtype=np.float32)


def _mono_sine(
    freq_hz: float,
    amplitude: float,
    sample_rate_hz: int,
    duration_s: float,
) -> NDArray[np.float32]:
    n_frames = round(sample_rate_hz * duration_s)
    t = np.arange(n_frames, dtype=np.float64) / float(sample_rate_hz)
    return np.ascontiguousarray(amplitude * np.sin(2.0 * np.pi * freq_hz * t), dtype=np.float32)


def test_protocol_conformance_and_no_arg_init() -> None:
    masterer = PyloudnormMasterer()
    assert isinstance(masterer, LoudnessMasterer)

    audio = _stereo_sine(1_000.0, 0.1, 48_000, 2.0)
    m_cls = masterer.measure_loudness(audio, 48_000)
    m_fn = measure_loudness(audio, 48_000)
    assert m_cls == m_fn


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
@pytest.mark.parametrize("target_lufs", [-23.0, -14.0])
def test_bs2217_1khz_stereo_reference_accuracy(
    sample_rate_hz: int,
    target_lufs: float,
) -> None:
    """ITU-R BS.2217 stereo 1 kHz reference lands within +-0.1 dB LUFS."""
    # For a 1 kHz stereo sine (L=R), 0 dBFS peak measures -0.035 LUFS under BS.1770-4
    # K-weighting, so amplitude = 10**(target_lufs / 20) sits at target_lufs +- 0.04 dB.
    amplitude = 10.0 ** (target_lufs / 20.0)
    audio = _stereo_sine(1_000.0, amplitude, sample_rate_hz, 4.0)

    meas = measure_loudness(audio, sample_rate_hz)
    assert not meas.is_below_gate_floor
    assert meas.integrated_lufs == pytest.approx(target_lufs, abs=0.1)
    assert meas.sample_peak_dbfs == pytest.approx(target_lufs, abs=0.05)
    assert meas.true_peak_dbtp >= meas.sample_peak_dbfs - 1e-6
    assert meas.loudness_range_lu < 0.25


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
def test_bs2217_25hz_sub_bass_no_essentia_underestimation(sample_rate_hz: int) -> None:
    """25 Hz stereo sub-bass matches BS.1770-4 within +-0.1 dB (no -3.37 dB Essentia bug)."""
    # Analytical BS.1770-4 K-weighting at 25 Hz: RLB HPF (38.135 Hz, Q=0.5003) attenuates
    # by -10.43 dB; combined with -0.691 dB offset, 0 dBFS stereo 25 Hz sine is -11.12 LUFS
    # (-11.09 LUFS exact bilinear transform). Essentia erroneously reads ~ -14.46 LUFS.
    audio = _stereo_sine(25.0, 0.5, sample_rate_hz, 5.0)  # -6.0206 dBFS peak
    expected_lufs = -11.09 - 6.0206

    meas = measure_loudness(audio, sample_rate_hz)
    assert not meas.is_below_gate_floor
    assert meas.integrated_lufs == pytest.approx(expected_lufs, abs=0.1)
    # Explicitly verify we are > 3.0 dB above Essentia's -3.37 dB underestimation bug
    assert meas.integrated_lufs > (expected_lufs - 3.37) + 3.0


def test_bs1770_gated_pauses_and_mono_stereo_relationship() -> None:
    sr = 48_000
    active = _stereo_sine(1_000.0, 10.0 ** (-18.0 / 20.0), sr, 10.0)
    silence = np.zeros((sr * 5, 2), dtype=np.float32)
    quiet_below_rel_gate = _stereo_sine(1_000.0, 10.0 ** (-35.0 / 20.0), sr, 5.0)

    # Silent pauses and passages > 10 LU below ungated average must be gated out
    # (ungated energy would drop by ~1.76 dB; BS.1770-4 gating stays within +-0.1 dB).
    combined = np.concatenate((active, silence, quiet_below_rel_gate, active), axis=0)
    meas_active = measure_loudness(active, sr)
    meas_combined = measure_loudness(combined, sr)
    assert meas_combined.integrated_lufs == pytest.approx(meas_active.integrated_lufs, abs=0.1)

    # Identical mono signal vs duplicated stereo signal differs by exact +3.0103 dB (10*log10(2))
    mono_1d = _mono_sine(1_000.0, 0.2, sr, 3.0)
    mono_2d = mono_1d[:, np.newaxis]
    stereo_2d = np.column_stack((mono_1d, mono_1d))
    m_1d = measure_loudness(mono_1d, sr)
    m_2d = measure_loudness(mono_2d, sr)
    m_st = measure_loudness(stereo_2d, sr)
    assert m_1d.integrated_lufs == pytest.approx(m_2d.integrated_lufs, abs=1e-6)
    assert (m_st.integrated_lufs - m_1d.integrated_lufs) == pytest.approx(
        10.0 * math.log10(2.0),
        abs=0.02,
    )


def test_loudness_range_ebu_tech_3342_dynamic_and_short_clips() -> None:
    sr = 48_000
    # 12 s dynamic passage: 6 s quiet verse (-24 LUFS) + 6 s loud chorus (-12 LUFS)
    verse = _stereo_sine(1_000.0, 10.0 ** (-24.0 / 20.0), sr, 6.0)
    chorus = _stereo_sine(1_000.0, 10.0 ** (-12.0 / 20.0), sr, 6.0)
    dynamic = np.concatenate((verse, chorus), axis=0)

    lra = compute_loudness_range_lu(dynamic, sr)
    assert 9.5 <= lra <= 12.5

    # Steady tone has near-zero LRA
    steady = _stereo_sine(1_000.0, 0.15, sr, 5.0)
    assert compute_loudness_range_lu(steady, sr) < 0.2

    # Clips shorter than 3 s and silent buffers return exact 0.0 LU
    short_clip = _stereo_sine(1_000.0, 0.25, sr, 2.5)
    assert compute_loudness_range_lu(short_clip, sr) == 0.0
    assert compute_loudness_range_lu(np.zeros((sr * 5, 2), dtype=np.float32), sr) == 0.0


@pytest.mark.parametrize("input_lufs", [-26.0, -7.0])
def test_import_gain_matching_to_minus_16_lufs(input_lufs: float) -> None:
    sr = 48_000
    audio = _stereo_sine(1_000.0, 10.0 ** (input_lufs / 20.0), sr, 3.0)
    original_copy = audio.copy()

    masterer = PyloudnormMasterer()
    matched, applied_gain_db, input_meas = masterer.match_import_gain(audio, sr)

    assert np.array_equal(audio, original_copy)
    assert matched.dtype == np.float32
    assert matched.shape == audio.shape
    assert input_meas.integrated_lufs == pytest.approx(input_lufs, abs=0.1)
    assert applied_gain_db == pytest.approx(
        DEFAULT_MIXING_REFERENCE_LUFS - input_meas.integrated_lufs,
        abs=1e-6,
    )

    out_meas = measure_loudness(matched, sr)
    assert out_meas.integrated_lufs == pytest.approx(DEFAULT_MIXING_REFERENCE_LUFS, abs=0.1)


def test_two_pass_linear_invariance_proves_zero_dynamic_pumping() -> None:
    """When peaks stay below ceiling, Pass 2 applies exact constant linear gain everywhere."""
    sr = 48_000
    t = np.arange(sr * 6, dtype=np.float64) / float(sr)
    # Slowly varying musical envelope staying well below -1 dBTP at -14 LUFS
    envelope = 0.04 + 0.08 * np.sin(2.0 * np.pi * 0.25 * t) ** 2
    left = envelope * np.sin(2.0 * np.pi * 440.0 * t)
    right = envelope * np.sin(2.0 * np.pi * 554.37 * t)
    audio = np.ascontiguousarray(np.column_stack((left, right)), dtype=np.float32)

    masterer = PyloudnormMasterer()
    mastered, report = masterer.master_two_pass(audio, sr)

    assert not report.gate_floor_bypassed
    assert report.max_limiter_reduction_db == 0.0
    assert report.output_measurement.integrated_lufs == pytest.approx(
        DEFAULT_EXPORT_TARGET_LUFS,
        abs=0.1,
    )
    assert report.output_measurement.true_peak_dbtp <= DEFAULT_TRUE_PEAK_CEILING_DBTP

    # Verify exact constant per-sample gain ratio (zero dynamic compression/pumping!)
    expected_linear = 10.0 ** (report.applied_linear_gain_db / 20.0)
    mask = np.abs(audio) > 1e-3
    ratios = mastered[mask].astype(np.float64) / audio[mask].astype(np.float64)
    assert np.allclose(ratios, expected_linear, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("preset", "target_lufs"),
    [
        (MasteringPreset.STREAMING_14_LUFS, DEFAULT_EXPORT_TARGET_LUFS),
        (MasteringPreset.CLUB_DJ_11_LUFS, DEFAULT_CLUB_DJ_TARGET_LUFS),
        (MasteringPreset.LOUD_CLUB_9_LUFS, -9.0),
    ],
)
def test_two_pass_mastering_presets(preset: MasteringPreset, target_lufs: float) -> None:
    sr = 48_000
    # Dense multi-tone signal with realistic crest factor (~6 dB)
    t = np.arange(sr * 4, dtype=np.float64) / float(sr)
    sig = (
        0.10 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 1_760.0 * t)
    )
    audio = np.ascontiguousarray(np.column_stack((sig, sig)), dtype=np.float32)

    cfg = MasteringConfig(target_lufs=target_lufs, preset=preset)
    mastered, report = master_two_pass(audio, sr, config=cfg)

    assert np.all(np.isfinite(mastered))
    assert not report.gate_floor_bypassed
    assert report.output_measurement.true_peak_dbtp <= cfg.true_peak_ceiling_dbtp + 1e-5
    assert report.output_measurement.integrated_lufs == pytest.approx(target_lufs, abs=0.15)


def test_inter_sample_true_peak_stress_and_stereo_link_smoothness() -> None:
    """Inter-sample peak > 0 dBTP (while sample peak < -1 dBFS) is smoothly limited <= -1 dBTP."""
    sr = 48_000
    n_frames = sr * 2
    n = np.arange(n_frames, dtype=np.float64)

    # Windowed Nyquist/2 cosine at +45 deg phase: sample values are +-A/sqrt(2) (-3.01 dB below A),
    # while true continuous inter-sample peaks reach +-A!
    # Choose A = 1.15 (+1.21 dBTP) -> sample peak = 0.813 (-1.80 dBFS < -1.0 dBFS!).
    window = np.hanning(n_frames)
    burst = 1.15 * window * np.cos(0.5 * np.pi * n + 0.25 * np.pi)
    # Asymmetric L/R (R = 0.5 * L) to verify stereo-linked gain preserves exact L/R imaging
    stereo = np.ascontiguousarray(np.column_stack((burst, 0.5 * burst)), dtype=np.float32)

    pre_meas = measure_loudness(stereo, sr)
    assert pre_meas.sample_peak_dbfs < -1.0
    assert pre_meas.true_peak_dbtp > 0.5

    limited, max_gr_db = apply_true_peak_limiter(
        stereo,
        sr,
        ceiling_dbtp=-1.0,
        lookahead_ms=5.0,
        release_ms=80.0,
        oversample_factor=4,
    )

    assert np.all(np.isfinite(limited))
    assert max_gr_db > 1.5
    post_tp = measure_true_peak_dbtp(limited, sr, oversample_factor=4)
    assert post_tp <= -1.0 + 1e-5

    # Verify stereo linking: R[n] / L[n] == 0.5 everywhere L[n] is non-trivial
    active = np.abs(limited[:, 0]) > 1e-4
    lr_ratio = limited[active, 1] / limited[active, 0]
    assert np.allclose(lr_ratio, 0.5, rtol=1e-5, atol=1e-5)

    # Verify smooth gain envelope (no hard-clipping flat-top step discontinuities)
    # Compare implied gain curve g[n] = limited[n, 0] / stereo[n, 0] on active samples
    gain_curve = limited[active, 0].astype(np.float64) / stereo[active, 0].astype(np.float64)
    assert np.all(gain_curve > 0.0)
    assert np.all(gain_curve <= 1.0 + 1e-5)
    max_gain_step = float(np.max(np.abs(np.diff(gain_curve))))
    assert max_gain_step < 0.02


def test_master_two_pass_limits_sharp_transients_smoothly() -> None:
    sr = 48_000
    n_frames = sr * 3
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    bed = 0.08 * np.sin(2.0 * np.pi * 220.0 * t)
    # Add short windowed transient spikes at 1.0 s and 2.0 s that overshoot ceiling after +6 dB gain
    for center_s in (1.0, 2.0):
        center = round(center_s * sr)
        half = 128
        env = np.hanning(2 * half)
        bed[center - half : center + half] += (
            0.9 * env * np.sin(2.0 * np.pi * 1_500.0 * t[center - half : center + half])
        )
    audio = np.ascontiguousarray(np.column_stack((bed, bed)), dtype=np.float32)

    cfg = MasteringConfig(target_lufs=-14.0, true_peak_ceiling_dbtp=-1.0)
    mastered, report = master_two_pass(audio, sr, config=cfg)

    assert np.all(np.isfinite(mastered))
    assert not report.gate_floor_bypassed
    assert report.max_limiter_reduction_db > 0.5
    assert report.output_measurement.true_peak_dbtp <= -1.0 + 1e-5
    assert measure_true_peak_dbtp(mastered, sr, oversample_factor=4) <= -1.0 + 1e-5


def test_gate_floor_silence_near_silent_noise_and_short_buffers() -> None:
    sr = 48_000

    # 1. Digital zeros
    zeros = np.zeros((sr * 2, 2), dtype=np.float32)
    z_meas = measure_loudness(zeros, sr)
    assert z_meas.is_below_gate_floor is True
    assert z_meas.integrated_lufs == -math.inf
    assert z_meas.sample_peak_dbfs == -math.inf
    assert z_meas.true_peak_dbtp == -math.inf
    assert z_meas.loudness_range_lu == 0.0

    z_matched, z_gain, z_in = match_import_gain(zeros, sr)
    assert z_gain == 0.0
    assert z_in.is_below_gate_floor is True
    assert np.array_equal(z_matched, zeros)

    z_mastered, z_report = master_two_pass(zeros, sr)
    assert z_report.gate_floor_bypassed is True
    assert z_report.applied_linear_gain_db == 0.0
    assert z_report.max_limiter_reduction_db == 0.0
    assert np.array_equal(z_mastered, zeros)

    # 2. Near-silent -80 LUFS noise (MUST NOT be amplified!)
    rng = np.random.default_rng(42)
    noise = (1e-4 * rng.standard_normal((sr * 3, 2))).astype(np.float32)  # ~ -80 dBFS RMS
    n_meas = measure_loudness(noise, sr)
    assert n_meas.is_below_gate_floor is True
    assert n_meas.integrated_lufs == -math.inf

    n_matched, n_gain, _ = match_import_gain(noise, sr)
    assert n_gain == 0.0
    assert np.array_equal(n_matched, noise)

    n_mastered, n_report = master_two_pass(noise, sr)
    assert n_report.gate_floor_bypassed is True
    assert n_report.applied_linear_gain_db == 0.0
    assert np.array_equal(n_mastered, noise)

    # 3. Custom gate floor (-60 LUFS) with -64 LUFS quiet tone
    quiet_64 = _stereo_sine(1_000.0, 10.0 ** (-64.0 / 20.0), sr, 2.0)
    custom_cfg = MasteringConfig(gate_floor_lufs=-60.0)
    q_mastered, q_report = master_two_pass(quiet_64, sr, config=custom_cfg)
    assert q_report.gate_floor_bypassed is True
    assert q_report.input_measurement.is_below_gate_floor is True
    assert q_report.input_measurement.integrated_lufs > LUFS_GATE_FLOOR
    assert q_report.applied_linear_gain_db == 0.0
    assert np.array_equal(q_mastered, quiet_64)

    # 4. Short clips < 0.4 s (50 ms, 200 ms, 16 samples) and empty buffer
    for n_samples in (0, 16, round(0.05 * sr), round(0.20 * sr)):
        if n_samples == 0:
            clip = np.zeros((0, 2), dtype=np.float32)
        else:
            t = np.arange(n_samples, dtype=np.float64) / float(sr)
            s = 0.1 * np.sin(2.0 * np.pi * 1_000.0 * t)
            clip = np.ascontiguousarray(np.column_stack((s, s)), dtype=np.float32)

        meas = measure_loudness(clip, sr)
        assert meas.loudness_range_lu == 0.0
        matched, gain_db, _ = match_import_gain(clip, sr)
        assert matched.shape == clip.shape
        assert np.all(np.isfinite(matched))
        assert math.isfinite(gain_db)

        mastered, report = master_two_pass(clip, sr)
        assert mastered.shape == clip.shape
        assert np.all(np.isfinite(mastered))
        if n_samples == 0:
            assert report.gate_floor_bypassed is True
        elif n_samples >= round(0.20 * sr):
            assert not report.gate_floor_bypassed
            assert report.output_measurement.integrated_lufs == pytest.approx(-14.0, abs=0.2)


def test_invalid_inputs_raise_audio_processing_error() -> None:
    sr = 48_000
    valid = _stereo_sine(1_000.0, 0.1, sr, 1.0)

    bad_nan = valid.copy()
    bad_nan[100, 0] = np.nan
    with pytest.raises(AudioProcessingError, match="NaN or infinite"):
        measure_loudness(bad_nan, sr)

    with pytest.raises(AudioProcessingError, match="sample_rate_hz"):
        measure_loudness(valid, 100)

    with pytest.raises(AudioProcessingError, match="oversample_factor"):
        measure_true_peak_dbtp(valid, sr, oversample_factor=3)

    bad_int = cast("NDArray[np.float32]", np.zeros((1000, 2), dtype=np.int16))
    with pytest.raises(AudioProcessingError, match="floating-point"):
        measure_loudness(bad_int, sr)

    with pytest.raises(AudioProcessingError, match="target_lufs"):
        match_import_gain(valid, sr, target_lufs=-80.0)

    with pytest.raises(AudioProcessingError, match="gate_floor_lufs"):
        measure_loudness(valid, sr, gate_floor_lufs=-70.1)


@pytest.mark.parametrize(
    ("amplitude", "expected_lufs"),
    [
        (2.1, 20.0 * math.log10(2.1)),  # ~+6.44 LUFS (above old +6.0 cap)
        (10.0, 20.0 * math.log10(10.0)),  # ~+20.0 LUFS unclipped float32 headroom
    ],
)
def test_hot_unclipped_float32_audio_measure_match_and_master(
    amplitude: float,
    expected_lufs: float,
) -> None:
    """Hot > +6.0 LUFS 32-bit float sums measure, gain-match, and master cleanly."""
    sr = 48_000
    hot = _stereo_sine(1_000.0, amplitude, sr, 3.0)

    meas = measure_loudness(hot, sr)
    assert not meas.is_below_gate_floor
    assert meas.integrated_lufs == pytest.approx(expected_lufs, abs=0.1)
    assert meas.sample_peak_dbfs == pytest.approx(expected_lufs, abs=0.05)
    assert meas.true_peak_dbtp >= meas.sample_peak_dbfs - 1e-6

    matched, applied_gain_db, in_meas = match_import_gain(hot, sr)
    assert in_meas == meas
    assert applied_gain_db < 0.0
    matched_meas = measure_loudness(matched, sr)
    assert matched_meas.integrated_lufs == pytest.approx(DEFAULT_MIXING_REFERENCE_LUFS, abs=0.1)

    mastered, report = master_two_pass(
        hot,
        sr,
        config=MasteringConfig(
            target_lufs=DEFAULT_EXPORT_TARGET_LUFS,
            true_peak_ceiling_dbtp=DEFAULT_TRUE_PEAK_CEILING_DBTP,
        ),
    )
    assert np.all(np.isfinite(mastered))
    assert not report.gate_floor_bypassed
    assert report.input_measurement == meas
    assert report.applied_linear_gain_db < 0.0
    assert report.output_measurement.integrated_lufs == pytest.approx(
        DEFAULT_EXPORT_TARGET_LUFS, abs=0.1
    )
    assert report.output_measurement.true_peak_dbtp <= DEFAULT_TRUE_PEAK_CEILING_DBTP + 1e-5
    assert measure_true_peak_dbtp(mastered, sr, oversample_factor=4) <= (
        DEFAULT_TRUE_PEAK_CEILING_DBTP + 1e-5
    )


def test_chunked_overlap_save_true_peak_matches_full_resample_poly_across_boundary() -> None:
    """P2-3: Chunked 4x oversampling matches full-buffer resample_poly < 0.01 dB across 65536."""
    from scipy.signal import resample_poly

    sr = 48_000
    # Span > 2 chunks (150_000 frames) with an inter-sample true peak right at 65_536 boundary
    n_frames = 150_000
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    base = 0.25 * np.sin(2.0 * np.pi * 1_000.0 * t)
    # Place an fs/4 (+0.9, +0.9, -0.9, -0.9) inter-sample overshoot burst right across 65_536
    burst = np.array([0.9, 0.9, -0.9, -0.9] * 8, dtype=np.float64)
    base[65_520 : 65_520 + burst.size] = burst
    stereo = np.ascontiguousarray(np.column_stack([base, -base]), dtype=np.float32)

    chunked_tp_db = measure_true_peak_dbtp(stereo, sr, oversample_factor=4)

    full_up = resample_poly(stereo.astype(np.float64), up=4, down=1, axis=0)
    full_tp_lin = float(np.max(np.abs(full_up)))
    full_tp_db = 20.0 * math.log10(full_tp_lin)

    assert chunked_tp_db == pytest.approx(full_tp_db, abs=0.01)

    # Also verify mastering uses public SciPy BS.1770-4 K-weighting (no private meter._filters)
    assert not hasattr(PyloudnormMasterer, "_filters")
    mastered, report = master_two_pass(stereo, sr, config=MasteringConfig())
    assert report.output_measurement.true_peak_dbtp <= DEFAULT_TRUE_PEAK_CEILING_DBTP + 1e-4
    assert np.all(np.isfinite(mastered))
