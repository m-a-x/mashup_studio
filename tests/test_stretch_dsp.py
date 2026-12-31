"""Quantitative audio verification and edge-case tests for Signalsmith Stretch DSP."""

from __future__ import annotations

import concurrent.futures
import itertools
import math
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from mashup_studio import _dsp_stretch
from mashup_studio.contracts import (
    DEFAULT_TONALITY_LIMIT_HZ,
    AudioProcessingError,
    ContractValidationError,
    PitchShiftSpec,
    StretchQualityMode,
    TimePitchStretcher,
    WarpAnchor,
)
from mashup_studio.stretch import (
    SignalsmithStretcher,
    build_constant_tempo_time_map,
    pitch_shift_for_tuning,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parent.parent


def _estimate_tone_frequency_hz(
    signal: NDArray[np.float32],
    sample_rate_hz: int,
    expected_hz: float,
) -> float:
    """Measure steady-tone frequency via Hann-windowed zero-padded FFT + parabolic peak."""
    trim = min(sample_rate_hz // 4, len(signal) // 6)
    segment = signal[trim : len(signal) - trim].astype(np.float64)
    window = np.hanning(len(segment))
    nfft = 1 << math.ceil(math.log2(max(256, len(segment) * 8)))
    spectrum = np.abs(np.fft.rfft(segment * window, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sample_rate_hz)

    mask = (freqs >= expected_hz * 0.75) & (freqs <= expected_hz * 1.25)
    indices = np.nonzero(mask)[0]
    assert len(indices) > 0, f"No FFT bins around expected frequency {expected_hz} Hz."
    peak_idx = int(indices[int(np.argmax(spectrum[indices]))])

    if 0 < peak_idx < len(spectrum) - 1:
        y0 = math.log(float(spectrum[peak_idx - 1]) + 1e-30)
        y1 = math.log(float(spectrum[peak_idx]) + 1e-30)
        y2 = math.log(float(spectrum[peak_idx + 1]) + 1e-30)
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
    else:
        delta = 0.0
    return float((peak_idx + delta) * sample_rate_hz / nfft)


def _spectral_centroid_hz(
    signal: NDArray[np.float32],
    sample_rate_hz: int,
    low_hz: float = 200.0,
    high_hz: float = 3_000.0,
) -> float:
    trim = min(sample_rate_hz // 4, len(signal) // 6)
    segment = signal[trim : len(signal) - trim].astype(np.float64)
    power = np.abs(np.fft.rfft(segment * np.hanning(len(segment)))) ** 2
    freqs = np.fft.rfftfreq(len(segment), d=1.0 / sample_rate_hz)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    total_power = float(np.sum(power[mask]))
    assert total_power > 0.0
    return float(np.sum(freqs[mask] * power[mask]) / total_power)


def _band_peak_hz(
    signal: NDArray[np.float32],
    sample_rate_hz: int,
    low_hz: float,
    high_hz: float,
) -> float:
    trim = min(sample_rate_hz // 4, len(signal) // 6)
    segment = signal[trim : len(signal) - trim].astype(np.float64)
    nfft = 1 << math.ceil(math.log2(max(256, len(segment) * 4)))
    mag = np.abs(np.fft.rfft(segment * np.hanning(len(segment)), n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sample_rate_hz)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    indices = np.nonzero(mask)[0]
    assert len(indices) > 0
    return float(freqs[indices[int(np.argmax(mag[indices]))]])


# ---------------------------------------------------------------------------
# 1. Build Metadata, Vendored MIT Headers, and Protocol Conformance
# ---------------------------------------------------------------------------


def test_compiled_extension_metadata_and_vendored_mit_headers() -> None:
    assert _dsp_stretch.CXX_STANDARD >= 201703
    assert _dsp_stretch.BUILD_OPTIMIZED is True
    assert _dsp_stretch.OPTIMIZATION_FLAG in ("-O3", "/O2")
    assert len(_dsp_stretch.SIGNALSMITH_STRETCH_VERSION) == 3
    assert _dsp_stretch.SIGNALSMITH_STRETCH_VERSION >= (1, 3, 0)

    stretch_header = REPO_ROOT / "third_party" / "signalsmith-stretch" / "signalsmith-stretch.h"
    stretch_license = REPO_ROOT / "third_party" / "signalsmith-stretch" / "LICENSE.txt"
    linear_stft = REPO_ROOT / "third_party" / "signalsmith-linear" / "stft.h"
    linear_license = REPO_ROOT / "third_party" / "signalsmith-linear" / "LICENSE.txt"
    assert stretch_header.is_file()
    assert linear_stft.is_file()
    assert "MIT License" in stretch_license.read_text(encoding="utf-8")
    assert "MIT License" in linear_license.read_text(encoding="utf-8")

    stretcher = SignalsmithStretcher()
    assert isinstance(stretcher, TimePitchStretcher)


# ---------------------------------------------------------------------------
# 2. Quantitative Verification #1: 4-Minute 48 kHz Click Track (120 -> 128 BPM)
# ---------------------------------------------------------------------------


def test_four_minute_click_track_120_to_128_bpm_sub_millisecond_alignment() -> None:
    """Every impulse across a 4-minute 48 kHz click track must land within <1.0 ms."""
    sample_rate_hz = 48_000
    duration_seconds = 240
    input_frames = sample_rate_hz * duration_seconds  # 11,520,000 frames
    source_bpm = 120.0
    target_bpm = 128.0

    frames_per_source_beat = round(sample_rate_hz * 60.0 / source_bpm)  # 24,000
    num_beats = input_frames // frames_per_source_beat  # 480 beats
    assert num_beats == 480

    click_track = np.zeros(input_frames, dtype=np.float32)
    click_track[::frames_per_source_beat] = 1.0

    stretcher = SignalsmithStretcher(quality_mode=StretchQualityMode.OFFLINE_MASTER)
    stretched = stretcher.process_constant_tempo(
        click_track,
        sample_rate_hz,
        source_bpm=source_bpm,
        target_bpm=target_bpm,
    )

    expected_output_frames = round(input_frames * (source_bpm / target_bpm))  # 10,800,000
    assert stretched.shape == (expected_output_frames,)
    assert stretched.dtype == np.float32
    assert np.all(np.isfinite(stretched))

    frames_per_target_beat = sample_rate_hz * 60.0 / target_bpm  # 22,500.0
    max_error_ms = 0.0
    errors_ms: list[float] = []
    search_radius = round(0.020 * sample_rate_hz)  # +/- 20 ms search window

    for beat_idx in range(num_beats):
        analytical_idx = round(beat_idx * frames_per_target_beat)
        lo = max(0, analytical_idx - search_radius)
        hi = min(expected_output_frames, analytical_idx + search_radius)
        window = np.abs(stretched[lo:hi])
        peak_val = float(np.max(window))
        assert peak_val > 0.2, f"Beat {beat_idx} impulse attenuated to {peak_val:.4f}."

        peak_idx = lo + int(np.argmax(window))
        error_ms = abs(peak_idx - analytical_idx) * 1000.0 / sample_rate_hz
        errors_ms.append(error_ms)
        if error_ms > max_error_ms:
            max_error_ms = error_ms

    # Sample-zero outputSeek alignment check on beat 0
    assert errors_ms[0] < 0.05, f"Beat 0 sample-zero alignment error: {errors_ms[0]:.4f} ms."
    # Every single beat across the entire 4-minute track must land within < 1.0 ms
    assert max_error_ms < 1.0, f"Max impulse error {max_error_ms:.4f} ms exceeded 1.0 ms."

    # Guard against cumulative drift between start (first 16 beats) and end (last 16 beats)
    early_mean_ms = float(np.mean(errors_ms[:16]))
    late_mean_ms = float(np.mean(errors_ms[-16:]))
    assert abs(late_mean_ms - early_mean_ms) < 0.25


# ---------------------------------------------------------------------------
# 3. Quantitative Verification #2: Steady Tones >400 Hz (<6 Cents) & Micro-Tuning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("base_freq_hz", "semitones", "formant_preserve"),
    [
        (440.0, -4, False),
        (440.0, -2, True),
        (440.0, 3, False),
        (440.0, 3, True),
        (660.0, -3, True),
        (1_000.0, -4, True),
        (1_000.0, 2, False),
        (1_000.0, 5, True),
        (2_000.0, -2, True),
        (4_000.0, 3, False),
    ],
)
def test_steady_tones_above_400hz_transpose_within_6_cents(
    base_freq_hz: float,
    semitones: int,
    formant_preserve: bool,
) -> None:
    sample_rate_hz = 48_000
    t = np.arange(sample_rate_hz * 2, dtype=np.float64) / sample_rate_hz
    tone = (0.5 * np.sin(2.0 * np.pi * base_freq_hz * t)).astype(np.float32)

    stretcher = SignalsmithStretcher()
    shifted = stretcher.process_offline(
        tone,
        sample_rate_hz,
        time_map=(),
        pitch_shift=PitchShiftSpec(
            semitone_interval=semitones,
            formant_preserve=formant_preserve,
            tonality_limit_hz=DEFAULT_TONALITY_LIMIT_HZ,
        ),
    )

    assert shifted.shape == tone.shape
    expected_hz = base_freq_hz * (2.0 ** (semitones / 12.0))
    measured_hz = _estimate_tone_frequency_hz(shifted, sample_rate_hz, expected_hz)
    cents_error = 1200.0 * math.log2(measured_hz / expected_hz)
    assert abs(cents_error) < 6.0, (
        f"f0={base_freq_hz} Hz, {semitones:+d} st (formant_preserve={formant_preserve}): "
        f"expected {expected_hz:.2f} Hz, measured {measured_hz:.2f} Hz ({cents_error:+.2f} cents)."
    )


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
def test_simultaneous_tempo_warp_and_micro_tuning_cent_shift(sample_rate_hz: int) -> None:
    """Simultaneous 120->128 BPM stretch + (delta_s + 12*log2(f_master/f_track)) shift."""
    source_tuning_hz = 432.0
    master_tuning_hz = 440.0
    semitone_interval = 2

    t = np.arange(sample_rate_hz * 2, dtype=np.float64) / sample_rate_hz
    tone_432 = (0.5 * np.sin(2.0 * np.pi * source_tuning_hz * t)).astype(np.float32)

    stretcher = SignalsmithStretcher()
    pitch_spec = pitch_shift_for_tuning(
        semitone_interval=semitone_interval,
        source_tuning_hz=source_tuning_hz,
        master_tuning_hz=master_tuning_hz,
        formant_preserve=True,
    )
    expected_net = semitone_interval + 12.0 * math.log2(master_tuning_hz / source_tuning_hz)
    assert pitch_spec.net_semitones == pytest.approx(expected_net, abs=1e-9)

    out_via_spec = stretcher.process_constant_tempo(
        tone_432,
        sample_rate_hz,
        source_bpm=120.0,
        target_bpm=128.0,
        pitch_shift=pitch_spec,
    )
    out_via_tuning = stretcher.process_constant_tempo(
        tone_432,
        sample_rate_hz,
        source_bpm=120.0,
        target_bpm=128.0,
        semitone_interval=semitone_interval,
        source_tuning_hz=source_tuning_hz,
        master_tuning_hz=master_tuning_hz,
        formant_preserve=True,
    )

    expected_frames = round(len(tone_432) * (120.0 / 128.0))
    assert out_via_spec.shape == (expected_frames,)
    assert out_via_tuning.shape == (expected_frames,)
    assert np.allclose(out_via_spec, out_via_tuning, atol=1e-6)

    expected_hz = master_tuning_hz * (2.0 ** (semitone_interval / 12.0))
    measured_hz = _estimate_tone_frequency_hz(out_via_spec, sample_rate_hz, expected_hz)
    cents_error = 1200.0 * math.log2(measured_hz / expected_hz)
    assert abs(cents_error) < 6.0, (
        f"432->440 Hz + {semitone_interval:+d} st @ {sample_rate_hz} Hz: "
        f"expected {expected_hz:.2f} Hz, got {measured_hz:.2f} Hz ({cents_error:+.2f} cents)."
    )


def test_pitch_shift_for_tuning_normalizes_large_detuning_offsets() -> None:
    """Detuning beyond +/-100 cents folds cleanly into semitone_interval + residual cents."""
    spec = pitch_shift_for_tuning(
        semitone_interval=0,
        source_tuning_hz=400.0,
        master_tuning_hz=440.0,
    )
    expected_semitones = 12.0 * math.log2(440.0 / 400.0)
    assert spec.semitone_interval == 2
    assert -50.0 <= spec.micro_tuning_cents <= 50.0
    assert spec.net_semitones == pytest.approx(expected_semitones, abs=1e-9)


# ---------------------------------------------------------------------------
# 4. Quantitative Verification #3: Stereo Drum Mono-Sum RMS Loss (<1.5 dB)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("semitones", [0, 2, -2])
def test_stereo_drum_impulses_mono_sum_loses_less_than_1_5_db_rms(semitones: int) -> None:
    """Joint stereo phase coherence preserves mono-summed drum RMS within <1.5 dB."""
    sample_rate_hz = 48_000
    duration_seconds = 8
    n_in = sample_rate_hz * duration_seconds
    drums = np.zeros((n_in, 2), dtype=np.float32)

    rng = np.random.default_rng(2026)
    hit_len = int(0.08 * sample_rate_hz)
    th = np.arange(hit_len, dtype=np.float64) / sample_rate_hz
    # Synthesize punchy pitch-swept kick + broadband transient attack + subtle stereo ambience
    kick = np.sin(2.0 * np.pi * (52.0 * th + 110.0 * 0.015 * (1.0 - np.exp(-th / 0.015)))) * np.exp(
        -th / 0.025
    )
    transient = rng.standard_normal(hit_len) * np.exp(-th / 0.004)
    hit_left = (0.72 * kick + 0.28 * transient).astype(np.float32)
    hit_right = (
        0.72 * kick + 0.26 * transient + 0.04 * rng.standard_normal(hit_len) * np.exp(-th / 0.006)
    ).astype(np.float32)

    step = round(sample_rate_hz * 60.0 / 120.0)
    for beat_idx in range(n_in // step):
        start = beat_idx * step
        drums[start : start + hit_len, 0] += hit_left
        drums[start : start + hit_len, 1] += hit_right

    stretcher = SignalsmithStretcher()
    stretched = stretcher.process_constant_tempo(
        drums,
        sample_rate_hz,
        source_bpm=120.0,
        target_bpm=128.0,
        pitch_shift=PitchShiftSpec(semitone_interval=semitones, formant_preserve=False),
    )

    assert stretched.ndim == 2
    assert stretched.shape[1] == 2
    assert stretched.dtype == np.float32
    assert np.all(np.isfinite(stretched))

    def mono_sum_loss_db(stereo: NDArray[np.float32]) -> float:
        left = stereo[:, 0].astype(np.float64)
        right = stereo[:, 1].astype(np.float64)
        stereo_power = 0.5 * (float(np.mean(left * left)) + float(np.mean(right * right)))
        mono = 0.5 * (left + right)
        mono_power = float(np.mean(mono * mono))
        assert stereo_power > 0.0
        assert mono_power > 0.0
        return 10.0 * math.log10(stereo_power / mono_power)

    in_loss_db = mono_sum_loss_db(drums)
    out_loss_db = mono_sum_loss_db(stretched)
    assert out_loss_db < 1.5, f"Mono-summed RMS loss {out_loss_db:.3f} dB >= 1.5 dB."
    assert (out_loss_db - in_loss_db) < 0.5, (
        f"Additional stereo phase cancellation {(out_loss_db - in_loss_db):.3f} dB too high."
    )


# ---------------------------------------------------------------------------
# 5. Dynamic Keyframe Maps, Tonality Limit, and Formant Preservation
# ---------------------------------------------------------------------------


def test_dynamic_block_ratio_keyframe_map_variable_tempo_accuracy() -> None:
    """Multi-segment variable-tempo keyframe maps track every anchor within <1.0 ms."""
    sample_rate_hz = 48_000
    beat_in = 24_000  # 120 BPM
    num_beats = 36
    n_in = num_beats * beat_in  # 18 seconds

    click = np.zeros(n_in, dtype=np.float32)
    click[::beat_in] = 1.0

    # Three tempo regimes: 120->132 BPM, 120->108 BPM, 120->128 BPM
    anchors = (
        WarpAnchor(source_frame=0, target_frame=0),
        WarpAnchor(source_frame=12 * beat_in, target_frame=round(12 * beat_in * 120.0 / 132.0)),
        WarpAnchor(
            source_frame=24 * beat_in,
            target_frame=round(12 * beat_in * 120.0 / 132.0) + round(12 * beat_in * 120.0 / 108.0),
        ),
        WarpAnchor(
            source_frame=n_in,
            target_frame=(
                round(12 * beat_in * 120.0 / 132.0)
                + round(12 * beat_in * 120.0 / 108.0)
                + round(12 * beat_in * 120.0 / 128.0)
            ),
        ),
    )

    stretcher = SignalsmithStretcher()
    warped = stretcher.process_offline(
        click,
        sample_rate_hz,
        time_map=anchors,
        pitch_shift=PitchShiftSpec(),
    )
    assert warped.shape == (anchors[-1].target_frame,)

    def analytical_target(src_frame: int) -> float:
        for a, b in itertools.pairwise(anchors):
            if a.source_frame <= src_frame <= b.source_frame:
                frac = (src_frame - a.source_frame) / (b.source_frame - a.source_frame)
                return a.target_frame + frac * (b.target_frame - a.target_frame)
        raise AssertionError(f"Unmapped source frame {src_frame}")

    search_radius = round(0.020 * sample_rate_hz)
    max_error_ms = 0.0
    for beat_idx in range(num_beats):
        expected = round(analytical_target(beat_idx * beat_in))
        lo = max(0, expected - search_radius)
        hi = min(len(warped), expected + search_radius)
        peak_idx = lo + int(np.argmax(np.abs(warped[lo:hi])))
        error_ms = abs(peak_idx - expected) * 1000.0 / sample_rate_hz
        max_error_ms = max(max_error_ms, error_ms)

    assert max_error_ms < 1.0, f"Variable-tempo max impulse error: {max_error_ms:.4f} ms."


def test_tonality_limit_8khz_tapers_high_frequencies() -> None:
    """Frequencies below 8 kHz transpose normally while frequencies above 8 kHz taper to 1:1."""
    sample_rate_hz = 48_000
    t = np.arange(sample_rate_hz * 2, dtype=np.float64) / sample_rate_hz
    two_tone = (
        0.3 * np.sin(2.0 * np.pi * 1_000.0 * t) + 0.3 * np.sin(2.0 * np.pi * 12_000.0 * t)
    ).astype(np.float32)

    semitones = 4
    mult = 2.0 ** (semitones / 12.0)
    stretcher = SignalsmithStretcher()

    limited = stretcher.process_offline(
        two_tone,
        sample_rate_hz,
        time_map=(),
        pitch_shift=PitchShiftSpec(
            semitone_interval=semitones,
            formant_preserve=False,
            tonality_limit_hz=8_000.0,
        ),
    )
    unlimited = stretcher.process_offline(
        two_tone,
        sample_rate_hz,
        time_map=(),
        pitch_shift=PitchShiftSpec(
            semitone_interval=semitones,
            formant_preserve=False,
            tonality_limit_hz=20_000.0,
        ),
    )

    # 1,000 Hz transposes identically in both runs
    assert _band_peak_hz(limited, sample_rate_hz, 900.0, 1_600.0) == pytest.approx(
        1_000.0 * mult, abs=15.0
    )
    assert _band_peak_hz(unlimited, sample_rate_hz, 900.0, 1_600.0) == pytest.approx(
        1_000.0 * mult, abs=15.0
    )

    # 12,000 Hz follows Signalsmith's tapered map when tonality_limit_hz=8000 Hz
    expected_tapered_hz = 12_000.0 + (mult - 1.0) * (8_000.0 / math.sqrt(mult))
    expected_linear_hz = 12_000.0 * mult
    high_limited = _band_peak_hz(limited, sample_rate_hz, 12_000.0, 17_000.0)
    high_unlimited = _band_peak_hz(unlimited, sample_rate_hz, 12_000.0, 17_000.0)
    assert high_limited == pytest.approx(expected_tapered_hz, abs=50.0)
    assert high_unlimited == pytest.approx(expected_linear_hz, abs=50.0)
    assert high_unlimited - high_limited > 1_000.0


def test_pitch_compensated_formant_preservation_and_formant_base() -> None:
    """Formant preservation locks vocal formant envelope while shifting fundamental pitch."""
    sample_rate_hz = 48_000
    t = np.arange(sample_rate_hz * 2, dtype=np.float64) / sample_rate_hz
    f0 = 180.0
    vowel = np.zeros_like(t)
    for harmonic in range(1, 25):
        fh = harmonic * f0
        envelope = math.exp(-0.5 * ((fh - 800.0) / 160.0) ** 2)
        vowel += envelope * np.sin(2.0 * np.pi * fh * t)
    vowel_f32 = (0.5 * vowel / np.max(np.abs(vowel))).astype(np.float32)

    orig_centroid = _spectral_centroid_hz(vowel_f32, sample_rate_hz)

    stretcher = SignalsmithStretcher()
    preserved_fixed = stretcher.process_offline(
        vowel_f32,
        sample_rate_hz,
        time_map=(),
        pitch_shift=PitchShiftSpec(
            semitone_interval=5,
            formant_preserve=True,
            formant_base_hz=180.0,
        ),
    )
    preserved_auto = stretcher.process_offline(
        vowel_f32,
        sample_rate_hz,
        time_map=(),
        pitch_shift=PitchShiftSpec(
            semitone_interval=5,
            formant_preserve=True,
            formant_base_hz=0.0,
        ),
    )
    unpreserved = stretcher.process_offline(
        vowel_f32,
        sample_rate_hz,
        time_map=(),
        pitch_shift=PitchShiftSpec(
            semitone_interval=5,
            formant_preserve=False,
            formant_base_hz=180.0,
        ),
    )

    centroid_fixed = _spectral_centroid_hz(preserved_fixed, sample_rate_hz)
    centroid_auto = _spectral_centroid_hz(preserved_auto, sample_rate_hz)
    centroid_unpreserved = _spectral_centroid_hz(unpreserved, sample_rate_hz)

    assert abs(centroid_fixed - orig_centroid) < 100.0
    assert abs(centroid_auto - orig_centroid) < 120.0
    assert centroid_unpreserved - orig_centroid > 200.0

    # Explicit formant shift moves the spectral envelope independently of pitch
    brighter = SignalsmithStretcher(formant_semitones=3.0).process_offline(
        vowel_f32,
        sample_rate_hz,
        time_map=(),
        pitch_shift=PitchShiftSpec(
            semitone_interval=0, formant_preserve=True, formant_base_hz=180.0
        ),
    )
    darker = SignalsmithStretcher(formant_semitones=-3.0).process_offline(
        vowel_f32,
        sample_rate_hz,
        time_map=(),
        pitch_shift=PitchShiftSpec(
            semitone_interval=0, formant_preserve=True, formant_base_hz=180.0
        ),
    )
    assert _spectral_centroid_hz(brighter, sample_rate_hz) > orig_centroid + 80.0
    assert _spectral_centroid_hz(darker, sample_rate_hz) < orig_centroid - 80.0


def test_simultaneous_dynamic_keyframe_map_pitch_micro_tuning_and_formant_preservation() -> None:
    """Single-pass multi-segment warp + fractional pitch/micro-tuning + formant preservation."""
    sample_rate_hz = 48_000
    beat_in = 24_000  # 120 BPM (0.5 s per beat)
    beats_per_regime = 12
    regime_bpms = (132.0, 108.0, 128.0)  # speedup, slowdown, speedup
    n_in = len(regime_bpms) * beats_per_regime * beat_in  # 18 seconds

    source_tuning_hz = 432.0
    master_tuning_hz = 440.0
    semitone_interval = 3
    f0 = source_tuning_hz / 2.0  # 216 Hz (2nd harmonic = 432 Hz)

    # Synthesize a 3-regime signal where each 12-beat regime has:
    # - beats 0..5: crisp beat-grid impulses (<1.0 ms timing check)
    # - beats 6..11: formant-shaped harmonic vowel (<6 cents pitch + formant centroid check)
    vowel_frames = 6 * beat_in
    t_vowel = np.arange(vowel_frames, dtype=np.float64) / sample_rate_hz
    vowel_raw = np.zeros(vowel_frames, dtype=np.float64)
    for harmonic in range(1, 23):
        fh = harmonic * f0
        envelope = math.exp(-0.5 * ((fh - 900.0) / 180.0) ** 2)
        vowel_raw += envelope * np.sin(2.0 * np.pi * fh * t_vowel)
    fade = round(0.05 * sample_rate_hz)
    taper = np.ones(vowel_frames, dtype=np.float64)
    taper[:fade] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    taper[-fade:] = taper[:fade][::-1]
    vowel_chunk = (0.5 * vowel_raw / np.max(np.abs(vowel_raw)) * taper).astype(np.float32)
    orig_centroid = _spectral_centroid_hz(vowel_chunk, sample_rate_hz)

    composite = np.zeros(n_in, dtype=np.float32)
    impulse_source_frames: list[int] = []
    vowel_source_spans: list[tuple[int, int]] = []
    for regime_idx in range(len(regime_bpms)):
        base_frame = regime_idx * beats_per_regime * beat_in
        for beat_offset in range(6):
            pos = base_frame + beat_offset * beat_in
            composite[pos] = 1.0
            impulse_source_frames.append(pos)
        vowel_start = base_frame + 6 * beat_in
        vowel_end = base_frame + 12 * beat_in
        composite[vowel_start:vowel_end] = vowel_chunk
        vowel_source_spans.append((vowel_start, vowel_end))

    # Build strictly monotonic 4-anchor dynamic keyframe map across all three tempo regimes
    anchors_list = [WarpAnchor(source_frame=0, target_frame=0)]
    cum_src = 0
    cum_tgt = 0
    for target_bpm in regime_bpms:
        seg_src = beats_per_regime * beat_in
        seg_tgt = round(seg_src * 120.0 / target_bpm)
        cum_src += seg_src
        cum_tgt += seg_tgt
        anchors_list.append(WarpAnchor(source_frame=cum_src, target_frame=cum_tgt))
    anchors = tuple(anchors_list)

    pitch_preserved = pitch_shift_for_tuning(
        semitone_interval=semitone_interval,
        source_tuning_hz=source_tuning_hz,
        master_tuning_hz=master_tuning_hz,
        formant_preserve=True,
        formant_base_hz=f0,
        tonality_limit_hz=DEFAULT_TONALITY_LIMIT_HZ,
    )
    pitch_unpreserved = pitch_shift_for_tuning(
        semitone_interval=semitone_interval,
        source_tuning_hz=source_tuning_hz,
        master_tuning_hz=master_tuning_hz,
        formant_preserve=False,
        formant_base_hz=f0,
        tonality_limit_hz=DEFAULT_TONALITY_LIMIT_HZ,
    )
    expected_net = semitone_interval + 12.0 * math.log2(master_tuning_hz / source_tuning_hz)
    assert pitch_preserved.net_semitones == pytest.approx(expected_net, abs=1e-9)

    stretcher = SignalsmithStretcher(quality_mode=StretchQualityMode.OFFLINE_MASTER)
    out_preserved = stretcher.process_offline(
        composite,
        sample_rate_hz,
        time_map=anchors,
        pitch_shift=pitch_preserved,
    )
    out_unpreserved = stretcher.process_offline(
        composite,
        sample_rate_hz,
        time_map=anchors,
        pitch_shift=pitch_unpreserved,
    )

    assert out_preserved.shape == (anchors[-1].target_frame,)
    assert out_preserved.dtype == np.float32
    assert np.all(np.isfinite(out_preserved))
    assert out_unpreserved.shape == out_preserved.shape
    assert np.all(np.isfinite(out_unpreserved))

    def analytical_target(src_frame: int) -> float:
        for a, b in itertools.pairwise(anchors):
            if a.source_frame <= src_frame <= b.source_frame:
                frac = (src_frame - a.source_frame) / (b.source_frame - a.source_frame)
                return a.target_frame + frac * (b.target_frame - a.target_frame)
        raise AssertionError(f"Unmapped source frame {src_frame}")

    # 1. Verify every impulse across all 3 tempo regimes lands within <1.0 ms
    search_radius = round(0.020 * sample_rate_hz)
    max_error_ms = 0.0
    for src_pos in impulse_source_frames:
        expected_tgt = round(analytical_target(src_pos))
        lo = max(0, expected_tgt - search_radius)
        hi = min(len(out_preserved), expected_tgt + search_radius)
        window = np.abs(out_preserved[lo:hi])
        assert float(np.max(window)) > 0.15, f"Impulse at src={src_pos} severely attenuated."
        peak_idx = lo + int(np.argmax(window))
        error_ms = abs(peak_idx - expected_tgt) * 1000.0 / sample_rate_hz
        max_error_ms = max(max_error_ms, error_ms)
    assert max_error_ms < 1.0, (
        f"Simultaneous warp+pitch+formant max impulse error {max_error_ms:.4f} ms >= 1.0 ms."
    )

    # 2. Verify fractional semitone + micro-tuning pitch accuracy (<6 cents) and
    #    pitch-compensated formant preservation in every tempo regime
    expected_h2_hz = master_tuning_hz * (2.0 ** (semitone_interval / 12.0))
    for regime_idx, (src_start, src_end) in enumerate(vowel_source_spans):
        tgt_start = round(analytical_target(src_start))
        tgt_end = round(analytical_target(src_end))
        seg_preserved = out_preserved[tgt_start:tgt_end]
        seg_unpreserved = out_unpreserved[tgt_start:tgt_end]

        measured_hz = _estimate_tone_frequency_hz(seg_preserved, sample_rate_hz, expected_h2_hz)
        cents_error = 1200.0 * math.log2(measured_hz / expected_h2_hz)
        assert abs(cents_error) < 6.0, (
            f"Regime {regime_idx} ({regime_bpms[regime_idx]} BPM): "
            f"expected {expected_h2_hz:.2f} Hz, "
            f"measured {measured_hz:.2f} Hz ({cents_error:+.2f} cents)."
        )

        centroid_preserved = _spectral_centroid_hz(seg_preserved, sample_rate_hz)
        centroid_unpreserved = _spectral_centroid_hz(seg_unpreserved, sample_rate_hz)
        assert abs(centroid_preserved - orig_centroid) < 120.0, (
            f"Regime {regime_idx}: formant centroid drifted to {centroid_preserved:.1f} Hz "
            f"(orig {orig_centroid:.1f} Hz)."
        )
        assert centroid_unpreserved - orig_centroid > 150.0, (
            f"Regime {regime_idx}: unpreserved centroid {centroid_unpreserved:.1f} Hz "
            f"did not shift above orig {orig_centroid:.1f} Hz."
        )
        assert abs(centroid_preserved - orig_centroid) < abs(centroid_unpreserved - orig_centroid)


# ---------------------------------------------------------------------------
# 6. Edge Cases, Streaming API, Silence Resumption, and Error Validation
# ---------------------------------------------------------------------------


def test_long_silence_resumption_and_short_or_empty_clips() -> None:
    sample_rate_hz = 48_000
    stretcher = SignalsmithStretcher()

    # 2 seconds of pure silence followed by 120 BPM impulses (exercises silenceCounter fast-path)
    sil_click = np.zeros(sample_rate_hz * 6, dtype=np.float32)
    sil_click[sample_rate_hz * 2 :: 24_000] = 1.0
    out_sil = stretcher.process_constant_tempo(
        sil_click, sample_rate_hz, source_bpm=120.0, target_bpm=128.0
    )
    for k in range(8):
        expected = round((sample_rate_hz * 2 + k * 24_000) * 120.0 / 128.0)
        lo = max(0, expected - 1_000)
        hi = min(len(out_sil), expected + 1_000)
        peak_idx = lo + int(np.argmax(np.abs(out_sil[lo:hi])))
        assert abs(peak_idx - expected) * 1000.0 / sample_rate_hz < 1.0

    # Empty mono (1D and 2D) and stereo inputs
    empty_mono = np.zeros(0, dtype=np.float32)
    empty_mono_2d = np.zeros((0, 1), dtype=np.float32)
    empty_stereo = np.zeros((0, 2), dtype=np.float32)
    assert stretcher.process_offline(
        empty_mono, sample_rate_hz, time_map=(), pitch_shift=PitchShiftSpec()
    ).shape == (0,)
    assert stretcher.process_offline(
        empty_mono_2d, sample_rate_hz, time_map=(), pitch_shift=PitchShiftSpec()
    ).shape == (0, 1)
    assert stretcher.process_offline(
        empty_stereo, sample_rate_hz, time_map=(), pitch_shift=PitchShiftSpec()
    ).shape == (0, 2)

    # 2D single-channel shape (frames, 1) is preserved
    mono_2d = np.zeros((4_800, 1), dtype=np.float32)
    mono_2d[0, 0] = 1.0
    res_mono_2d = stretcher.process_constant_tempo(
        mono_2d, sample_rate_hz, source_bpm=120.0, target_bpm=128.0
    )
    assert res_mono_2d.shape == (round(4_800 * 120.0 / 128.0), 1)
    assert res_mono_2d.dtype == np.float32

    # Very short clips shorter than outputSeekLength (~5760 frames)
    for length in (1, 64, 512, 1_440, 2_880):
        short_mono = np.zeros(length, dtype=np.float32)
        short_mono[0] = 0.8
        res = stretcher.process_constant_tempo(
            short_mono, sample_rate_hz, source_bpm=120.0, target_bpm=128.0
        )
        assert res.dtype == np.float32
        assert res.ndim == 1
        assert len(res) == max(1, round(length * 120.0 / 128.0))
        assert np.all(np.isfinite(res))


def test_offset_time_maps_live_preview_and_non_contiguous_inputs() -> None:
    sample_rate_hz = 48_000
    stretcher = SignalsmithStretcher()

    # Leading silence anchor: source 0 lands at target 4800
    sig = np.zeros(48_000, dtype=np.float32)
    sig[0] = 1.0
    sig[24_000] = 1.0
    shifted_out = stretcher.process_offline(
        sig,
        sample_rate_hz,
        time_map=(WarpAnchor(0, 4_800), WarpAnchor(48_000, 52_800)),
        pitch_shift=PitchShiftSpec(),
    )
    assert shifted_out.shape == (52_800,)
    assert np.all(shifted_out[:4_800] == 0.0)
    peak_0 = 4_700 + int(np.argmax(np.abs(shifted_out[4_700:4_900])))
    assert abs(peak_0 - 4_800) <= 2

    # Source start offset anchor: source 24,000 lands at target 0
    cropped_out = stretcher.process_offline(
        sig,
        sample_rate_hz,
        time_map=(WarpAnchor(24_000, 0), WarpAnchor(48_000, 24_000)),
        pitch_shift=PitchShiftSpec(),
    )
    assert cropped_out.shape == (24_000,)
    assert int(np.argmax(np.abs(cropped_out[:200]))) <= 2

    # Non-contiguous float32 and float64 stereo slices coerced cleanly and deterministically
    stereo_f64 = np.zeros((96_000, 2), dtype=np.float64)
    stereo_f64[::2, 0] = 0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(48_000) / sample_rate_hz)
    stereo_f64[::2, 1] = stereo_f64[::2, 0]
    sliced_f64 = cast("NDArray[np.float32]", stereo_f64[::2, ::-1])
    assert not sliced_f64.flags.c_contiguous

    out_a = stretcher.process_constant_tempo(
        sliced_f64,
        sample_rate_hz,
        source_bpm=120.0,
        target_bpm=125.0,
    )
    out_b = stretcher.process_constant_tempo(
        sliced_f64,
        sample_rate_hz,
        source_bpm=120.0,
        target_bpm=125.0,
    )
    assert out_a.dtype == np.float32
    assert out_a.shape == (round(48_000 * 120.0 / 125.0), 2)
    assert np.array_equal(out_a, out_b)

    # Live preview mode (presetCheaper + split_computation=True)
    live = SignalsmithStretcher(quality_mode=StretchQualityMode.LIVE_PREVIEW)
    assert live.split_computation is True
    live_out = live.process_constant_tempo(sig, sample_rate_hz, source_bpm=120.0, target_bpm=128.0)
    assert live_out.shape == (round(48_000 * 120.0 / 128.0),)
    assert np.all(np.isfinite(live_out))


def test_stateful_streaming_extension_api_and_error_paths() -> None:
    sample_rate_hz = 48_000
    engine = _dsp_stretch.SignalsmithStretch(seed=7)

    with pytest.raises(RuntimeError, match="configured"):
        _ = engine.input_latency

    engine.preset_default(2, sample_rate_hz, split_computation=False)
    assert engine.channels == 2
    assert engine.block_samples == 5_760
    assert engine.interval_samples == 1_440
    assert engine.split_computation is False
    assert engine.input_latency > 0
    assert engine.output_latency > 0
    assert engine.seek_length == engine.block_samples + engine.interval_samples

    engine.set_transpose_semitones(2.0, 8_000.0 / sample_rate_hz)
    engine.set_formant_semitones(0.0, compensate_pitch=True)
    engine.set_formant_base(200.0 / sample_rate_hz)

    rate = 128.0 / 120.0
    seek_len = engine.output_seek_length(rate)
    assert seek_len > engine.input_latency

    buf = np.zeros((sample_rate_hz, 2), dtype=np.float32)
    buf[0, :] = 1.0
    engine.output_seek(buf[:seek_len])
    chunk = engine.process(buf[seek_len : seek_len + 1_536], 1_440)
    assert chunk.shape == (1_440, 2)
    assert chunk.dtype == np.float32
    tail = engine.flush(1_440)
    assert tail.shape == (1_440, 2)

    with pytest.raises(ValueError, match="Expected 2 channel"):
        engine.process(np.zeros((1_024, 1), dtype=np.float32), 1_024)

    # Error validation via high-level wrapper
    stretcher = SignalsmithStretcher()
    bad_nan = np.array([0.0, np.nan, 0.0], dtype=np.float32)
    with pytest.raises(AudioProcessingError, match="NaN"):
        stretcher.process_offline(
            bad_nan, sample_rate_hz, time_map=(), pitch_shift=PitchShiftSpec()
        )

    bad_inf = np.array([0.0, -np.inf, 0.0], dtype=np.float32)
    with pytest.raises(AudioProcessingError, match="Inf"):
        stretcher.process_offline(
            bad_inf, sample_rate_hz, time_map=(), pitch_shift=PitchShiftSpec()
        )

    valid = np.zeros(4_096, dtype=np.float32)
    with pytest.raises(AudioProcessingError, match="strictly increasing"):
        stretcher.process_offline(
            valid,
            sample_rate_hz,
            time_map=(WarpAnchor(1_000, 1_000), WarpAnchor(1_000, 2_000)),
            pitch_shift=PitchShiftSpec(),
        )

    with pytest.raises(AudioProcessingError, match="exceeds input frames"):
        stretcher.process_offline(
            valid,
            sample_rate_hz,
            time_map=(WarpAnchor(0, 0), WarpAnchor(10_000, 10_000)),
            pitch_shift=PitchShiftSpec(),
        )

    with pytest.raises(AudioProcessingError, match="Nyquist"):
        stretcher.process_offline(
            valid,
            44_100,
            time_map=(),
            pitch_shift=PitchShiftSpec(tonality_limit_hz=23_000.0),
        )

    with pytest.raises(AudioProcessingError, match="floating-point"):
        stretcher.process_offline(
            cast("NDArray[np.float32]", np.zeros(1_024, dtype=np.int16)),
            sample_rate_hz,
            time_map=(),
            pitch_shift=PitchShiftSpec(),
        )

    with pytest.raises(ValueError, match="conflicts"):
        _dsp_stretch.stretch_offline(
            valid,
            sample_rate_hz,
            output_frames=2_000,
            time_map=[(0, 0), (4_096, 3_000)],
        )

    assert build_constant_tempo_time_map(0, 120.0, 128.0) == ()


# ---------------------------------------------------------------------------
# 7. Adversarial Regression Suite (Crashes, NaN, Split Pre-Roll, Tail, Concurrency)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cheap_mode", [False, True])
@pytest.mark.parametrize("base_hz", [0.0, 0.1, 1.0, 3.8, 4.1666667, 4.5, 5.0, 20.0])
def test_small_positive_formant_base_never_produces_nan(
    cheap_mode: bool,
    base_hz: float,
) -> None:
    """Legal PitchShiftSpec formant_base_hz in (0, 5] Hz must never poison output with NaN."""
    sample_rate_hz = 48_000
    t = np.arange(sample_rate_hz // 2, dtype=np.float64) / sample_rate_hz
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    out = _dsp_stretch.stretch_offline(
        tone,
        sample_rate_hz,
        semitones=3.0,
        formant_preserve=True,
        formant_base_hz=base_hz,
        cheap_mode=cheap_mode,
    )
    assert out.shape == tone.shape
    assert np.all(np.isfinite(out))

    # Stateful API: setting tiny formant_base before preset configuration must also stay finite
    engine = _dsp_stretch.SignalsmithStretch(seed=0)
    engine.set_formant_base(base_hz / sample_rate_hz)
    if cheap_mode:
        engine.preset_cheaper(1, sample_rate_hz, split_computation=False)
    else:
        engine.preset_default(1, sample_rate_hz, split_computation=False)
    engine.set_transpose_semitones(3.0, 8_000.0 / sample_rate_hz)
    engine.set_formant_semitones(0.0, compensate_pitch=True)
    streamed = engine.process(tone, len(tone))
    assert np.all(np.isfinite(streamed))


def test_live_preview_split_computation_sample_zero_and_continuity() -> None:
    """LIVE_PREVIEW (presetCheaper + split_computation=True) has no sample-0/1440 pre-roll click."""
    sample_rate_hz = 48_000
    t = np.arange(sample_rate_hz * 2, dtype=np.float64) / sample_rate_hz
    sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    live_split = SignalsmithStretcher(
        quality_mode=StretchQualityMode.LIVE_PREVIEW, split_computation=True
    ).process_constant_tempo(
        sine,
        sample_rate_hz,
        source_bpm=120.0,
        target_bpm=128.0,
        pitch_shift=PitchShiftSpec(semitone_interval=2),
    )
    live_nosplit = SignalsmithStretcher(
        quality_mode=StretchQualityMode.LIVE_PREVIEW, split_computation=False
    ).process_constant_tempo(
        sine,
        sample_rate_hz,
        source_bpm=120.0,
        target_bpm=128.0,
        pitch_shift=PitchShiftSpec(semitone_interval=2),
    )
    assert abs(float(live_split[0]) - float(live_nosplit[0])) < 0.01
    assert float(np.max(np.abs(np.diff(live_split[:5_000])))) < 0.05

    # Impulse at sample 0 must not leave a ghost pre-roll artifact around sample 1440
    imp = np.zeros(sample_rate_hz * 2, dtype=np.float32)
    imp[0] = 1.0
    imp[24_000] = 1.0
    imp_split = SignalsmithStretcher(
        quality_mode=StretchQualityMode.LIVE_PREVIEW, split_computation=True
    ).process_constant_tempo(
        imp,
        sample_rate_hz,
        source_bpm=120.0,
        target_bpm=128.0,
        pitch_shift=PitchShiftSpec(semitone_interval=2),
    )
    assert int(np.argmax(np.abs(imp_split[:500]))) == 0
    assert float(np.max(np.abs(imp_split[500:5_000]))) < 0.01


@pytest.mark.parametrize(
    ("quality_mode", "speed"),
    [
        (StretchQualityMode.OFFLINE_MASTER, 2.0),
        (StretchQualityMode.OFFLINE_MASTER, 4.0),
        (StretchQualityMode.LIVE_PREVIEW, 2.5),
        (StretchQualityMode.LIVE_PREVIEW, 3.0),
        (StretchQualityMode.LIVE_PREVIEW, 4.0),
    ],
)
def test_high_speed_sparse_impulses_not_dropped_by_silence_bypass(
    quality_mode: StretchQualityMode,
    speed: float,
) -> None:
    """Fast speedups (>2x) must drain stft.output before silence bypass activates."""
    sample_rate_hz = 48_000
    sig = np.zeros(sample_rate_hz * 2, dtype=np.float32)
    source_beats = (0, 24_000, 48_000)
    for pos in source_beats:
        sig[pos] = 1.0

    out_len = round(len(sig) / speed)
    out = _dsp_stretch.stretch_offline(
        sig,
        sample_rate_hz,
        output_frames=out_len,
        cheap_mode=(quality_mode is StretchQualityMode.LIVE_PREVIEW),
        split_computation=(quality_mode is StretchQualityMode.LIVE_PREVIEW),
    )
    assert np.all(np.isfinite(out))
    for pos in source_beats:
        expected = round(pos / speed)
        lo = max(0, expected - 500)
        hi = min(len(out), expected + 500)
        assert float(np.max(np.abs(out[lo:hi]))) > 0.1, (
            f"{quality_mode.value} @ {speed}x dropped impulse at src={pos} (target={expected})."
        )


@pytest.mark.parametrize("length", [10_000, 48_000, 48_720, 48_959])
def test_non_interval_aligned_lengths_preserve_tail_without_distortion(length: int) -> None:
    """Arbitrary non-interval-aligned clip lengths keep accurate 1:1 tail reconstruction."""
    sample_rate_hz = 48_000
    t = np.arange(length, dtype=np.float64) / sample_rate_hz
    sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stretcher = SignalsmithStretcher()

    out_sine = stretcher.process_offline(
        sine, sample_rate_hz, time_map=(), pitch_shift=PitchShiftSpec()
    )
    assert float(np.max(np.abs(out_sine[-2_000:] - sine[-2_000:]))) < 1e-3

    imp = np.zeros(length, dtype=np.float32)
    imp[-10] = 1.0
    out_imp = stretcher.process_offline(
        imp, sample_rate_hz, time_map=(), pitch_shift=PitchShiftSpec()
    )
    assert float(out_imp[-10]) == pytest.approx(1.0, abs=1e-2)


def test_extreme_bounds_overflow_guards_and_conflict_validation() -> None:
    """Out-of-range semitones/factors/rates/blocks fail cleanly instead of UB or segfault."""
    sample_rate_hz = 48_000
    t = np.arange(4_800, dtype=np.float64) / sample_rate_hz
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    for bad_semitones in (2_000.0, -2_000.0):
        with pytest.raises(ValueError, match=r"\[-96, 96\]"):
            _dsp_stretch.stretch_offline(tone, sample_rate_hz, semitones=bad_semitones)
        with pytest.raises(ValueError, match=r"\[-96, 96\]"):
            _dsp_stretch.stretch_offline(tone, sample_rate_hz, formant_semitones=bad_semitones)

    engine = _dsp_stretch.SignalsmithStretch(seed=0)
    engine.preset_default(1, sample_rate_hz)
    with pytest.raises(ValueError, match=r"\[1/256, 256\]"):
        engine.set_transpose_factor(1e38, 0.16)
    with pytest.raises(ValueError, match=r"\[1/256, 256\]"):
        engine.set_formant_factor(1e-38, True)
    with pytest.raises(ValueError, match="overflow int32"):
        engine.output_seek_length(1e10)
    with pytest.raises(ValueError, match="overflow int32"):
        engine.flush(4_000, playback_rate=1e20)
    with pytest.raises(ValueError, match="block_samples"):
        engine.configure(1, 100_000_000, 1_000)
    with pytest.raises(ValueError, match="INT32_MAX"):
        engine.process(tone, -1)
    with pytest.raises(ValueError, match="INT32_MAX"):
        engine.process(tone, 2**31)

    # pitch_shift_for_tuning clamps cleanly within [-12, +12] + [-100, +100] cents
    spec_hi = pitch_shift_for_tuning(11, source_tuning_hz=400.0, master_tuning_hz=440.0)
    assert spec_hi.semitone_interval == 12
    assert spec_hi.net_semitones == pytest.approx(11.0 + 12.0 * math.log2(440.0 / 400.0), abs=1e-9)
    spec_lo = pitch_shift_for_tuning(-11, source_tuning_hz=480.0, master_tuning_hz=440.0)
    assert spec_lo.semitone_interval == -12
    assert spec_lo.net_semitones == pytest.approx(-11.0 + 12.0 * math.log2(440.0 / 480.0), abs=1e-9)

    # Valid +/-12 boundary shifts that stay within PitchShiftSpec's [-13.0, +13.0] range
    spec_p12_small = pitch_shift_for_tuning(12, source_tuning_hz=432.0, master_tuning_hz=440.0)
    assert spec_p12_small.semitone_interval == 12
    assert spec_p12_small.net_semitones == pytest.approx(
        12.0 + 12.0 * math.log2(440.0 / 432.0), abs=1e-9
    )
    spec_m12_small = pitch_shift_for_tuning(-12, source_tuning_hz=448.0, master_tuning_hz=440.0)
    assert spec_m12_small.semitone_interval == -12
    assert spec_m12_small.net_semitones == pytest.approx(
        -12.0 + 12.0 * math.log2(440.0 / 448.0), abs=1e-9
    )
    spec_p12_near = pitch_shift_for_tuning(12, source_tuning_hz=416.0, master_tuning_hz=440.0)
    assert spec_p12_near.semitone_interval == 12
    assert 95.0 < spec_p12_near.micro_tuning_cents < 100.0
    spec_m12_near = pitch_shift_for_tuning(-12, source_tuning_hz=465.0, master_tuning_hz=440.0)
    assert spec_m12_near.semitone_interval == -12
    assert -100.0 < spec_m12_near.micro_tuning_cents < -95.0
    # Opposite-sign detuning at +/-12 folds cleanly inward
    spec_p12_inward = pitch_shift_for_tuning(12, source_tuning_hz=480.0, master_tuning_hz=440.0)
    assert spec_p12_inward.semitone_interval == 10
    assert spec_p12_inward.net_semitones == pytest.approx(
        12.0 + 12.0 * math.log2(440.0 / 480.0), abs=1e-9
    )
    spec_m12_inward = pitch_shift_for_tuning(-12, source_tuning_hz=400.0, master_tuning_hz=440.0)
    assert spec_m12_inward.semitone_interval == -10
    assert spec_m12_inward.net_semitones == pytest.approx(
        -12.0 + 12.0 * math.log2(440.0 / 400.0), abs=1e-9
    )

    # +/-12 boundary overflows outside [-13.0, +13.0] raise chained AudioProcessingError
    for bad_interval, bad_src, bad_master in (
        (12, 400.0, 440.0),
        (-12, 480.0, 440.0),
        (12, 415.0, 440.0),
        (-12, 467.0, 440.0),
        (0, 100.0, 440.0),
    ):
        with pytest.raises(AudioProcessingError, match="representable range") as exc_info:
            pitch_shift_for_tuning(
                bad_interval,
                source_tuning_hz=bad_src,
                master_tuning_hz=bad_master,
            )
        assert isinstance(exc_info.value.__cause__, ContractValidationError)

    # Other ContractValidationError failures in pitch_shift_for_tuning also chain cleanly
    with pytest.raises(AudioProcessingError, match="semitone_interval") as exc_int:
        pitch_shift_for_tuning(13, source_tuning_hz=440.0, master_tuning_hz=440.0)
    assert isinstance(exc_int.value.__cause__, ContractValidationError)

    with pytest.raises(AudioProcessingError, match="strictly positive") as exc_hz:
        pitch_shift_for_tuning(0, source_tuning_hz=0.0, master_tuning_hz=440.0)
    assert isinstance(exc_hz.value.__cause__, ContractValidationError)

    with pytest.raises(AudioProcessingError, match="formant_base_hz") as exc_fb:
        pitch_shift_for_tuning(0, formant_base_hz=-1.0)
    assert isinstance(exc_fb.value.__cause__, ContractValidationError)

    # Extreme ratio overflow (1e-300 -> 1e300) AND underflow (1e300 -> 1e-300) both compute
    # finite shifts via log2(master) - log2(source) and raise chained AudioProcessingError.
    for ext_src, ext_master in ((1e-300, 1e300), (1e300, 1e-300)):
        with pytest.raises(AudioProcessingError, match="representable range") as exc_ext:
            pitch_shift_for_tuning(0, source_tuning_hz=ext_src, master_tuning_hz=ext_master)
        assert isinstance(exc_ext.value.__cause__, ContractValidationError)

    # Exact +/-13.0 semitone boundaries across varied concert pitches succeed despite IEEE-754
    # rounding, while shifts just past +/-13.0 (by 1e-6 semitones) still raise chained errors.
    for master_hz in (100.0, 220.0, 432.0, 440.0, 441.0, 442.0, 444.0, 480.0, 1_000.0):
        spec_exact_hi = pitch_shift_for_tuning(
            12,
            source_tuning_hz=master_hz * (2.0 ** (-1.0 / 12.0)),
            master_tuning_hz=master_hz,
        )
        assert spec_exact_hi.semitone_interval == 12
        assert spec_exact_hi.micro_tuning_cents == pytest.approx(100.0, abs=1e-9)

        spec_exact_lo = pitch_shift_for_tuning(
            -12,
            source_tuning_hz=master_hz * (2.0 ** (1.0 / 12.0)),
            master_tuning_hz=master_hz,
        )
        assert spec_exact_lo.semitone_interval == -12
        assert spec_exact_lo.micro_tuning_cents == pytest.approx(-100.0, abs=1e-9)

        for bad_iv, bad_src in (
            (12, master_hz * (2.0 ** (-1.000001 / 12.0))),
            (-12, master_hz * (2.0 ** (1.000001 / 12.0))),
        ):
            with pytest.raises(AudioProcessingError, match="representable range") as exc_edge:
                pitch_shift_for_tuning(bad_iv, source_tuning_hz=bad_src, master_tuning_hz=master_hz)
            assert isinstance(exc_edge.value.__cause__, ContractValidationError)

    # C++ resolve_time_map llround/int64 wraparound, sizeof(float) byte overflow,
    # float32-rounding int32 overflow in output_seek_length()/flush(), and configure() product cap.
    with pytest.raises(ValueError, match="overflows int64"):
        _dsp_stretch.stretch_offline(
            tone, sample_rate_hz, output_frames=1, time_map=[(0, 0), (1, 10**16)]
        )
    with pytest.raises(ValueError, match="overflows int64"):
        _dsp_stretch.stretch_offline(
            tone, sample_rate_hz, output_frames=1, time_map=[(0, 0), (4_799, (1 << 63) - 10)]
        )
    with pytest.raises(ValueError, match="overflows addressable memory"):
        _dsp_stretch.stretch_offline(
            np.zeros(0, dtype=np.float32), sample_rate_hz, output_frames=1 << 62
        )

    il, ol, iv = engine.input_latency, engine.output_latency, engine.interval_samples
    with pytest.raises(ValueError, match="overflow int32"):
        engine.output_seek_length((2_147_483_640 - il) / float(ol))
    with pytest.raises(ValueError, match="overflow int32"):
        engine.flush(iv + 1, playback_rate=2_147_483_647.0)
    with pytest.raises(ValueError, match="overflow int32"):
        engine.flush(100, playback_rate=1e40)
    with pytest.raises(ValueError, match="exceeds int32 limit"):
        engine.configure(1_024, 1 << 20, 1 << 20, True)

    # process_constant_tempo rejects conflicting pitch_shift + individual pitch/tuning kwargs,
    # extreme ratio underflow/overflow, bad BPMs even on empty input, and invalid types.
    stretcher = SignalsmithStretcher()
    with pytest.raises(AudioProcessingError, match="Cannot combine pitch_shift"):
        stretcher.process_constant_tempo(
            tone,
            sample_rate_hz,
            source_bpm=120.0,
            target_bpm=128.0,
            pitch_shift=PitchShiftSpec(semitone_interval=0),
            semitone_interval=5,
        )

    for ext_src, ext_master in ((1e-300, 1e300), (1e300, 1e-300)):
        with pytest.raises(AudioProcessingError, match=r"\[-96, 96\]"):
            stretcher.process_constant_tempo(
                tone,
                sample_rate_hz,
                source_bpm=120.0,
                target_bpm=128.0,
                source_tuning_hz=ext_src,
                master_tuning_hz=ext_master,
            )

    with pytest.raises(AudioProcessingError, match="source_bpm"):
        build_constant_tempo_time_map(0, -10.0, 128.0)
    with pytest.raises(AudioProcessingError, match="source_bpm"):
        stretcher.process_constant_tempo(
            np.zeros(0, dtype=np.float32),
            sample_rate_hz,
            source_bpm=-10.0,
            target_bpm=128.0,
        )

    with pytest.raises(AudioProcessingError, match="not bool"):
        stretcher.process_offline(
            tone,
            cast("int", True),
            time_map=(),
            pitch_shift=PitchShiftSpec(),
        )
    with pytest.raises(AudioProcessingError, match="must be an integer"):
        stretcher.process_offline(
            tone,
            cast("int", 48_000.5),
            time_map=(),
            pitch_shift=PitchShiftSpec(),
        )
    with pytest.raises(AudioProcessingError, match="WarpAnchor"):
        stretcher.process_offline(
            tone,
            sample_rate_hz,
            time_map=cast("tuple[WarpAnchor, ...]", ((0, 0), (4_800, 4_800))),
            pitch_shift=PitchShiftSpec(),
        )
    with pytest.raises(AudioProcessingError, match="formant_base_hz"):
        stretcher.process_constant_tempo(
            tone,
            sample_rate_hz,
            source_bpm=120.0,
            target_bpm=128.0,
            formant_base_hz=cast("float", True),
        )
    with pytest.raises(AudioProcessingError, match="tonality_limit_hz"):
        stretcher.process_constant_tempo(
            tone,
            sample_rate_hz,
            source_bpm=120.0,
            target_bpm=128.0,
            tonality_limit_hz=cast("float", True),
        )
    with pytest.raises(AudioProcessingError, match="int64"):
        SignalsmithStretcher(seed=2**80)
    with pytest.raises(AudioProcessingError, match="formant_semitones"):
        SignalsmithStretcher(formant_semitones=cast("float", "3"))


@pytest.mark.parametrize("cheap_mode", [False, True])
@pytest.mark.parametrize("split_computation", [False, True])
def test_stateful_flush_split_computation_unaligned_and_post_flush_silence(
    cheap_mode: bool,
    split_computation: bool,
) -> None:
    """Stateful flush() drains stashedOutput cleanly and resets state for subsequent calls."""
    sample_rate_hz = 48_000
    t = np.arange(sample_rate_hz, dtype=np.float64) / sample_rate_hz
    sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    engine = _dsp_stretch.SignalsmithStretch(seed=0)
    if cheap_mode:
        engine.preset_cheaper(1, sample_rate_hz, split_computation=split_computation)
    else:
        engine.preset_default(1, sample_rate_hz, split_computation=split_computation)

    seek_len = engine.output_seek_length(1.0)
    engine.output_seek(sine[:seek_len])
    body = engine.process(sine[seek_len:], sample_rate_hz - seek_len)
    tail = engine.flush(seek_len, playback_rate=1.0, squeeze_mono=True)
    assert body.shape == (sample_rate_hz - seek_len,)
    assert tail.shape == (seek_len,)
    assert float(np.max(np.abs(body - sine[: len(body)]))) < 0.02
    assert float(np.max(np.abs(tail - sine[len(body) :]))) < 0.06

    # Subsequent silence after flush() must never leak stale audio from stashedOutput
    post_silence = engine.process(np.zeros(2_880, dtype=np.float32), 2_880)
    assert float(np.max(np.abs(post_silence))) == 0.0

    # Short flush (tailSamples <= stashedRemaining) also returns finite audio and resets cleanly
    engine.output_seek(sine[:seek_len])
    _ = engine.process(sine[seek_len:], sample_rate_hz - seek_len)
    short_tail = engine.flush(100, playback_rate=1.0, squeeze_mono=True)
    assert short_tail.shape == (100,)
    assert np.all(np.isfinite(short_tail))
    post_short = engine.process(np.zeros(2_880, dtype=np.float32), 2_880)
    assert float(np.max(np.abs(post_short))) == 0.0


def test_negative_pitch_micro_tuning_dynamic_keyframe_map_offline_and_live_preview() -> None:
    """Negative fractional shift + multi-segment warp + formant lock in OFFLINE & LIVE_PREVIEW."""
    sample_rate_hz = 48_000
    beat_in = 24_000
    beats_per_regime = 12
    regime_bpms = (132.0, 108.0, 128.0)
    n_in = len(regime_bpms) * beats_per_regime * beat_in

    source_tuning_hz = 448.0
    master_tuning_hz = 440.0
    semitone_interval = -3
    f0 = source_tuning_hz / 2.0  # 224 Hz (3rd harmonic = 672 Hz -> ~555 Hz after -3.31 st)

    vowel_frames = 6 * beat_in
    tv = np.arange(vowel_frames, dtype=np.float64) / sample_rate_hz
    vowel_raw = np.zeros(vowel_frames, dtype=np.float64)
    for harmonic in range(1, 23):
        fh = harmonic * f0
        vowel_raw += math.exp(-0.5 * ((fh - 900.0) / 180.0) ** 2) * np.sin(2.0 * np.pi * fh * tv)
    fade = round(0.05 * sample_rate_hz)
    taper = np.ones(vowel_frames, dtype=np.float64)
    taper[:fade] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    taper[-fade:] = taper[:fade][::-1]
    vowel_chunk = (0.5 * vowel_raw / np.max(np.abs(vowel_raw)) * taper).astype(np.float32)
    orig_centroid = _spectral_centroid_hz(vowel_chunk, sample_rate_hz)

    composite = np.zeros(n_in, dtype=np.float32)
    impulse_positions: list[int] = []
    vowel_spans: list[tuple[int, int]] = []
    for idx in range(len(regime_bpms)):
        base = idx * beats_per_regime * beat_in
        for bo in range(6):
            pos = base + bo * beat_in
            composite[pos] = 1.0
            impulse_positions.append(pos)
        composite[base + 6 * beat_in : base + 12 * beat_in] = vowel_chunk
        vowel_spans.append((base + 6 * beat_in, base + 12 * beat_in))

    anchors_list = [WarpAnchor(0, 0)]
    cum_src = 0
    cum_tgt = 0
    for target_bpm in regime_bpms:
        seg_src = beats_per_regime * beat_in
        seg_tgt = round(seg_src * 120.0 / target_bpm)
        cum_src += seg_src
        cum_tgt += seg_tgt
        anchors_list.append(WarpAnchor(cum_src, cum_tgt))
    anchors = tuple(anchors_list)

    def analytical_target(src_frame: int) -> float:
        for a, b in itertools.pairwise(anchors):
            if a.source_frame <= src_frame <= b.source_frame:
                frac = (src_frame - a.source_frame) / (b.source_frame - a.source_frame)
                return a.target_frame + frac * (b.target_frame - a.target_frame)
        raise AssertionError(f"Unmapped source frame {src_frame}")

    pitch_preserved = pitch_shift_for_tuning(
        semitone_interval=semitone_interval,
        source_tuning_hz=source_tuning_hz,
        master_tuning_hz=master_tuning_hz,
        formant_preserve=True,
        formant_base_hz=f0,
    )
    pitch_unpreserved = pitch_shift_for_tuning(
        semitone_interval=semitone_interval,
        source_tuning_hz=source_tuning_hz,
        master_tuning_hz=master_tuning_hz,
        formant_preserve=False,
        formant_base_hz=f0,
    )

    # OFFLINE_MASTER: strict <1.0 ms timing, <6 cents pitch (>400 Hz), and formant lock
    offline = SignalsmithStretcher(quality_mode=StretchQualityMode.OFFLINE_MASTER)
    off_pres = offline.process_offline(
        composite, sample_rate_hz, time_map=anchors, pitch_shift=pitch_preserved
    )
    off_unp = offline.process_offline(
        composite, sample_rate_hz, time_map=anchors, pitch_shift=pitch_unpreserved
    )
    expected_h3_hz = (master_tuning_hz * 1.5) * (2.0 ** (semitone_interval / 12.0))
    for src_pos in impulse_positions:
        expected_tgt = round(analytical_target(src_pos))
        lo = max(0, expected_tgt - 960)
        hi = min(len(off_pres), expected_tgt + 960)
        peak_idx = lo + int(np.argmax(np.abs(off_pres[lo:hi])))
        assert abs(peak_idx - expected_tgt) * 1000.0 / sample_rate_hz < 1.0

    for src_start, src_end in vowel_spans:
        t0 = round(analytical_target(src_start))
        t1 = round(analytical_target(src_end))
        measured_h3 = _estimate_tone_frequency_hz(off_pres[t0:t1], sample_rate_hz, expected_h3_hz)
        assert abs(1200.0 * math.log2(measured_h3 / expected_h3_hz)) < 6.0
        c_pres = _spectral_centroid_hz(off_pres[t0:t1], sample_rate_hz)
        c_unp = _spectral_centroid_hz(off_unp[t0:t1], sample_rate_hz)
        assert abs(c_pres - orig_centroid) < 80.0
        assert orig_centroid - c_unp > 100.0
        assert abs(c_pres - orig_centroid) < abs(c_unp - orig_centroid)

    # LIVE_PREVIEW (presetCheaper + split_computation=True): finite, exact length, parity check
    live_split = SignalsmithStretcher(
        quality_mode=StretchQualityMode.LIVE_PREVIEW, split_computation=True
    ).process_offline(composite, sample_rate_hz, time_map=anchors, pitch_shift=pitch_preserved)
    live_nosplit = SignalsmithStretcher(
        quality_mode=StretchQualityMode.LIVE_PREVIEW, split_computation=False
    ).process_offline(composite, sample_rate_hz, time_map=anchors, pitch_shift=pitch_preserved)
    assert live_split.shape == (anchors[-1].target_frame,)
    assert np.all(np.isfinite(live_split))
    for src_start, src_end in vowel_spans:
        t0 = round(analytical_target(src_start))
        t1 = round(analytical_target(src_end))
        c_split = _spectral_centroid_hz(live_split[t0:t1], sample_rate_hz)
        c_nosplit = _spectral_centroid_hz(live_nosplit[t0:t1], sample_rate_hz)
        assert abs(c_split - c_nosplit) < 5.0


def test_dense_ramp_multichannel_and_multithreaded_gil_release() -> None:
    """Dense (<30 ms) warp ramps, 4-channel audio, and concurrent threads are deterministic."""
    sample_rate_hz = 48_000
    stretcher = SignalsmithStretcher()

    # Dense tempo ramp with anchors every 10 ms (480 frames)
    n_in = sample_rate_hz * 4
    clicks = np.zeros(n_in, dtype=np.float32)
    beat_positions = list(range(0, n_in, 24_000))
    for bp in beat_positions:
        clicks[bp] = 1.0

    anchors: list[WarpAnchor] = []
    tgt = 0.0
    for src in range(0, n_in + 1, 480):
        candidate = WarpAnchor(src, round(tgt))
        if not anchors or candidate.target_frame > anchors[-1].target_frame:
            anchors.append(candidate)
        speed = 0.8 + 0.6 * (src / n_in)
        tgt += 480.0 / speed

    warped = stretcher.process_offline(
        clicks, sample_rate_hz, time_map=anchors, pitch_shift=PitchShiftSpec()
    )
    for bp in beat_positions:
        expected = 0
        for a, b in itertools.pairwise(anchors):
            if a.source_frame <= bp <= b.source_frame:
                frac = (bp - a.source_frame) / (b.source_frame - a.source_frame)
                expected = round(a.target_frame + frac * (b.target_frame - a.target_frame))
                break
        lo = max(0, expected - 2_000)
        hi = min(len(warped), expected + 2_000)
        peak_idx = lo + int(np.argmax(np.abs(warped[lo:hi])))
        assert abs(peak_idx - expected) * 1000.0 / sample_rate_hz < 1.0

    # 4-channel audio and single-frame stretch
    quad = np.zeros((4_800, 4), dtype=np.float32)
    quad[0, :] = 0.5
    quad_out = stretcher.process_constant_tempo(
        quad, sample_rate_hz, source_bpm=120.0, target_bpm=128.0
    )
    assert quad_out.shape == (round(4_800 * 120.0 / 128.0), 4)
    assert np.all(np.isfinite(quad_out))

    # Concurrent multi-threaded execution (exercises nb::gil_scoped_release)
    t = np.arange(sample_rate_hz * 2, dtype=np.float64) / sample_rate_hz
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    ref = stretcher.process_constant_tempo(
        tone, sample_rate_hz, source_bpm=120.0, target_bpm=128.0, semitone_interval=2
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(
                stretcher.process_constant_tempo,
                tone,
                sample_rate_hz,
                source_bpm=120.0,
                target_bpm=128.0,
                semitone_interval=2,
            )
            for _ in range(4)
        ]
        results = [fut.result() for fut in futures]
    for result in results:
        assert np.array_equal(result, ref)


def test_goal2_slice_a_seed_folding_and_formant_semitone_bounds() -> None:
    """Large 64-bit seeds fold deterministically across platforms; bad formant bounds fail."""
    sr = 48_000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    for big_seed in ((1 << 40) + 12345, -1, -(1 << 62)):
        stretcher = SignalsmithStretcher(seed=big_seed)
        out_a = stretcher.process_constant_tempo(tone, sr, source_bpm=120.0, target_bpm=126.0)
        out_b = stretcher.process_constant_tempo(tone, sr, source_bpm=120.0, target_bpm=126.0)
        assert np.array_equal(out_a, out_b)
        assert np.all(np.isfinite(out_a))

    # Equal modulo 2^31-1 seeds produce bit-identical output on both LP64 and LLP64 platforms
    mod = 2_147_483_647
    s1 = SignalsmithStretcher(seed=42).process_constant_tempo(
        tone, sr, source_bpm=120.0, target_bpm=126.0
    )
    s2 = SignalsmithStretcher(seed=42 + 7 * mod).process_constant_tempo(
        tone, sr, source_bpm=120.0, target_bpm=126.0
    )
    assert np.array_equal(s1, s2)

    # Out-of-range formant_semitones rejected eagerly in __init__
    with pytest.raises(AudioProcessingError, match="formant_semitones"):
        SignalsmithStretcher(formant_semitones=120.0)
    with pytest.raises(AudioProcessingError, match="formant_semitones"):
        SignalsmithStretcher(formant_semitones=-100.0)


def test_goal2_remediation_post_end_slope_clamp_and_stateful_thread_safety() -> None:
    """Regression tests for Defect 5 (post-end slope clamp) and Defect 11 (stretch mutex)."""
    sr = 48_000

    # Defect 5: Extreme end-of-clip warp slope (ds/dt = 100,000 >> 64.0) must clamp post-end
    # lookahead rate to <= 64.0 in C++ ResolvedTimeMap::source_at_target without OOM or overflow.
    big_src = np.zeros(200_000, dtype=np.float32)
    big_src[0] = 0.5
    big_src[-1] = 0.5
    out = _dsp_stretch.stretch_offline(
        big_src,
        sr,
        time_map=[(0, 0), (200_000, 2)],
        semitones=0.0,
    )
    assert out.shape == (2,)
    assert np.all(np.isfinite(out))

    # Defect 11: Concurrent access to a single shared PySignalsmithStretch instance must stay
    # thread-safe with zero crashes, deadlocks, or non-finite outputs.
    shared = _dsp_stretch.SignalsmithStretch(seed=13)
    shared.preset_cheaper(2, float(sr), split_computation=True)
    block = np.full((512, 2), 0.1, dtype=np.float32)

    def _worker(worker_id: int) -> None:
        for i in range(40):
            if (i + worker_id) % 5 == 0:
                shared.set_transpose_semitones(float((i % 3) - 1), 8_000.0 / sr)
                shared.set_formant_semitones(0.0, compensate_pitch=True)
                assert shared.channels == 2
                assert shared.input_latency > 0
            elif (i + worker_id) % 7 == 0:
                shared.output_seek(block)
            elif (i + worker_id) % 11 == 0:
                flushed = shared.flush(256, playback_rate=1.0)
                assert flushed.shape == (256, 2)
                assert np.all(np.isfinite(flushed))
            else:
                proc = shared.process(block, 256)
                assert proc.shape == (256, 2)
                assert np.all(np.isfinite(proc))

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_worker, wid) for wid in range(4)]
        for fut in futs:
            fut.result(timeout=15.0)
