"""Track-B MIT harmonic MIR pipeline: spectral tuning, 36-bin HPCP key detection,
enharmonic Camelot/Open Key notation, and minimal-semitone Camelot transposition solver.

Pure NumPy/SciPy (MIT) implementation with zero copyleft dependencies, conforming to
the frozen :class:`mashup_studio.contracts.KeyDetector` Protocol.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final

import numpy as np

from mashup_studio.contracts import (
    DEFAULT_CONCERT_PITCH_HZ,
    AudioProcessingError,
    CamelotKey,
    CamelotRing,
    ContractValidationError,
    KeyAnalysis,
    KeyCandidate,
    KeyProfile,
    MusicalMode,
    VocalShiftTier,
    net_semitone_shift,
    tuning_offset_cents,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Constants & Electronic Dance Music Key Templates (Pitch Class 0 = C)
# ---------------------------------------------------------------------------

MIN_ANALYSIS_SAMPLE_RATE_HZ: Final[int] = 8_000
MIN_TUNING_FREQUENCY_HZ: Final[float] = 400.0
MAX_TUNING_FREQUENCY_HZ: Final[float] = 480.0
HPCP_NUM_BINS: Final[int] = 36
HPCP_BINS_PER_SEMITONE: Final[int] = 3

# Pitch classes 0..11 in chromatic order starting from C.
_PITCH_CLASS_MAJOR_CAMELOT: Final[tuple[int, ...]] = (
    8,  # 0: C  major -> 8B
    3,  # 1: Db major -> 3B
    10,  # 2: D  major -> 10B
    5,  # 3: Eb major -> 5B
    12,  # 4: E  major -> 12B
    7,  # 5: F  major -> 7B
    2,  # 6: F# major -> 2B
    9,  # 7: G  major -> 9B
    4,  # 8: Ab major -> 4B
    11,  # 9: A  major -> 11B
    6,  # 10: Bb major -> 6B
    1,  # 11: B  major -> 1B
)

_PITCH_CLASS_MINOR_CAMELOT: Final[tuple[int, ...]] = (
    5,  # 0: C  minor -> 5A
    12,  # 1: Db minor -> 12A
    7,  # 2: D  minor -> 7A
    2,  # 3: Eb minor -> 2A
    9,  # 4: E  minor -> 9A
    4,  # 5: F  minor -> 4A
    11,  # 6: F# minor -> 11A
    6,  # 7: G  minor -> 6A
    1,  # 8: Ab minor -> 1A
    8,  # 9: A  minor -> 8A
    3,  # 10: Bb minor -> 3A
    10,  # 11: B  minor -> 10A
)

# EDMA (Electronic Dance Music corpus profile; scale degrees 0..11 from tonic).
EDMA_MAJOR_PROFILE: Final[tuple[float, ...]] = (
    1.00,  # I
    0.25,  # bII
    0.50,  # II
    0.27,  # bIII
    0.65,  # III
    0.55,  # IV
    0.28,  # #IV
    0.82,  # V
    0.26,  # bVI
    0.48,  # VI
    0.36,  # bVII
    0.44,  # VII
)

EDMA_MINOR_PROFILE: Final[tuple[float, ...]] = (
    1.00,  # i
    0.27,  # bII
    0.46,  # II
    0.64,  # bIII
    0.28,  # III
    0.52,  # IV
    0.25,  # #IV
    0.80,  # V
    0.48,  # bVI
    0.29,  # VI
    0.56,  # bVII
    0.34,  # VII
)

# BGATE (Beatport median profile with the 4 least relevant pitch classes zeroed out).
BGATE_MAJOR_PROFILE: Final[tuple[float, ...]] = (
    1.00,  # I
    0.00,  # bII  (zeroed)
    0.48,  # II
    0.00,  # bIII (zeroed)
    0.66,  # III
    0.54,  # IV
    0.00,  # #IV  (zeroed)
    0.84,  # V
    0.00,  # bVI  (zeroed)
    0.46,  # VI
    0.28,  # bVII
    0.42,  # VII
)

BGATE_MINOR_PROFILE: Final[tuple[float, ...]] = (
    1.00,  # i
    0.00,  # bII  (zeroed)
    0.44,  # II
    0.64,  # bIII
    0.00,  # III  (zeroed)
    0.52,  # IV
    0.00,  # #IV  (zeroed)
    0.82,  # V
    0.48,  # bVI
    0.00,  # VI   (zeroed)
    0.58,  # bVII
    0.26,  # VII
)

# Default fallback template for KeyProfile.HPCP_CUSTOM when no explicit custom weights are given.
DEFAULT_CUSTOM_MAJOR_PROFILE: Final[tuple[float, ...]] = (
    1.00,
    0.20,
    0.50,
    0.22,
    0.68,
    0.56,
    0.22,
    0.84,
    0.20,
    0.48,
    0.30,
    0.46,
)

DEFAULT_CUSTOM_MINOR_PROFILE: Final[tuple[float, ...]] = (
    1.00,
    0.22,
    0.46,
    0.66,
    0.22,
    0.54,
    0.20,
    0.82,
    0.48,
    0.24,
    0.56,
    0.36,
)

_CAMELOT_CODE_RE: Final[re.Pattern[str]] = re.compile(r"^(1[0-2]|[1-9])([AaBb])$")
_OPEN_KEY_CODE_RE: Final[re.Pattern[str]] = re.compile(r"^(1[0-2]|[1-9])([MmDd])$")
_STANDARD_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"^([A-Ga-g])([#\u266fbB\u266d]?)"
    r"(?:[\s_-]*([Mm][Aa][Jj](?:[Oo][Rr])?|[Mm][Ii][Nn](?:[Oo][Rr])?|M|m))?$"
)

_ENHARMONIC_ALIASES_MINOR: Final[dict[int, tuple[str, ...]]] = {
    1: ("Ab minor", "G# minor"),
    2: ("Eb minor", "D# minor"),
    3: ("Bb minor", "A# minor"),
    4: ("F minor",),
    5: ("C minor",),
    6: ("G minor",),
    7: ("D minor",),
    8: ("A minor",),
    9: ("E minor",),
    10: ("B minor",),
    11: ("F# minor", "Gb minor"),
    12: ("Db minor", "C# minor"),
}

_ENHARMONIC_ALIASES_MAJOR: Final[dict[int, tuple[str, ...]]] = {
    1: ("B major", "Cb major"),
    2: ("F# major", "Gb major"),
    3: ("Db major", "C# major"),
    4: ("Ab major", "G# major"),
    5: ("Eb major", "D# major"),
    6: ("Bb major", "A# major"),
    7: ("F major",),
    8: ("C major",),
    9: ("G major",),
    10: ("D major",),
    11: ("A major",),
    12: ("E major",),
}


# ---------------------------------------------------------------------------
# Frozen Domain Result Payloads
# ---------------------------------------------------------------------------


class HarmonicRelation(StrEnum):
    """Harmonic relationship between a shifted key and a target Camelot key."""

    EXACT_MATCH = "exact_match"
    RELATIVE_MODE = "relative_mode"
    CAMELOT_NEIGHBOR_MINUS = "camelot_neighbor_minus"
    CAMELOT_NEIGHBOR_PLUS = "camelot_neighbor_plus"
    RELATIVE_NEIGHBOR_MINUS = "relative_neighbor_minus"
    RELATIVE_NEIGHBOR_PLUS = "relative_neighbor_plus"


@dataclass(frozen=True, slots=True)
class KeyNotationView:
    """Enharmonic-safe multi-notation view of a Camelot musical key."""

    camelot: str
    open_key: str
    canonical_name: str
    tonic: str
    mode: MusicalMode
    enharmonic_aliases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TuningEstimate:
    """Result of spectral concert-pitch A440 cent-detuning analysis."""

    tuning_frequency_hz: float
    detuning_cents: float
    confidence: float
    peak_count: int


@dataclass(frozen=True, slots=True)
class CompatibleZoneOption:
    """Single compatible-zone transposition option landing within +/-1 Camelot neighbor."""

    semitone_shift: int
    applied_semitones: float
    landed_key: CamelotKey
    relation: HarmonicRelation
    shared_scale_notes: int
    vocal_tier: VocalShiftTier
    formant_lock_mandatory: bool


@dataclass(frozen=True, slots=True)
class SplitTranspositionPlan:
    """Two-track split-transposition plan preserving vocal shift within Optimal (+/-2 st)."""

    vocal_semitone_shift: int
    instrumental_semitone_shift: int
    vocal_applied_semitones: float
    instrumental_applied_semitones: float
    vocal_landed_key: CamelotKey
    instrumental_landed_key: CamelotKey
    vocal_tier: VocalShiftTier
    instrumental_tier: VocalShiftTier
    total_semitone_effort: int
    is_exact_lock: bool


@dataclass(frozen=True, slots=True)
class CamelotTranspositionSolution:
    """Complete 24-key harmonic transposition analysis from source (Track B) to target (Track A)."""

    source_key: CamelotKey
    target_key: CamelotKey
    source_tuning_hz: float
    target_tuning_hz: float
    master_tuning_hz: float
    exact_semitone_shift: int
    exact_semitone_shifts: tuple[int, ...]
    exact_applied_semitones: float
    exact_landed_key: CamelotKey
    exact_relation: HarmonicRelation
    exact_vocal_tier: VocalShiftTier
    formant_lock_mandatory: bool
    split_plan: SplitTranspositionPlan | None
    split_plans: tuple[SplitTranspositionPlan, ...]
    compatible_zone_options: tuple[CompatibleZoneOption, ...]
    recommended_compatible_option: CompatibleZoneOption


# ---------------------------------------------------------------------------
# Audio Validation & Spectral Peak Extraction Helpers
# ---------------------------------------------------------------------------


def _validate_sample_rate(sample_rate_hz: int) -> int:
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise AudioProcessingError(
            f"sample_rate_hz must be an integer, got {type(sample_rate_hz).__name__}."
        )
    if sample_rate_hz < MIN_ANALYSIS_SAMPLE_RATE_HZ:
        raise AudioProcessingError(
            f"sample_rate_hz must be >= {MIN_ANALYSIS_SAMPLE_RATE_HZ}, got {sample_rate_hz}."
        )
    return sample_rate_hz


def _prepare_mono_f64(audio: NDArray[np.float32] | NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(audio)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(f"Expected floating-point audio array, got dtype {arr.dtype!r}.")
    if arr.ndim not in (1, 2):
        raise AudioProcessingError(
            f"Expected 1D (frames,) or 2D (frames, channels) audio array, got {arr.ndim}D."
        )
    if arr.shape[0] == 0:
        raise AudioProcessingError("Audio array must contain at least one sample frame.")
    if arr.ndim == 2 and arr.shape[1] < 1:
        raise AudioProcessingError("Audio channel count must be >= 1.")

    f64 = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(f64)):
        raise AudioProcessingError("Audio array contains non-finite (NaN or Inf) values.")
    if f64.ndim == 2:
        mono: NDArray[np.float64] = np.mean(f64, axis=1, dtype=np.float64)
    else:
        mono = np.ascontiguousarray(f64, dtype=np.float64)
    return mono


def _blackman_harris_window(length: int) -> NDArray[np.float64]:
    """Return a periodic 4-term Blackman-Harris window (-92 dB sidelobes)."""
    if length <= 1:
        return np.ones(length, dtype=np.float64)
    n = np.arange(length, dtype=np.float64)
    phase = (2.0 * math.pi / float(length)) * n
    window: NDArray[np.float64] = (
        0.35875
        - 0.48829 * np.cos(phase)
        + 0.14128 * np.cos(2.0 * phase)
        - 0.01168 * np.cos(3.0 * phase)
    )
    total = float(np.sum(window))
    if total > 0.0:
        window = window / total
    return window


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _extract_spectral_peaks_per_frame(
    mono: NDArray[np.float64],
    sample_rate_hz: int,
    *,
    min_freq_hz: float,
    max_freq_hz: float,
    max_frames: int = 256,
    peak_rel_threshold: float = 0.005,
    max_peaks_per_frame: int = 40,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Extract parabolically interpolated log-magnitude spectral peaks per active STFT frame."""
    num_samples = int(mono.shape[0])
    nyquist_hz = 0.5 * float(sample_rate_hz)
    hi_hz = min(max_freq_hz, 0.90 * nyquist_hz)
    lo_hz = max(10.0, min_freq_hz)
    if lo_hz >= hi_hz:
        return []

    base_frame_size = 8192 if sample_rate_hz >= 32_000 else 4096
    frame_len = min(num_samples, base_frame_size)
    n_fft = max(16384 if sample_rate_hz >= 32_000 else 8192, _next_power_of_two(frame_len * 2))

    if num_samples <= frame_len:
        starts = np.array([0], dtype=np.int64)
    else:
        hop_size = max(1, frame_len // 2)
        total_possible = 1 + (num_samples - frame_len) // hop_size
        if total_possible <= max_frames:
            starts = np.arange(0, num_samples - frame_len + 1, hop_size, dtype=np.int64)
        else:
            starts = np.linspace(0, num_samples - frame_len, max_frames, dtype=np.int64)

    window = _blackman_harris_window(frame_len)
    bin_hz = float(sample_rate_hz) / float(n_fft)
    num_rfft_bins = (n_fft // 2) + 1
    k_min = max(1, math.floor(lo_hz / bin_hz))
    k_max = min(num_rfft_bins - 2, math.ceil(hi_hz / bin_hz))
    if k_min > k_max:
        return []

    # First pass: compute DC-removed frame RMS to skip silent and pure-DC regions.
    sample_offsets = np.arange(frame_len, dtype=np.int64)
    frame_rms = np.empty(int(starts.shape[0]), dtype=np.float64)
    for idx, start in enumerate(starts):
        start_idx = int(start)
        seg = mono[start_idx : start_idx + frame_len]
        frame_mean = float(np.mean(seg))
        centered = seg - frame_mean
        ac_rms = math.sqrt(float(np.mean(centered * centered)))
        noise_floor = max(1e-8, 1e-11 * abs(frame_mean))
        frame_rms[idx] = 0.0 if ac_rms <= noise_floor else ac_rms

    peak_rms = float(np.max(frame_rms))
    if peak_rms <= 1e-8:
        return []

    active_starts = starts[frame_rms >= 0.05 * peak_rms]
    if active_starts.shape[0] == 0:
        return []

    results: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    batch_size = 64
    for batch_offset in range(0, int(active_starts.shape[0]), batch_size):
        batch_starts = active_starts[batch_offset : batch_offset + batch_size]
        indices = batch_starts[:, None] + sample_offsets[None, :]
        frames = mono[indices]
        frames_zero_mean = frames - np.mean(frames, axis=1, keepdims=True)
        windowed = frames_zero_mean * window[None, :]
        spectra = np.abs(np.fft.rfft(windowed, n=n_fft, axis=1))

        for row in spectra:
            band = row[k_min : k_max + 1]
            frame_max_mag = float(np.max(band))
            if frame_max_mag <= 1e-9:
                continue
            threshold = max(1e-8, peak_rel_threshold * frame_max_mag)
            left = row[k_min - 1 : k_max]
            right = row[k_min + 1 : k_max + 2]
            is_peak = (band > left) & (band >= right) & (band > threshold)
            rel_indices = np.flatnonzero(is_peak)
            if rel_indices.shape[0] == 0:
                continue

            peak_bins = rel_indices + k_min
            if peak_bins.shape[0] > max_peaks_per_frame:
                top_order = np.argsort(row[peak_bins])[-max_peaks_per_frame:]
                peak_bins = peak_bins[top_order]

            y_minus = np.log(np.maximum(row[peak_bins - 1], 1e-30))
            y_zero = np.log(np.maximum(row[peak_bins], 1e-30))
            y_plus = np.log(np.maximum(row[peak_bins + 1], 1e-30))
            denom = y_minus - 2.0 * y_zero + y_plus
            delta = np.where(denom < -1e-12, 0.5 * (y_minus - y_plus) / denom, 0.0)
            delta = np.clip(delta, -0.5, 0.5)

            freqs = (peak_bins.astype(np.float64) + delta) * bin_hz
            amps = np.exp(y_zero - 0.25 * (y_minus - y_plus) * delta)
            in_bounds = (freqs >= lo_hz) & (freqs <= hi_hz) & np.isfinite(amps) & (amps > 0.0)
            if np.any(in_bounds):
                results.append((freqs[in_bounds], amps[in_bounds]))

    return results


# ---------------------------------------------------------------------------
# 1. Spectral A440 Concert-Pitch Cent-Detuning Estimation
# ---------------------------------------------------------------------------


def estimate_tuning(
    audio: NDArray[np.float32] | NDArray[np.float64],
    sample_rate_hz: int,
    *,
    reference_hz: float = DEFAULT_CONCERT_PITCH_HZ,
    min_freq_hz: float = 80.0,
    max_freq_hz: float = 4_000.0,
) -> TuningEstimate:
    """Estimate concert-pitch frequency (Hz) and cent deviation relative to A440.

    Uses parabolic log-magnitude peak interpolation across STFT frames, maps each peak
    to its nearest 12-TET semitone deviation in [-50, +50) cents weighted by peak energy,
    locates the circular histogram mode to reject inharmonic/overtone outliers (such as
    just 5th/7th partials), and refines with an energy-weighted circular mean.
    """
    sr = _validate_sample_rate(sample_rate_hz)
    if (
        isinstance(reference_hz, bool)
        or not isinstance(reference_hz, (int, float))
        or not math.isfinite(reference_hz)
        or not (MIN_TUNING_FREQUENCY_HZ <= float(reference_hz) <= MAX_TUNING_FREQUENCY_HZ)
    ):
        raise ContractValidationError(
            f"reference_hz must be in [{MIN_TUNING_FREQUENCY_HZ}, {MAX_TUNING_FREQUENCY_HZ}], "
            f"got {reference_hz!r}."
        )
    mono = _prepare_mono_f64(audio)
    frame_peaks = _extract_spectral_peaks_per_frame(
        mono,
        sr,
        min_freq_hz=min_freq_hz,
        max_freq_hz=max_freq_hz,
    )
    if not frame_peaks:
        ref = float(reference_hz)
        return TuningEstimate(
            tuning_frequency_hz=ref,
            detuning_cents=tuning_offset_cents(ref, DEFAULT_CONCERT_PITCH_HZ),
            confidence=0.0,
            peak_count=0,
        )

    all_freqs = np.concatenate([freqs for freqs, _ in frame_peaks])
    all_amps = np.concatenate([amps for _, amps in frame_peaks])
    peak_count = int(all_freqs.shape[0])
    weights = all_amps * all_amps
    total_energy = float(np.sum(weights))
    if peak_count == 0 or total_energy <= 0.0:
        ref = float(reference_hz)
        return TuningEstimate(
            tuning_frequency_hz=ref,
            detuning_cents=tuning_offset_cents(ref, DEFAULT_CONCERT_PITCH_HZ),
            confidence=0.0,
            peak_count=0,
        )

    semitones = 12.0 * np.log2(all_freqs / float(reference_hz))
    cent_deviations = 100.0 * (((semitones + 0.5) % 1.0) - 0.5)

    # Fine 0.5-cent circular histogram over [-50, +50) cents smoothed with a Gaussian kernel.
    num_hist_bins = 200
    bin_width_cents = 100.0 / float(num_hist_bins)
    hist_indices = np.floor((cent_deviations + 50.0) / bin_width_cents).astype(np.intp)
    hist_indices = np.mod(hist_indices, num_hist_bins)
    histogram = np.bincount(hist_indices, weights=weights, minlength=num_hist_bins).astype(
        np.float64
    )

    kernel_half = 10
    sigma_bins = 3.0
    kernel_x = np.arange(-kernel_half, kernel_half + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (kernel_x / sigma_bins) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.concatenate([histogram[-kernel_half:], histogram, histogram[:kernel_half]])
    smoothed = np.convolve(padded, kernel, mode="valid")

    mode_bin = int(np.argmax(smoothed))
    mode_cents = -50.0 + (float(mode_bin) + 0.5) * bin_width_cents

    # Gate inliers within +/-10 cents of the mode to suppress 5th/7th overtone pull (-13.7/-31.2c).
    circ_diff = ((cent_deviations - mode_cents + 50.0) % 100.0) - 50.0
    inliers = np.abs(circ_diff) <= 10.0
    if not np.any(inliers):
        inliers = np.ones_like(cent_deviations, dtype=bool)

    inlier_weights = weights[inliers]
    inlier_energy = float(np.sum(inlier_weights))
    angles = (2.0 * math.pi / 100.0) * cent_deviations[inliers]
    phasor = complex(np.sum(inlier_weights * np.exp(1j * angles)))
    if abs(phasor) > 0.0:
        estimated_cents_rel_ref = (100.0 / (2.0 * math.pi)) * math.atan2(phasor.imag, phasor.real)
    else:
        estimated_cents_rel_ref = mode_cents

    raw_freq_hz = float(reference_hz) * math.pow(2.0, estimated_cents_rel_ref / 1200.0)
    clamped_freq_hz = min(MAX_TUNING_FREQUENCY_HZ, max(MIN_TUNING_FREQUENCY_HZ, raw_freq_hz))
    detuning_vs_a440 = tuning_offset_cents(clamped_freq_hz, DEFAULT_CONCERT_PITCH_HZ)

    inlier_coherence = abs(phasor) / inlier_energy if inlier_energy > 0.0 else 0.0
    energy_share = inlier_energy / total_energy
    confidence = min(1.0, max(0.0, inlier_coherence * energy_share))

    return TuningEstimate(
        tuning_frequency_hz=clamped_freq_hz,
        detuning_cents=detuning_vs_a440,
        confidence=confidence,
        peak_count=peak_count,
    )


# ---------------------------------------------------------------------------
# 2. Track-B MIT 36-Bin NumPy HPCP Key Detector
# ---------------------------------------------------------------------------


def _validate_custom_profile(values: Sequence[float], name: str) -> tuple[float, ...]:
    if len(values) != 12:
        raise ContractValidationError(f"{name} must contain exactly 12 pitch-class weights.")
    parsed: list[float] = []
    for idx, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ContractValidationError(f"{name}[{idx}] must be a finite number, got {val!r}.")
        fval = float(val)
        if fval < 0.0:
            raise ContractValidationError(f"{name}[{idx}] must be >= 0.0, got {fval}.")
        parsed.append(fval)
    arr = np.array(parsed, dtype=np.float64)
    if float(np.std(arr)) <= 1e-12:
        raise ContractValidationError(f"{name} must have non-zero variance across pitch classes.")
    return tuple(parsed)


def compute_hpcp_36(
    audio: NDArray[np.float32] | NDArray[np.float64],
    sample_rate_hz: int,
    *,
    reference_frequency_hz: float = DEFAULT_CONCERT_PITCH_HZ,
    apply_detuning_correction: bool = True,
    min_freq_hz: float = 40.0,
    max_freq_hz: float = 5_000.0,
    window_semitones: float = 4.0 / 3.0,
    num_harmonics: int = 4,
    harmonic_decay: float = 0.6,
) -> NDArray[np.float64]:
    """Compute a 36-bin (1/3-semitone) Harmonic Pitch Class Profile starting at C.

    Each spectral peak contributes to bins within ``window_semitones`` via a cosine-squared
    weighting kernel across ``num_harmonics`` subharmonic projections (decaying by
    ``harmonic_decay**(h-1)``). When ``apply_detuning_correction`` is True, posterior
    average detuning correction aligns the 36-bin ring onto exact semitone centers.
    """
    sr = _validate_sample_rate(sample_rate_hz)
    if (
        isinstance(reference_frequency_hz, bool)
        or not isinstance(reference_frequency_hz, (int, float))
        or not math.isfinite(reference_frequency_hz)
        or not (MIN_TUNING_FREQUENCY_HZ <= float(reference_frequency_hz) <= MAX_TUNING_FREQUENCY_HZ)
    ):
        raise ContractValidationError(
            "reference_frequency_hz must be in "
            f"[{MIN_TUNING_FREQUENCY_HZ}, {MAX_TUNING_FREQUENCY_HZ}], "
            f"got {reference_frequency_hz!r}."
        )
    if (
        isinstance(min_freq_hz, bool)
        or not isinstance(min_freq_hz, (int, float))
        or not math.isfinite(min_freq_hz)
        or float(min_freq_hz) <= 0.0
    ):
        raise ContractValidationError(
            f"min_freq_hz must be a positive finite float, got {min_freq_hz!r}."
        )
    if (
        isinstance(max_freq_hz, bool)
        or not isinstance(max_freq_hz, (int, float))
        or not math.isfinite(max_freq_hz)
        or float(max_freq_hz) <= 0.0
    ):
        raise ContractValidationError(
            f"max_freq_hz must be a positive finite float, got {max_freq_hz!r}."
        )
    if (
        isinstance(window_semitones, bool)
        or not isinstance(window_semitones, (int, float))
        or not math.isfinite(window_semitones)
        or float(window_semitones) <= 0.0
    ):
        raise ContractValidationError(
            f"window_semitones must be a positive finite float, got {window_semitones!r}."
        )
    if isinstance(num_harmonics, bool) or not isinstance(num_harmonics, int) or num_harmonics < 1:
        raise ContractValidationError(f"num_harmonics must be an int >= 1, got {num_harmonics!r}.")
    if (
        isinstance(harmonic_decay, bool)
        or not isinstance(harmonic_decay, (int, float))
        or not math.isfinite(harmonic_decay)
        or not (0.0 < float(harmonic_decay) <= 1.0)
    ):
        raise ContractValidationError(
            f"harmonic_decay must be in (0.0, 1.0], got {harmonic_decay!r}."
        )
    mono = _prepare_mono_f64(audio)
    frame_peaks = _extract_spectral_peaks_per_frame(
        mono,
        sr,
        min_freq_hz=min_freq_hz,
        max_freq_hz=max_freq_hz,
    )
    if not frame_peaks:
        return np.zeros(HPCP_NUM_BINS, dtype=np.float64)

    bin_centers = np.arange(HPCP_NUM_BINS, dtype=np.float64)
    half_width_bins = 0.5 * window_semitones * float(HPCP_BINS_PER_SEMITONE)
    ref_hz = float(reference_frequency_hz)
    accumulated = np.zeros(HPCP_NUM_BINS, dtype=np.float64)
    valid_frames = 0

    for freqs, amps in frame_peaks:
        frame_hpcp = np.zeros(HPCP_NUM_BINS, dtype=np.float64)
        energies = amps * amps
        for harmonic in range(1, max(1, num_harmonics) + 1):
            sub_freqs = freqs / float(harmonic)
            valid = sub_freqs >= 32.0
            if not np.any(valid):
                continue
            midi_pos = 69.0 + 12.0 * np.log2(sub_freqs[valid] / ref_hz)
            bin_pos = np.mod(midi_pos, 12.0) * float(HPCP_BINS_PER_SEMITONE)
            dist = np.abs(
                np.mod(bin_centers[None, :] - bin_pos[:, None] + 18.0, float(HPCP_NUM_BINS)) - 18.0
            )
            in_window = dist < half_width_bins
            kernel = np.where(
                in_window,
                np.cos(0.5 * math.pi * dist / half_width_bins) ** 2,
                0.0,
            )
            h_weight = math.pow(harmonic_decay, harmonic - 1)
            frame_hpcp += h_weight * np.sum(energies[valid][:, None] * kernel, axis=0)

        norm = float(np.linalg.norm(frame_hpcp))
        if norm > 0.0:
            accumulated += frame_hpcp / norm
            valid_frames += 1

    if valid_frames == 0:
        return np.zeros(HPCP_NUM_BINS, dtype=np.float64)

    mean_hpcp = accumulated / float(valid_frames)

    if apply_detuning_correction:
        total_hpcp = float(np.sum(mean_hpcp))
        if total_hpcp > 0.0:
            # 12th DFT harmonic captures average sub-semitone phase offset across all 12 classes.
            z12 = complex(np.sum(mean_hpcp * np.exp(1j * (2.0 * math.pi / 3.0) * bin_centers)))
            if abs(z12) > 1e-9 * total_hpcp:
                shift_bins = (3.0 / (2.0 * math.pi)) * math.atan2(z12.imag, z12.real)
                src_pos = np.mod(bin_centers + shift_bins, float(HPCP_NUM_BINS))
                idx0 = np.floor(src_pos).astype(np.intp) % HPCP_NUM_BINS
                idx1 = (idx0 + 1) % HPCP_NUM_BINS
                frac = src_pos - np.floor(src_pos)
                mean_hpcp = (1.0 - frac) * mean_hpcp[idx0] + frac * mean_hpcp[idx1]

    final_norm = float(np.linalg.norm(mean_hpcp))
    if final_norm > 0.0:
        mean_hpcp = mean_hpcp / final_norm
    return mean_hpcp


def fold_hpcp_36_to_12(hpcp_36: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fold a 36-bin HPCP into 12 disjoint semitone pitch classes (0=C .. 11=B)."""
    arr = np.asarray(hpcp_36, dtype=np.float64)
    if arr.shape != (HPCP_NUM_BINS,):
        raise AudioProcessingError(
            f"Expected 36-bin HPCP array of shape ({HPCP_NUM_BINS},), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise AudioProcessingError("hpcp_36 contains non-finite (NaN or Inf) values.")
    pcp = np.empty(12, dtype=np.float64)
    for pc in range(12):
        center = pc * HPCP_BINS_PER_SEMITONE
        pcp[pc] = (
            0.25 * arr[(center - 1) % HPCP_NUM_BINS]
            + 0.50 * arr[center]
            + 0.25 * arr[(center + 1) % HPCP_NUM_BINS]
        )
    norm = float(np.linalg.norm(pcp))
    if norm > 0.0:
        pcp = pcp / norm
    return pcp


def _pearson_correlation(vec_a: NDArray[np.float64], vec_b: NDArray[np.float64]) -> float:
    a_centered = vec_a - float(np.mean(vec_a))
    b_centered = vec_b - float(np.mean(vec_b))
    denom = float(np.linalg.norm(a_centered)) * float(np.linalg.norm(b_centered))
    if denom <= 1e-12:
        return 0.0
    corr = float(np.dot(a_centered, b_centered) / denom)
    return min(1.0, max(-1.0, corr))


class HpcpKeyDetector:
    """Track-B MIT 36-bin NumPy HPCP key detector with A440 micro-tuning compensation.

    Implements :class:`mashup_studio.contracts.KeyDetector`.
    """

    def __init__(
        self,
        *,
        custom_major_profile: Sequence[float] | None = None,
        custom_minor_profile: Sequence[float] | None = None,
        num_harmonics: int = 4,
        harmonic_decay: float = 0.6,
        window_semitones: float = 4.0 / 3.0,
        apply_detuning_correction: bool = True,
    ) -> None:
        if (custom_major_profile is None) != (custom_minor_profile is None):
            raise ContractValidationError(
                "Both custom_major_profile and custom_minor_profile must be provided together."
            )
        if custom_major_profile is not None and custom_minor_profile is not None:
            self._custom_major = _validate_custom_profile(
                custom_major_profile, "custom_major_profile"
            )
            self._custom_minor = _validate_custom_profile(
                custom_minor_profile, "custom_minor_profile"
            )
        else:
            self._custom_major = DEFAULT_CUSTOM_MAJOR_PROFILE
            self._custom_minor = DEFAULT_CUSTOM_MINOR_PROFILE

        if (
            isinstance(num_harmonics, bool)
            or not isinstance(num_harmonics, int)
            or num_harmonics < 1
        ):
            raise ContractValidationError(f"num_harmonics must be >= 1, got {num_harmonics!r}.")
        if (
            isinstance(harmonic_decay, bool)
            or not isinstance(harmonic_decay, (int, float))
            or not math.isfinite(harmonic_decay)
            or not (0.0 < float(harmonic_decay) <= 1.0)
        ):
            raise ContractValidationError(
                f"harmonic_decay must be in (0.0, 1.0], got {harmonic_decay!r}."
            )
        if (
            isinstance(window_semitones, bool)
            or not isinstance(window_semitones, (int, float))
            or not math.isfinite(window_semitones)
            or not (0.25 <= float(window_semitones) <= 2.0)
        ):
            raise ContractValidationError(
                f"window_semitones must be in [0.25, 2.0], got {window_semitones!r}."
            )

        self._num_harmonics = num_harmonics
        self._harmonic_decay = float(harmonic_decay)
        self._window_semitones = float(window_semitones)
        self._apply_detuning_correction = bool(apply_detuning_correction)

    def _templates_for_profile(
        self, profile: KeyProfile
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if not isinstance(profile, KeyProfile):
            raise AudioProcessingError(
                f"profile must be a KeyProfile, got {type(profile).__name__}."
            )
        if profile is KeyProfile.EDMA:
            return (
                np.array(EDMA_MAJOR_PROFILE, dtype=np.float64),
                np.array(EDMA_MINOR_PROFILE, dtype=np.float64),
            )
        if profile is KeyProfile.BGATE:
            return (
                np.array(BGATE_MAJOR_PROFILE, dtype=np.float64),
                np.array(BGATE_MINOR_PROFILE, dtype=np.float64),
            )
        return (
            np.array(self._custom_major, dtype=np.float64),
            np.array(self._custom_minor, dtype=np.float64),
        )

    def analyze_key(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        profile: KeyProfile = KeyProfile.EDMA,
    ) -> KeyAnalysis:
        """Analyze concert-pitch tuning and musical key using 36-bin HPCP correlation."""
        sr = _validate_sample_rate(sample_rate_hz)
        major_template, minor_template = self._templates_for_profile(profile)
        mono = _prepare_mono_f64(audio)

        tuning = estimate_tuning(mono, sr)
        hpcp_36 = compute_hpcp_36(
            mono,
            sr,
            reference_frequency_hz=tuning.tuning_frequency_hz,
            apply_detuning_correction=self._apply_detuning_correction,
            num_harmonics=self._num_harmonics,
            harmonic_decay=self._harmonic_decay,
            window_semitones=self._window_semitones,
        )
        pcp_12 = fold_hpcp_36_to_12(hpcp_36)

        if float(np.linalg.norm(pcp_12)) <= 1e-12:
            fallback_primary = KeyCandidate(
                tonic="A",
                mode=MusicalMode.MINOR,
                camelot=CamelotKey(8, CamelotRing.A),
                strength=0.0,
            )
            fallback_runner = KeyCandidate(
                tonic="C",
                mode=MusicalMode.MAJOR,
                camelot=CamelotKey(8, CamelotRing.B),
                strength=0.0,
            )
            return KeyAnalysis(
                primary=fallback_primary,
                tuning_frequency_hz=tuning.tuning_frequency_hz,
                detuning_cents=tuning.detuning_cents,
                confidence=0.0,
                first_to_second_relative_strength=0.0,
                profile=profile,
                runner_up=fallback_runner,
            )

        scored: list[tuple[float, str, KeyCandidate]] = []
        for pc in range(12):
            major_camelot = CamelotKey(_PITCH_CLASS_MAJOR_CAMELOT[pc], CamelotRing.B)
            major_corr = _pearson_correlation(pcp_12, np.roll(major_template, pc))
            major_strength = min(1.0, max(0.0, major_corr))
            major_candidate = KeyCandidate(
                tonic=major_camelot.canonical_tonic,
                mode=MusicalMode.MAJOR,
                camelot=major_camelot,
                strength=major_strength,
            )
            scored.append((major_corr, major_camelot.code, major_candidate))

            minor_camelot = CamelotKey(_PITCH_CLASS_MINOR_CAMELOT[pc], CamelotRing.A)
            minor_corr = _pearson_correlation(pcp_12, np.roll(minor_template, pc))
            minor_strength = min(1.0, max(0.0, minor_corr))
            minor_candidate = KeyCandidate(
                tonic=minor_camelot.canonical_tonic,
                mode=MusicalMode.MINOR,
                camelot=minor_camelot,
                strength=minor_strength,
            )
            scored.append((minor_corr, minor_camelot.code, minor_candidate))

        # Sort descending by raw correlation, with deterministic tie-breaking by Camelot code.
        scored.sort(key=lambda item: (-item[0], item[1]))
        primary = scored[0][2]
        runner_up = scored[1][2]

        s1 = primary.strength
        s2 = runner_up.strength
        rel_strength = (s1 - s2) / s1 if s1 > 0.0 else 0.0

        return KeyAnalysis(
            primary=primary,
            tuning_frequency_hz=tuning.tuning_frequency_hz,
            detuning_cents=tuning.detuning_cents,
            confidence=s1,
            first_to_second_relative_strength=max(0.0, rel_strength),
            profile=profile,
            runner_up=runner_up,
        )


# ---------------------------------------------------------------------------
# 3. Enharmonic-Safe Camelot / Open Key Notation & Minimal-Semitone Solver
# ---------------------------------------------------------------------------


def parse_open_key(value: str) -> CamelotKey:
    """Parse an Open Key string ('1m'-'12m' or '1d'-'12d') into a CamelotKey."""
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError("open_key must be a non-empty string.")
    match = _OPEN_KEY_CODE_RE.fullmatch(value.strip())
    if match is None:
        raise ContractValidationError(f"Invalid Open Key code: {value!r}.")
    open_number = int(match.group(1))
    suffix = match.group(2).lower()
    camelot_number = ((open_number + 6) % 12) + 1
    ring = CamelotRing.A if suffix == "m" else CamelotRing.B
    return CamelotKey(number=camelot_number, ring=ring)


def format_open_key(key: CamelotKey) -> str:
    """Format a CamelotKey as Open Key notation ('1m'-'12m' / '1d'-'12d')."""
    if not isinstance(key, CamelotKey):
        raise ContractValidationError(f"key must be a CamelotKey, got {type(key).__name__}.")
    return key.open_key


def parse_standard_key(value: str) -> CamelotKey:
    """Parse standard musical notation (including enharmonic spellings) to a CamelotKey.

    Supports full forms ('G# minor', 'Ab minor', 'F# major', 'Gb major') and compact DJ
    forms ('G#m', 'Abm', 'F#', 'Gb', 'C#m', 'Dbm', 'A min', 'C maj', Unicode sharp/flat).
    """
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError("key_name must be a non-empty string.")
    cleaned = value.strip()
    match = _STANDARD_KEY_RE.fullmatch(cleaned)
    if match is None:
        raise ContractValidationError(f"Unrecognized standard musical key: {value!r}.")

    note_letter = match.group(1).upper()
    accidental = match.group(2)
    mode_token = match.group(3)

    if accidental in ("#", "\u266f"):
        norm_accidental = "#"
    elif accidental in ("b", "B", "\u266d"):
        norm_accidental = "b"
    else:
        norm_accidental = ""

    if mode_token is None or mode_token == "M" or mode_token.lower() in ("major", "maj"):
        mode = MusicalMode.MAJOR
    elif mode_token == "m" or mode_token.lower() in ("minor", "min"):
        mode = MusicalMode.MINOR
    else:
        raise ContractValidationError(f"Unrecognized musical mode token: {mode_token!r}.")

    return CamelotKey.from_tonic_mode(f"{note_letter}{norm_accidental}", mode)


def parse_musical_key(value: CamelotKey | str) -> CamelotKey:
    """Parse a CamelotKey, Camelot code ('1A'-'12B'), Open Key ('1m'-'12d'), or standard key."""
    if isinstance(value, CamelotKey):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError("Musical key must be a CamelotKey or non-empty string.")
    stripped = value.strip()
    if _CAMELOT_CODE_RE.fullmatch(stripped) is not None:
        return CamelotKey.parse(stripped)
    if _OPEN_KEY_CODE_RE.fullmatch(stripped) is not None:
        return parse_open_key(stripped)
    return parse_standard_key(stripped)


def format_key_notations(key: CamelotKey | str) -> KeyNotationView:
    """Return Camelot, Open Key, canonical name, and enharmonic aliases for a key."""
    resolved = parse_musical_key(key)
    aliases = (
        _ENHARMONIC_ALIASES_MINOR[resolved.number]
        if resolved.ring is CamelotRing.A
        else _ENHARMONIC_ALIASES_MAJOR[resolved.number]
    )
    return KeyNotationView(
        camelot=resolved.code,
        open_key=resolved.open_key,
        canonical_name=resolved.canonical_name,
        tonic=resolved.canonical_tonic,
        mode=resolved.mode,
        enharmonic_aliases=aliases,
    )


def transpose_camelot(key: CamelotKey | str, semitones: int) -> CamelotKey:
    """Apply the forward Camelot wheel rule: C_new = ((C_old - 1 + 7 * delta_s) % 12) + 1."""
    resolved = parse_musical_key(key)
    return resolved.transpose(semitones)


def minimal_semitone_shift(source_key: CamelotKey | str, target_key: CamelotKey | str) -> int:
    """Compute minimal signed semitone shift in [-6, +6]: ((7 * (C_target - C_B) + 6) % 12) - 6."""
    src = parse_musical_key(source_key)
    tgt = parse_musical_key(target_key)
    return src.semitones_to(tgt)


def exact_semitone_shifts(
    source_key: CamelotKey | str, target_key: CamelotKey | str
) -> tuple[int, ...]:
    """Return minimal exact shift(s), surfacing both (-6, +6) on tritone tie symmetry."""
    delta = minimal_semitone_shift(source_key, target_key)
    if abs(delta) == 6:
        return (-6, 6)
    return (delta,)


def combined_semitone_shift(
    semitone_interval: int,
    source_tuning_hz: float,
    master_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
) -> float:
    """Compute net fractional semitone shift: delta_s + 12 * log2(f_master / f_track)."""
    return net_semitone_shift(semitone_interval, source_tuning_hz, master_tuning_hz)


def _classify_harmonic_relation(
    shifted: CamelotKey, target: CamelotKey
) -> tuple[HarmonicRelation, int] | None:
    diff = (shifted.number - target.number) % 12
    same_ring = shifted.ring is target.ring
    if diff == 0:
        return (HarmonicRelation.EXACT_MATCH if same_ring else HarmonicRelation.RELATIVE_MODE, 7)
    if diff == 11:
        return (
            HarmonicRelation.CAMELOT_NEIGHBOR_MINUS
            if same_ring
            else HarmonicRelation.RELATIVE_NEIGHBOR_MINUS,
            6,
        )
    if diff == 1:
        return (
            HarmonicRelation.CAMELOT_NEIGHBOR_PLUS
            if same_ring
            else HarmonicRelation.RELATIVE_NEIGHBOR_PLUS,
            6,
        )
    return None


def _validate_positive_tuning(value: float, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ContractValidationError(
            f"{field_name} must be a positive finite number, got {value!r}."
        )
    return float(value)


def _build_split_plan(
    source: CamelotKey,
    target: CamelotKey,
    signed_exact_shift: int,
    *,
    source_tuning_hz: float,
    target_tuning_hz: float,
    master_tuning_hz: float,
    max_vocal_shift: int,
) -> SplitTranspositionPlan:
    sign = 1 if signed_exact_shift > 0 else -1
    vocal_magnitude = min(max_vocal_shift, abs(signed_exact_shift) // 2)
    vocal_shift = sign * vocal_magnitude
    instrumental_shift = vocal_shift - signed_exact_shift

    vocal_landed = source.transpose(vocal_shift)
    inst_landed = target.transpose(instrumental_shift)
    return SplitTranspositionPlan(
        vocal_semitone_shift=vocal_shift,
        instrumental_semitone_shift=instrumental_shift,
        vocal_applied_semitones=net_semitone_shift(vocal_shift, source_tuning_hz, master_tuning_hz),
        instrumental_applied_semitones=net_semitone_shift(
            instrumental_shift, target_tuning_hz, master_tuning_hz
        ),
        vocal_landed_key=vocal_landed,
        instrumental_landed_key=inst_landed,
        vocal_tier=CamelotKey.classify_vocal_shift(vocal_shift),
        instrumental_tier=CamelotKey.classify_vocal_shift(instrumental_shift),
        total_semitone_effort=abs(vocal_shift) + abs(instrumental_shift),
        is_exact_lock=(vocal_landed.number == inst_landed.number),
    )


def solve_camelot_transposition(
    source_key: CamelotKey | str,
    target_key: CamelotKey | str,
    *,
    source_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
    target_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
    master_tuning_hz: float | None = None,
    max_vocal_shift: int = 2,
    allow_relative_neighbor: bool = True,
) -> CamelotTranspositionSolution:
    """Solve exact lock, split-transposition, and compatible-zone harmonic shifts.

    Parameters
    ----------
    source_key:
        Track B (typically the vocal stem being transposed) as CamelotKey or string.
    target_key:
        Track A (typically the instrumental target) as CamelotKey or string.
    source_tuning_hz:
        Detected concert pitch of Track B (Hz).
    target_tuning_hz:
        Detected concert pitch of Track A (Hz).
    master_tuning_hz:
        Target concert pitch reference (Hz); defaults to ``target_tuning_hz``.
    max_vocal_shift:
        Maximum vocal semitone shift magnitude allowed in automatic split-transposition
        plans (defaults to ``2`` to keep vocals inside ``VocalShiftTier.OPTIMAL``).
    allow_relative_neighbor:
        When True (default, per SPEC 24-key compatible-zone theorem), permits landing on
        relative +/-1 Camelot neighbors (sharing 6 of 7 scale notes) so every pair across
        all 24 x 24 keys reaches compatibility within 0..+/-2 semitones.
    """
    src = parse_musical_key(source_key)
    tgt = parse_musical_key(target_key)
    src_hz = _validate_positive_tuning(source_tuning_hz, "source_tuning_hz")
    tgt_hz = _validate_positive_tuning(target_tuning_hz, "target_tuning_hz")
    master_hz = (
        tgt_hz
        if master_tuning_hz is None
        else _validate_positive_tuning(master_tuning_hz, "master_tuning_hz")
    )
    if isinstance(max_vocal_shift, bool) or not isinstance(max_vocal_shift, int):
        raise ContractValidationError(
            f"max_vocal_shift must be an integer, got {type(max_vocal_shift).__name__}."
        )
    if not (0 <= max_vocal_shift <= 3):
        raise ContractValidationError(f"max_vocal_shift must be in [0, 3], got {max_vocal_shift}.")

    exact_shift = src.semitones_to(tgt)
    all_exact = exact_semitone_shifts(src, tgt)
    exact_landed = src.transpose(exact_shift)
    exact_relation = (
        HarmonicRelation.EXACT_MATCH
        if exact_landed.ring is tgt.ring
        else HarmonicRelation.RELATIVE_MODE
    )
    exact_tier = CamelotKey.classify_vocal_shift(exact_shift)
    exact_applied = net_semitone_shift(exact_shift, src_hz, master_hz)

    if exact_tier is VocalShiftTier.SPLIT_TRANSPOSITION:
        plans = tuple(
            _build_split_plan(
                src,
                tgt,
                candidate_shift,
                source_tuning_hz=src_hz,
                target_tuning_hz=tgt_hz,
                master_tuning_hz=master_hz,
                max_vocal_shift=max_vocal_shift,
            )
            for candidate_shift in all_exact
        )
        primary_split: SplitTranspositionPlan | None = plans[0]
    else:
        plans = ()
        primary_split = None

    raw_options: list[CompatibleZoneOption] = []
    for shift in range(-6, 7):
        landed = src.transpose(shift)
        if not allow_relative_neighbor and not landed.is_harmonically_compatible(tgt):
            continue
        classified = _classify_harmonic_relation(landed, tgt)
        if classified is None:
            continue
        relation, shared_notes = classified
        tier = CamelotKey.classify_vocal_shift(shift)
        raw_options.append(
            CompatibleZoneOption(
                semitone_shift=shift,
                applied_semitones=net_semitone_shift(shift, src_hz, master_hz),
                landed_key=landed,
                relation=relation,
                shared_scale_notes=shared_notes,
                vocal_tier=tier,
                formant_lock_mandatory=(tier is not VocalShiftTier.OPTIMAL),
            )
        )

    min_abs = min(abs(opt.semitone_shift) for opt in raw_options)
    minimal_options = [opt for opt in raw_options if abs(opt.semitone_shift) == min_abs]
    # Prefer exact/relative match (7 shared notes) over neighbor (6 shared notes), then shift order.
    minimal_options.sort(key=lambda opt: (-opt.shared_scale_notes, opt.semitone_shift))
    compatible_tuple = tuple(minimal_options)

    return CamelotTranspositionSolution(
        source_key=src,
        target_key=tgt,
        source_tuning_hz=src_hz,
        target_tuning_hz=tgt_hz,
        master_tuning_hz=master_hz,
        exact_semitone_shift=exact_shift,
        exact_semitone_shifts=all_exact,
        exact_applied_semitones=exact_applied,
        exact_landed_key=exact_landed,
        exact_relation=exact_relation,
        exact_vocal_tier=exact_tier,
        formant_lock_mandatory=(exact_tier is not VocalShiftTier.OPTIMAL),
        split_plan=primary_split,
        split_plans=plans,
        compatible_zone_options=compatible_tuple,
        recommended_compatible_option=compatible_tuple[0],
    )


__all__ = [
    "BGATE_MAJOR_PROFILE",
    "BGATE_MINOR_PROFILE",
    "DEFAULT_CUSTOM_MAJOR_PROFILE",
    "DEFAULT_CUSTOM_MINOR_PROFILE",
    "EDMA_MAJOR_PROFILE",
    "EDMA_MINOR_PROFILE",
    "HPCP_BINS_PER_SEMITONE",
    "HPCP_NUM_BINS",
    "MAX_TUNING_FREQUENCY_HZ",
    "MIN_ANALYSIS_SAMPLE_RATE_HZ",
    "MIN_TUNING_FREQUENCY_HZ",
    "CamelotTranspositionSolution",
    "CompatibleZoneOption",
    "HarmonicRelation",
    "HpcpKeyDetector",
    "KeyNotationView",
    "SplitTranspositionPlan",
    "TuningEstimate",
    "combined_semitone_shift",
    "compute_hpcp_36",
    "estimate_tuning",
    "exact_semitone_shifts",
    "fold_hpcp_36_to_12",
    "format_key_notations",
    "format_open_key",
    "minimal_semitone_shift",
    "parse_musical_key",
    "parse_open_key",
    "parse_standard_key",
    "solve_camelot_transposition",
    "transpose_camelot",
]
