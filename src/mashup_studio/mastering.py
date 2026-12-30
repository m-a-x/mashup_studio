"""ITU-R BS.1770-4 loudness metering, import gain matching, and two-pass mastering.

Implements :class:`mashup_studio.contracts.LoudnessMasterer` under Licensing Track B
(Permissive / LGPL) using ``pyloudnorm`` (MIT), ``scipy.signal`` (BSD), and ``numpy`` (BSD):

- Integrated BS.1770-4 gated loudness (``pyloudnorm.Meter``) with graceful handling of
  pure silence, ``<= -70.0 LUFS`` gate-floor audio, and short buffers (``< 0.4 s``).
- Loudness Range (LRA) per EBU Tech 3342 (3 s sliding short-term loudness blocks,
  0.1 s step, ``-70 LUFS`` absolute and ``-20 LU`` relative gating, 95th-10th percentile).
- 4x oversampled inter-sample true peak (``dBTP``) via polyphase FIR interpolation
  (``scipy.signal.resample_poly``).
- ``-16 LUFS`` internal mixing reference import gain matching (constant linear gain,
  never amplifying below-gate-floor silence/noise).
- Two-pass linear export normalization (zero dynamic pumping) followed by a
  stereo-linked lookahead true-peak limiter guaranteeing output ``<= ceiling_dbtp``
  with smooth attack/release envelopes and zero hard clipping or NaN/Inf samples.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Final

import numpy as np
import pyloudnorm
from scipy import ndimage, signal

from mashup_studio.contracts import (
    DEFAULT_MIXING_REFERENCE_LUFS,
    DEFAULT_SAMPLE_RATE_HZ,
    DEFAULT_TRUE_PEAK_CEILING_DBTP,
    LUFS_GATE_FLOOR,
    AudioProcessingError,
    ContractValidationError,
    LoudnessMeasurement,
    MasteringConfig,
    MasteringReport,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


_BS1770_CHANNEL_GAINS: Final[tuple[float, ...]] = (1.0, 1.0, 1.0, 1.41, 1.41)
_BS1770_BLOCK_SECONDS: Final[float] = 0.400
_LRA_BLOCK_SECONDS: Final[float] = 3.0
_LRA_STEP_SECONDS: Final[float] = 0.1
_LRA_RELATIVE_GATE_LU: Final[float] = -20.0
_LRA_LOW_PERCENTILE: Final[float] = 10.0
_LRA_HIGH_PERCENTILE: Final[float] = 95.0
_MIN_SAMPLE_RATE_HZ: Final[int] = 8_000
_MIN_LINEAR_GAIN: Final[float] = 1e-12
_LIMITER_REFINEMENT_PASSES: Final[int] = 4
_LIMITER_SAFETY_MARGIN: Final[float] = 1e-4
_TRUE_PEAK_CHUNK_FRAMES: Final[int] = 65_536
_TRUE_PEAK_OVERLAP_FRAMES: Final[int] = 64


# ---------------------------------------------------------------------------
# Input Validation & Signal Normalization Helpers
# ---------------------------------------------------------------------------


def _require_sample_rate(sample_rate_hz: int) -> int:
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise AudioProcessingError(
            f"sample_rate_hz must be an integer, got {type(sample_rate_hz).__name__}."
        )
    if sample_rate_hz < _MIN_SAMPLE_RATE_HZ:
        raise AudioProcessingError(
            f"sample_rate_hz must be >= {_MIN_SAMPLE_RATE_HZ}, got {sample_rate_hz}."
        )
    return sample_rate_hz


def _require_oversample_factor(oversample_factor: int) -> int:
    if isinstance(oversample_factor, bool) or not isinstance(oversample_factor, int):
        raise AudioProcessingError(
            f"oversample_factor must be an integer, got {type(oversample_factor).__name__}."
        )
    if oversample_factor not in (1, 2, 4, 8):
        raise AudioProcessingError(
            f"oversample_factor must be one of (1, 2, 4, 8), got {oversample_factor}."
        )
    return oversample_factor


def _require_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AudioProcessingError(f"{name} must be a finite float, got {value!r}.")
    return float(value)


def _prepare_audio_f64(
    audio: NDArray[np.float32],
    *,
    max_channels: int = 5,
) -> tuple[NDArray[np.float64], bool]:
    """Validate audio array and return contiguous float64 view plus mono-1D flag."""
    arr = np.asarray(audio)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(f"Expected floating-point audio array, got dtype {arr.dtype!r}.")
    if arr.ndim not in (1, 2):
        raise AudioProcessingError(
            f"Expected 1D (frames,) or 2D (frames, channels) audio array, got {arr.ndim}D."
        )
    if arr.ndim == 2 and (arr.shape[1] < 1 or arr.shape[1] > max_channels):
        raise AudioProcessingError(
            f"Audio channel count must be in [1, {max_channels}], got {arr.shape[1]}."
        )
    data = np.ascontiguousarray(arr, dtype=np.float64)
    if data.size > 0 and not np.all(np.isfinite(data)):
        raise AudioProcessingError("Audio buffer contains NaN or infinite samples.")
    is_1d = arr.ndim == 1
    return data, is_1d


def _as_2d(data: NDArray[np.float64]) -> NDArray[np.float64]:
    if data.ndim == 1:
        return data[:, np.newaxis]
    return data


def _linear_to_db(value: float) -> float:
    if value <= 0.0:
        return -math.inf
    return 20.0 * math.log10(value)


def _db_to_linear(db_value: float) -> float:
    return float(10.0 ** (db_value / 20.0))


# ---------------------------------------------------------------------------
# K-Weighting & True-Peak Primitives
# ---------------------------------------------------------------------------


def _bs1770_k_weighting_biquads(
    sample_rate_hz: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute public ITU-R BS.1770-4 K-weighting biquad coefficients for ``sample_rate_hz``.

    Stage 1 is the acoustic head-effect high-shelf pre-filter (+4 dB at ~1.68 kHz);
    Stage 2 is the RLB 2nd-order high-pass filter (~38.14 Hz). Uses the exact
    bilinear-transform closed forms from ITU-R BS.1770-4 / De Man (2018).
    """
    fs = float(sample_rate_hz)

    # Stage 1: high-shelf pre-filter
    db = 3.999843853973347
    f0_shelf = 1681.974450955533
    q_shelf = 0.7071752369554196
    k_s = math.tan(math.pi * f0_shelf / fs)
    vh = 10.0 ** (db / 20.0)
    vb = vh**0.4996667741545416
    a0_s = 1.0 + k_s / q_shelf + k_s * k_s
    b_shelf = np.array(
        [
            (vh + vb * k_s / q_shelf + k_s * k_s) / a0_s,
            2.0 * (k_s * k_s - vh) / a0_s,
            (vh - vb * k_s / q_shelf + k_s * k_s) / a0_s,
        ],
        dtype=np.float64,
    )
    a_shelf = np.array(
        [
            1.0,
            2.0 * (k_s * k_s - 1.0) / a0_s,
            (1.0 - k_s / q_shelf + k_s * k_s) / a0_s,
        ],
        dtype=np.float64,
    )

    # Stage 2: RLB high-pass filter
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = math.tan(math.pi * f0_hp / fs)
    a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    b_hp = np.array([1.0 / a0_hp, -2.0 / a0_hp, 1.0 / a0_hp], dtype=np.float64)
    a_hp = np.array(
        [
            1.0,
            2.0 * (k_hp * k_hp - 1.0) / a0_hp,
            (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp,
        ],
        dtype=np.float64,
    )
    return b_shelf, a_shelf, b_hp, a_hp


def _apply_k_weighting(
    data_2d: NDArray[np.float64],
    sample_rate_hz: int,
) -> NDArray[np.float64]:
    """Apply ITU-R BS.1770-4 K-weighting via public SciPy biquads."""
    b_shelf, a_shelf, b_hp, a_hp = _bs1770_k_weighting_biquads(sample_rate_hz)
    stage1 = signal.lfilter(b_shelf, a_shelf, data_2d, axis=0)
    stage2 = signal.lfilter(b_hp, a_hp, stage1, axis=0)
    return np.asarray(stage2, dtype=np.float64)


def _oversample_true_peak_envelope(
    data_2d: NDArray[np.float64],
    oversample_factor: int,
) -> NDArray[np.float64]:
    """Compute per-frame stereo-linked oversampled true-peak envelope via overlap-save."""
    n_frames = data_2d.shape[0]
    if n_frames == 0:
        return np.empty((0,), dtype=np.float64)
    sample_env = np.max(np.abs(data_2d), axis=1)
    if oversample_factor == 1:
        return np.asarray(sample_env, dtype=np.float64)

    tp_env = np.empty((n_frames,), dtype=np.float64)
    chunk_frames = _TRUE_PEAK_CHUNK_FRAMES
    pad_frames = _TRUE_PEAK_OVERLAP_FRAMES

    for start in range(0, n_frames, chunk_frames):
        end = min(n_frames, start + chunk_frames)
        chunk_len = end - start
        in_lo = max(0, start - pad_frames)
        in_hi = min(n_frames, end + pad_frames)
        left_pad = start - in_lo

        oversampled = np.asarray(
            signal.resample_poly(data_2d[in_lo:in_hi], up=oversample_factor, down=1, axis=0),
            dtype=np.float64,
        )
        os_start = left_pad * oversample_factor
        os_need = chunk_len * oversample_factor
        os_end = os_start + os_need
        valid_os = oversampled[os_start:os_end]
        linked_os = np.max(np.abs(valid_os), axis=1)
        if linked_os.shape[0] >= os_need:
            chunk_tp = np.max(linked_os[:os_need].reshape(chunk_len, oversample_factor), axis=1)
        else:
            padded = np.zeros(os_need, dtype=np.float64)
            padded[: linked_os.shape[0]] = linked_os
            chunk_tp = np.max(padded.reshape(chunk_len, oversample_factor), axis=1)
        tp_env[start:end] = chunk_tp

    return np.asarray(np.maximum(sample_env, tp_env), dtype=np.float64)


def _measure_true_peak_linear(
    data_2d: NDArray[np.float64],
    oversample_factor: int,
) -> float:
    """Measure scalar oversampled true-peak amplitude with bounded O(chunk) memory."""
    n_frames = data_2d.shape[0]
    if n_frames == 0:
        return 0.0
    sample_peak = float(np.max(np.abs(data_2d)))
    if sample_peak <= 0.0 or oversample_factor == 1:
        return sample_peak

    max_peak = sample_peak
    chunk_frames = _TRUE_PEAK_CHUNK_FRAMES
    pad_frames = _TRUE_PEAK_OVERLAP_FRAMES
    for start in range(0, n_frames, chunk_frames):
        end = min(n_frames, start + chunk_frames)
        chunk_len = end - start
        in_lo = max(0, start - pad_frames)
        in_hi = min(n_frames, end + pad_frames)
        left_pad = start - in_lo

        oversampled = np.asarray(
            signal.resample_poly(data_2d[in_lo:in_hi], up=oversample_factor, down=1, axis=0),
            dtype=np.float64,
        )
        os_start = left_pad * oversample_factor
        os_end = os_start + chunk_len * oversample_factor
        valid_os = oversampled[os_start:os_end]
        if valid_os.size > 0:
            chunk_peak = float(np.max(np.abs(valid_os)))
            if chunk_peak > max_peak:
                max_peak = chunk_peak
    return max_peak


# ---------------------------------------------------------------------------
# Public Measurement Functions
# ---------------------------------------------------------------------------


def measure_true_peak_dbtp(
    audio: NDArray[np.float32],
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    *,
    oversample_factor: int = 4,
) -> float:
    """Measure ITU-R BS.1770-4 oversampled inter-sample true peak in ``dBTP``.

    Uses polyphase FIR interpolation (``scipy.signal.resample_poly``) at
    ``oversample_factor`` (default 4x). Returns ``-inf`` for digital silence
    or empty buffers.
    """
    _require_sample_rate(sample_rate_hz)
    factor = _require_oversample_factor(oversample_factor)
    data, _ = _prepare_audio_f64(audio)
    peak_linear = _measure_true_peak_linear(_as_2d(data), factor)
    return _linear_to_db(peak_linear)


def compute_loudness_range_lu(
    audio: NDArray[np.float32],
    sample_rate_hz: int,
) -> float:
    """Compute Loudness Range (LRA, in LU) per EBU Tech 3342.

    Uses 3.0 s sliding short-term loudness blocks stepped every 0.1 s with
    ``-70.0 LUFS`` absolute gating and ``-20.0 LU`` relative gating, taking
    the 95th minus 10th percentile difference. Returns ``0.0`` for clips
    shorter than 3.0 s or silent / below-gate-floor signals.
    """
    sr = _require_sample_rate(sample_rate_hz)
    data, _ = _prepare_audio_f64(audio)
    data_2d = _as_2d(data)
    n_frames = data_2d.shape[0]
    window_frames = round(_LRA_BLOCK_SECONDS * sr)
    if n_frames < window_frames or float(np.max(np.abs(data_2d))) <= 0.0:
        return 0.0

    filtered = _apply_k_weighting(data_2d, sr)
    num_channels = filtered.shape[1]
    gains = np.asarray(_BS1770_CHANNEL_GAINS[:num_channels], dtype=np.float64)
    # Per-sample weighted instantaneous power sum_i G_i * y_i[n]^2
    weighted_power = np.sum(np.square(filtered) * gains[np.newaxis, :], axis=1)

    step_frames = max(1, round(_LRA_STEP_SECONDS * sr))
    if window_frames % step_frames == 0:
        sub_blocks_per_window = window_frames // step_frames
        num_sub_blocks = n_frames // step_frames
        if num_sub_blocks < sub_blocks_per_window:
            return 0.0
        usable = num_sub_blocks * step_frames
        sub_energy = np.sum(
            weighted_power[:usable].reshape(num_sub_blocks, step_frames),
            axis=1,
        )
        kernel = np.ones(sub_blocks_per_window, dtype=np.float64) / float(window_frames)
        block_power = np.convolve(sub_energy, kernel, mode="valid")
    else:
        num_blocks = (n_frames - window_frames) // step_frames + 1
        block_power = np.empty(num_blocks, dtype=np.float64)
        inv_window = 1.0 / float(window_frames)
        for idx in range(num_blocks):
            start = idx * step_frames
            block_power[idx] = float(np.sum(weighted_power[start : start + window_frames])) * (
                inv_window
            )

    positive_mask = block_power > 0.0
    if not np.any(positive_mask):
        return 0.0
    block_lufs = -0.691 + 10.0 * np.log10(block_power[positive_mask])

    # EBU Tech 3342 absolute gate (-70.0 LUFS)
    abs_mask = block_lufs > LUFS_GATE_FLOOR
    if int(np.count_nonzero(abs_mask)) < 2:
        return 0.0
    abs_lufs = block_lufs[abs_mask]
    abs_power = block_power[positive_mask][abs_mask]

    # EBU Tech 3342 relative gate (-20.0 LU below linear-power mean of abs-gated blocks)
    mean_abs_power = float(np.mean(abs_power))
    if mean_abs_power <= 0.0:
        return 0.0
    relative_threshold = -0.691 + 10.0 * math.log10(mean_abs_power) + _LRA_RELATIVE_GATE_LU
    rel_lufs = abs_lufs[abs_lufs > relative_threshold]
    if rel_lufs.size < 2:
        return 0.0

    low_pct = float(np.percentile(rel_lufs, _LRA_LOW_PERCENTILE))
    high_pct = float(np.percentile(rel_lufs, _LRA_HIGH_PERCENTILE))
    lra = high_pct - low_pct
    if not math.isfinite(lra) or lra <= 0.0:
        return 0.0
    return lra


def _measure_integrated_lufs_raw(
    data: NDArray[np.float64],
    sample_rate_hz: int,
) -> float:
    """Measure BS.1770-4 integrated loudness, handling silence and < 0.4 s buffers."""
    n_frames = data.shape[0]
    if n_frames == 0 or float(np.max(np.abs(data))) <= 0.0:
        return -math.inf

    min_pyloudnorm_frames = math.ceil(_BS1770_BLOCK_SECONDS * sample_rate_hz) + 1
    if n_frames < min_pyloudnorm_frames:
        # Short buffer fallback: apply identical BS.1770-4 K-weighting and single-block gating.
        data_2d = _as_2d(data)
        filtered = _apply_k_weighting(data_2d, sample_rate_hz)
        num_channels = filtered.shape[1]
        gains = _BS1770_CHANNEL_GAINS[:num_channels]
        weighted_ms = sum(
            gains[ch] * float(np.mean(np.square(filtered[:, ch]))) for ch in range(num_channels)
        )
        if weighted_ms <= 0.0:
            return -math.inf
        lufs = -0.691 + 10.0 * math.log10(weighted_ms)
        if not math.isfinite(lufs) or lufs < LUFS_GATE_FLOOR:
            return -math.inf
        return lufs

    meter = pyloudnorm.Meter(sample_rate_hz)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lufs = float(meter.integrated_loudness(data))
    if math.isnan(lufs) or lufs == -math.inf or lufs < LUFS_GATE_FLOOR:
        return -math.inf
    return lufs


def measure_loudness(
    audio: NDArray[np.float32],
    sample_rate_hz: int,
    *,
    oversample_factor: int = 4,
    gate_floor_lufs: float = LUFS_GATE_FLOOR,
) -> LoudnessMeasurement:
    """Measure ITU-R BS.1770-4 integrated loudness, LRA, sample peak, and true peak."""
    sr = _require_sample_rate(sample_rate_hz)
    factor = _require_oversample_factor(oversample_factor)
    gate_floor = _require_finite_float(gate_floor_lufs, "gate_floor_lufs")
    if gate_floor < LUFS_GATE_FLOOR:
        raise AudioProcessingError(
            f"gate_floor_lufs must be >= {LUFS_GATE_FLOOR} (BS.1770-4 absolute gate), "
            f"got {gate_floor}."
        )
    data, _ = _prepare_audio_f64(audio)
    data_2d = _as_2d(data)

    if data_2d.shape[0] == 0:
        return LoudnessMeasurement(
            integrated_lufs=-math.inf,
            loudness_range_lu=0.0,
            sample_peak_dbfs=-math.inf,
            true_peak_dbtp=-math.inf,
            is_below_gate_floor=True,
        )

    sample_peak_lin = float(np.max(np.abs(data_2d)))
    sample_peak_dbfs = _linear_to_db(sample_peak_lin)
    if sample_peak_lin <= 0.0:
        return LoudnessMeasurement(
            integrated_lufs=-math.inf,
            loudness_range_lu=0.0,
            sample_peak_dbfs=-math.inf,
            true_peak_dbtp=-math.inf,
            is_below_gate_floor=True,
        )

    true_peak_lin = _measure_true_peak_linear(data_2d, factor)
    true_peak_dbtp = _linear_to_db(true_peak_lin)

    integrated_lufs = _measure_integrated_lufs_raw(data, sr)
    is_below_gate_floor = (
        integrated_lufs == -math.inf
        or integrated_lufs <= LUFS_GATE_FLOOR
        or integrated_lufs <= gate_floor
    )
    if is_below_gate_floor and integrated_lufs < LUFS_GATE_FLOOR:
        integrated_lufs = -math.inf

    lra = 0.0 if integrated_lufs == -math.inf else compute_loudness_range_lu(audio, sr)

    try:
        return LoudnessMeasurement(
            integrated_lufs=integrated_lufs,
            loudness_range_lu=lra,
            sample_peak_dbfs=sample_peak_dbfs,
            true_peak_dbtp=true_peak_dbtp,
            is_below_gate_floor=is_below_gate_floor,
        )
    except ContractValidationError as err:
        raise AudioProcessingError(f"Invalid loudness measurement telemetry: {err}") from err


# ---------------------------------------------------------------------------
# Import Gain Matching (-16 LUFS Reference)
# ---------------------------------------------------------------------------


def match_import_gain(
    audio: NDArray[np.float32],
    sample_rate_hz: int,
    *,
    target_lufs: float = DEFAULT_MIXING_REFERENCE_LUFS,
) -> tuple[NDArray[np.float32], float, LoudnessMeasurement]:
    """Match an imported audio buffer to ``target_lufs`` via constant linear gain.

    Returns ``(matched_audio_f32, applied_gain_db, input_measurement)``.
    When ``input_measurement.is_below_gate_floor`` is ``True`` (pure silence or
    noise at/below ``-70.0 LUFS``), returns an unmodified float32 copy with
    ``0.0 dB`` gain so silent regions are never amplified.
    """
    sr = _require_sample_rate(sample_rate_hz)
    target = _require_finite_float(target_lufs, "target_lufs")
    if not (LUFS_GATE_FLOOR < target <= 0.0):
        raise AudioProcessingError(
            f"target_lufs must be in ({LUFS_GATE_FLOOR}, 0.0], got {target}."
        )
    data, _ = _prepare_audio_f64(audio)
    measurement = measure_loudness(audio, sr)
    if measurement.is_below_gate_floor or not math.isfinite(measurement.integrated_lufs):
        return np.ascontiguousarray(data, dtype=np.float32), 0.0, measurement

    gain_db = target - measurement.integrated_lufs
    linear_gain = _db_to_linear(gain_db)
    matched = np.ascontiguousarray(data * linear_gain, dtype=np.float32)
    return matched, float(gain_db), measurement


# ---------------------------------------------------------------------------
# Stereo-Linked Lookahead True-Peak Limiter
# ---------------------------------------------------------------------------


def _sliding_forward_min(
    values: NDArray[np.float64],
    lookahead_samples: int,
) -> NDArray[np.float64]:
    """Return ``min(values[n : min(N, n + lookahead_samples + 1)])`` for every frame ``n``."""
    n_frames = values.shape[0]
    if n_frames == 0 or lookahead_samples <= 0:
        return values.copy()
    window = lookahead_samples + 1
    padded = np.pad(values, (0, lookahead_samples), mode="constant", constant_values=1.0)
    filtered = np.asarray(
        ndimage.minimum_filter1d(padded, size=window, origin=0, mode="nearest"),
        dtype=np.float64,
    )
    center_offset = window // 2
    return filtered[center_offset : center_offset + n_frames].copy()


def _exponential_release_envelope(
    gain_reduction_nats: NDArray[np.float64],
    release_alpha: float,
    release_tau_samples: float,
) -> NDArray[np.float64]:
    """Exact vectorized instant-attack, exponential-release envelope in log-gain domain.

    Solves ``env[n] = max(gr[n], alpha * env[n - 1])`` exactly in O(N) block-vectorized
    NumPy without Python per-sample loops or floating-point overflow.
    """
    n_frames = gain_reduction_nats.shape[0]
    if n_frames == 0:
        return np.empty((0,), dtype=np.float64)
    if release_alpha <= 0.0:
        return gain_reduction_nats.copy()

    block_size = max(64, min(4_096, int(max(1.0, 10.0 * release_tau_samples))))
    output = np.empty(n_frames, dtype=np.float64)
    idx_full = np.arange(block_size, dtype=np.float64)
    decay_full = np.power(release_alpha, idx_full)
    inv_decay_full = np.power(release_alpha, -idx_full)
    carry_decay_full = decay_full * release_alpha

    prev_env = 0.0
    for start in range(0, n_frames, block_size):
        end = min(n_frames, start + block_size)
        length = end - start
        block = gain_reduction_nats[start:end]
        if prev_env <= 1e-15 and not np.any(block > 0.0):
            output[start:end] = 0.0
            prev_env = 0.0
            continue
        decay = decay_full[:length]
        inv_decay = inv_decay_full[:length]
        carry_decay = carry_decay_full[:length]
        cum = np.maximum.accumulate(block * inv_decay)
        env_block = np.maximum(prev_env * carry_decay, cum * decay)
        output[start:end] = env_block
        prev_env = float(env_block[-1])
    return output


def _smooth_lookahead_gain_curve(
    req_gain: NDArray[np.float64],
    lookahead_samples: int,
    release_samples: float,
) -> NDArray[np.float64]:
    """Compute C2-smooth lookahead + exponential-release gain curve <= ``req_gain`` everywhere."""
    n_frames = req_gain.shape[0]
    if n_frames == 0:
        return np.empty((0,), dtype=np.float64)

    width = min(max(1, lookahead_samples), n_frames)
    held = _sliding_forward_min(req_gain, width)

    release_alpha = math.exp(-1.0 / max(release_samples, 1.0))
    gr_nats = -np.log(np.clip(held, _MIN_LINEAR_GAIN, 1.0))
    env_nats = _exponential_release_envelope(gr_nats, release_alpha, release_samples)
    released_gain = np.exp(-env_nats)

    # Strictly positive interior Hann FIR kernel of length (width + 1)
    kernel = np.hanning(width + 3)[1:-1].astype(np.float64)
    kernel /= float(np.sum(kernel))

    # Left-pad with released_gain[0] so convex smoothing guarantees smooth[n] <= req_gain[n]
    padded = np.concatenate((np.full(width, released_gain[0], dtype=np.float64), released_gain))
    smoothed = np.asarray(signal.fftconvolve(padded, kernel, mode="valid"), dtype=np.float64)
    return np.clip(smoothed[:n_frames], _MIN_LINEAR_GAIN, 1.0)


def apply_true_peak_limiter(
    audio: NDArray[np.float32],
    sample_rate_hz: int,
    *,
    ceiling_dbtp: float = DEFAULT_TRUE_PEAK_CEILING_DBTP,
    lookahead_ms: float = 5.0,
    release_ms: float = 80.0,
    oversample_factor: int = 4,
) -> tuple[NDArray[np.float32], float]:
    """Apply a stereo-linked lookahead true-peak limiter to an audio buffer.

    Returns ``(limited_audio_f32, max_limiter_reduction_db)``.
    When the oversampled true peak is already ``<= ceiling_dbtp``, returns a
    copy of the input untouched with ``0.0 dB`` reduction.
    """
    sr = _require_sample_rate(sample_rate_hz)
    ceiling_db = _require_finite_float(ceiling_dbtp, "ceiling_dbtp")
    if not (-6.0 <= ceiling_db <= 0.0):
        raise AudioProcessingError(f"ceiling_dbtp must be in [-6.0, 0.0], got {ceiling_db}.")
    lookahead = _require_finite_float(lookahead_ms, "lookahead_ms")
    if not (0.5 <= lookahead <= 50.0):
        raise AudioProcessingError(f"lookahead_ms must be in [0.5, 50.0], got {lookahead}.")
    release = _require_finite_float(release_ms, "release_ms")
    if not (5.0 <= release <= 2000.0):
        raise AudioProcessingError(f"release_ms must be in [5.0, 2000.0], got {release}.")
    factor = _require_oversample_factor(oversample_factor)

    data, is_1d = _prepare_audio_f64(audio)
    data_2d = _as_2d(data)
    n_frames = data_2d.shape[0]
    if n_frames == 0:
        return np.ascontiguousarray(data, dtype=np.float32), 0.0

    ceiling_linear = _db_to_linear(ceiling_db)
    tp_env = _oversample_true_peak_envelope(data_2d, factor)
    if float(np.max(tp_env)) <= ceiling_linear:
        out_unchanged = np.ascontiguousarray(data, dtype=np.float32)
        if float(_measure_true_peak_linear(_as_2d(out_unchanged.astype(np.float64)), factor)) <= (
            ceiling_linear
        ):
            return out_unchanged, 0.0

    lookahead_samples = max(1, round(lookahead * 1e-3 * sr))
    release_samples = max(1.0, release * 1e-3 * sr)
    target_linear = ceiling_linear * (1.0 - _LIMITER_SAFETY_MARGIN)

    total_gain = np.ones(n_frames, dtype=np.float64)
    current = data_2d
    current_tp_env = tp_env

    for _ in range(_LIMITER_REFINEMENT_PASSES):
        req_gain = np.where(
            current_tp_env > target_linear,
            target_linear / np.maximum(current_tp_env, _MIN_LINEAR_GAIN),
            1.0,
        )
        req_gain = np.clip(req_gain, _MIN_LINEAR_GAIN, 1.0)
        step_gain = _smooth_lookahead_gain_curve(req_gain, lookahead_samples, release_samples)
        total_gain *= step_gain
        current = data_2d * total_gain[:, np.newaxis]
        post_tp_env = _oversample_true_peak_envelope(current, factor)
        if float(np.max(post_tp_env)) <= ceiling_linear:
            break
        current_tp_env = post_tp_env

    limited_f32_2d = np.ascontiguousarray(current, dtype=np.float32)
    post_f32_tp = _measure_true_peak_linear(limited_f32_2d.astype(np.float64), factor)
    if post_f32_tp > ceiling_linear:
        safety_scale = (ceiling_linear / post_f32_tp) * (1.0 - 1e-5)
        total_gain *= safety_scale
        limited_f32_2d = np.ascontiguousarray(current * safety_scale, dtype=np.float32)

    min_gain = float(np.min(total_gain))
    max_reduction_db = max(0.0, -_linear_to_db(max(min_gain, _MIN_LINEAR_GAIN)))
    limited_out = limited_f32_2d[:, 0].copy() if is_1d else limited_f32_2d
    return np.ascontiguousarray(limited_out, dtype=np.float32), float(max_reduction_db)


# ---------------------------------------------------------------------------
# Two-Pass Offline Mastering
# ---------------------------------------------------------------------------


def master_two_pass(
    audio: NDArray[np.float32],
    sample_rate_hz: int,
    *,
    config: MasteringConfig | None = None,
) -> tuple[NDArray[np.float32], MasteringReport]:
    """Run two-pass BS.1770-4 linear loudness normalization + true-peak limiting.

    Pass 1 measures integrated loudness, LRA, sample peak, and true peak. If the
    signal is silent or at/below ``config.gate_floor_lufs``, mastering bypasses
    cleanly with ``0.0 dB`` gain. Pass 2 applies strictly constant linear gain
    (zero dynamic pumping) followed by the stereo-linked lookahead true-peak
    limiter, then re-measures output telemetry into a :class:`MasteringReport`.
    """
    sr = _require_sample_rate(sample_rate_hz)
    cfg = MasteringConfig() if config is None else config
    if not isinstance(cfg, MasteringConfig):
        raise AudioProcessingError(
            f"config must be a MasteringConfig or None, got {type(cfg).__name__}."
        )

    data, _ = _prepare_audio_f64(audio)
    input_measurement = measure_loudness(
        audio,
        sr,
        oversample_factor=cfg.oversample_factor,
        gate_floor_lufs=cfg.gate_floor_lufs,
    )

    if (
        input_measurement.is_below_gate_floor
        or not math.isfinite(input_measurement.integrated_lufs)
        or input_measurement.integrated_lufs <= cfg.gate_floor_lufs
    ):
        bypassed = np.ascontiguousarray(data, dtype=np.float32)
        report = MasteringReport(
            input_measurement=input_measurement,
            output_measurement=input_measurement,
            applied_linear_gain_db=0.0,
            max_limiter_reduction_db=0.0,
            gate_floor_bypassed=True,
        )
        return bypassed, report

    # Pass 2a: strictly constant linear gain (no dynamic riding/pumping)
    applied_gain_db = float(cfg.target_lufs - input_measurement.integrated_lufs)
    linear_gain = _db_to_linear(applied_gain_db)
    gained_f32 = np.ascontiguousarray(data * linear_gain, dtype=np.float32)

    # Pass 2b: stereo-linked lookahead true-peak limiter
    mastered_f32, max_limiter_reduction_db = apply_true_peak_limiter(
        gained_f32,
        sr,
        ceiling_dbtp=cfg.true_peak_ceiling_dbtp,
        lookahead_ms=cfg.lookahead_ms,
        release_ms=cfg.release_ms,
        oversample_factor=cfg.oversample_factor,
    )

    output_measurement = measure_loudness(
        mastered_f32,
        sr,
        oversample_factor=cfg.oversample_factor,
        gate_floor_lufs=cfg.gate_floor_lufs,
    )
    report = MasteringReport(
        input_measurement=input_measurement,
        output_measurement=output_measurement,
        applied_linear_gain_db=applied_gain_db,
        max_limiter_reduction_db=max_limiter_reduction_db,
        gate_floor_bypassed=False,
    )
    return mastered_f32, report


# ---------------------------------------------------------------------------
# Concrete Protocol Implementation
# ---------------------------------------------------------------------------


class PyloudnormMasterer:
    """BS.1770-4 loudness meter, import gain matcher, and two-pass masterer.

    Implements :class:`mashup_studio.contracts.LoudnessMasterer`.
    """

    def __init__(self) -> None:
        pass

    def measure_loudness(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
    ) -> LoudnessMeasurement:
        """Measure ITU-R BS.1770-4 loudness, LRA, sample peak, and 4x true peak."""
        return measure_loudness(audio, sample_rate_hz)

    def match_import_gain(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        target_lufs: float = DEFAULT_MIXING_REFERENCE_LUFS,
    ) -> tuple[NDArray[np.float32], float, LoudnessMeasurement]:
        """Gain-match imported audio to the internal mixing reference (default -16 LUFS)."""
        return match_import_gain(audio, sample_rate_hz, target_lufs=target_lufs)

    def master_two_pass(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        config: MasteringConfig | None = None,
    ) -> tuple[NDArray[np.float32], MasteringReport]:
        """Run two-pass linear loudness normalization and true-peak limiting."""
        return master_two_pass(audio, sample_rate_hz, config=config)


__all__ = [
    "PyloudnormMasterer",
    "apply_true_peak_limiter",
    "compute_loudness_range_lu",
    "master_two_pass",
    "match_import_gain",
    "measure_loudness",
    "measure_true_peak_dbtp",
]
