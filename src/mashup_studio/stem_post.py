"""Mashup-specific stem post-processing under Licensing Track B (Permissive / LGPL).

Implements the three automated post-processing stages defined in ``docs/SPEC.md``:
1. **Phase-Exact Instrumental Subtraction**: polarity-inverts an extracted vocal stem
   (``-vocal_stem``) and sums it against the original ``source_mix`` so drum transients
   remain intact and ``instrumental + vocal_stem`` nulls against ``source_mix``. Also
   supports hybrid magnitude-with-subtraction-phase reconstruction via pure-NumPy STFT.
2. **Two-Stage Dry Lead Acapella Pipeline (Karaoke -> Dereverb)**: sequentially splits
   lead vs. backing chorus harmonies (Stage 1) and strips studio reverb tails (Stage 2),
   supporting real ``onnxruntime.InferenceSession`` checkpoints (with NumPy STFT/iSTFT
   outside the ONNX graph), injectable callables, and a deterministic Track-B DSP backend.
3. **10-Second Chunked Wiener Soft-Mask + RMS Bleed Gate**: processes arbitrary-length
   mono/stereo stems in memory-bounded ~10 s chunks with C1 Hann crossfading and carried
   gate ballistic state so chunk boundaries have zero clicks or seams.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from mashup_studio.contracts import (
    DEFAULT_SAMPLE_RATE_HZ,
    AudioProcessingError,
    ContractValidationError,
    ModelCheckpointRef,
)
from mashup_studio.mir_rhythm import (
    OnnxSessionHandle,
    create_onnx_inference_session,
    resample_audio,
)
from mashup_studio.model_manager import (
    BUILTIN_MODEL_CATALOG,
    TRACK_B_EXCLUDED_MODEL_FAMILIES,
    UVR_MANDATORY_CREDIT,
    validate_model_identifier,
)
from mashup_studio.model_manager import (
    validate_track_b_model as _mm_validate_track_b_model,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Specification Constants & Track-B Model Compliance Registry
# ---------------------------------------------------------------------------

DEFAULT_STFT_N_FFT: Final[int] = 2_048
DEFAULT_STFT_HOP_LENGTH: Final[int] = 512
DEFAULT_CHUNK_SECONDS: Final[float] = 10.0
DEFAULT_OVERLAP_SECONDS: Final[float] = 0.25
DEFAULT_ONNX_STAGE_CHUNK_FRAMES: Final[int] = 480_000
DEFAULT_NULL_MAX_ABS_TOLERANCE: Final[float] = 1e-5
DEFAULT_NULL_DEPTH_THRESHOLD_DB: Final[float] = -120.0

_EPS: Final[float] = 1e-12

# Single source of truth aliased from model_manager.BUILTIN_MODEL_CATALOG.
BLOCKED_NONCOMMERCIAL_MODEL_FAMILIES: Final[tuple[str, ...]] = TRACK_B_EXCLUDED_MODEL_FAMILIES

_BUILTIN_CHECKPOINTS_BY_ID: Final[dict[str, ModelCheckpointRef]] = {
    entry.model_id: entry.checkpoint for entry in BUILTIN_MODEL_CATALOG
}

UVR_MANDATORY_ATTRIBUTION: Final[str] = UVR_MANDATORY_CREDIT
UVR_MDXNET_KARA_2_CHECKPOINT: Final[ModelCheckpointRef] = _BUILTIN_CHECKPOINTS_BY_ID[
    "uvr-mdxnet-kara-2"
]
UVR_DEECHO_DEREVERB_CHECKPOINT: Final[ModelCheckpointRef] = _BUILTIN_CHECKPOINTS_BY_ID[
    "uvr-deecho-dereverb"
]


class SubtractionMode(StrEnum):
    """Phase-exact instrumental subtraction modes."""

    POLARITY_INVERTED = "polarity_inverted"
    MAGNITUDE_WITH_SUBTRACTION_PHASE = "magnitude_with_subtraction_phase"


class DryVocalStageBackend(StrEnum):
    """Execution backend resolved for a single stage in DryVocalPipeline."""

    ONNX = "onnx"
    CALLABLE = "callable"
    DSP = "dsp"


StageCallable = Callable[
    ["NDArray[np.float32]", int],
    "NDArray[np.float32] | tuple[NDArray[np.float32], NDArray[np.float32]]",
]


# ---------------------------------------------------------------------------
# Immutable Result & Configuration Payloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VocalNullMetrics:
    """Quantitative null-test verification metrics for vocal subtraction."""

    max_abs_error: float
    rms_error: float
    null_depth_db: float
    passes: bool

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_abs_error, bool)
            or not isinstance(self.max_abs_error, (int, float))
            or not math.isfinite(self.max_abs_error)
            or self.max_abs_error < 0.0
        ):
            raise ContractValidationError(
                f"max_abs_error must be a finite float >= 0, got {self.max_abs_error!r}."
            )
        if (
            isinstance(self.rms_error, bool)
            or not isinstance(self.rms_error, (int, float))
            or not math.isfinite(self.rms_error)
            or self.rms_error < 0.0
        ):
            raise ContractValidationError(
                f"rms_error must be a finite float >= 0, got {self.rms_error!r}."
            )
        if (
            isinstance(self.null_depth_db, bool)
            or not isinstance(self.null_depth_db, (int, float))
            or math.isnan(self.null_depth_db)
        ):
            raise ContractValidationError(
                f"null_depth_db must be a non-NaN float, got {self.null_depth_db!r}."
            )
        if not isinstance(self.passes, bool):
            raise ContractValidationError(f"passes must be bool, got {type(self.passes).__name__}.")


@dataclass(frozen=True, slots=True)
class StageExecutionInfo:
    """Immutable metadata describing execution of one DryVocalPipeline stage."""

    stage_name: str
    stage_order: int
    backend: DryVocalStageBackend
    model_id: str
    attribution: str | None = None
    active_providers: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DryVocalResult:
    """Immutable output of the two-stage Karaoke -> Dereverb dry lead vocal pipeline."""

    dry_lead_vocals: NDArray[np.float32]
    stage1_lead_vocals: NDArray[np.float32]
    backing_vocals: NDArray[np.float32]
    reverb_residual: NDArray[np.float32]
    sample_rate_hz: int
    stages: tuple[StageExecutionInfo, StageExecutionInfo]


@dataclass(frozen=True, slots=True)
class WienerBleedGateConfig:
    """Configuration for 10-second chunked Wiener soft-mask + RMS bleed gating."""

    chunk_seconds: float = DEFAULT_CHUNK_SECONDS
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS
    n_fft: int = DEFAULT_STFT_N_FFT
    hop_length: int = DEFAULT_STFT_HOP_LENGTH
    wiener_exponent: float = 2.0
    interference_scale: float = 1.0
    wiener_floor: float = 0.05
    noise_percentile: float = 15.0
    gate_enabled: bool = True
    threshold_db: float = -34.0
    knee_db: float = 6.0
    ratio: float = 6.0
    floor_db: float = -48.0
    rms_window_ms: float = 20.0
    attack_ms: float = 5.0
    hold_ms: float = 40.0
    release_ms: float = 120.0

    def __post_init__(self) -> None:
        _require_finite_positive_float(self.chunk_seconds, "chunk_seconds")
        _require_finite_non_negative_float(self.overlap_seconds, "overlap_seconds")
        if self.overlap_seconds >= 0.5 * self.chunk_seconds:
            raise ContractValidationError(
                f"overlap_seconds ({self.overlap_seconds}) must be < 0.5 * chunk_seconds "
                f"({0.5 * self.chunk_seconds})."
            )
        _validate_stft_params(self.n_fft, self.hop_length)
        _require_finite_range(self.wiener_exponent, "wiener_exponent", low=0.1, high=16.0)
        _require_finite_non_negative_float(self.interference_scale, "interference_scale")
        _require_finite_range(self.wiener_floor, "wiener_floor", low=0.0, high=1.0)
        _require_finite_range(self.noise_percentile, "noise_percentile", low=1.0, high=50.0)
        if not isinstance(self.gate_enabled, bool):
            raise ContractValidationError("gate_enabled must be a bool.")
        _require_finite_range(self.threshold_db, "threshold_db", low=-96.0, high=0.0)
        _require_finite_range(self.knee_db, "knee_db", low=0.0, high=48.0)
        _require_finite_range(self.ratio, "ratio", low=1.0, high=100.0)
        _require_finite_range(self.floor_db, "floor_db", low=-120.0, high=0.0)
        _require_finite_positive_float(self.rms_window_ms, "rms_window_ms")
        _require_finite_positive_float(self.attack_ms, "attack_ms")
        _require_finite_non_negative_float(self.hold_ms, "hold_ms")
        _require_finite_positive_float(self.release_ms, "release_ms")


# ---------------------------------------------------------------------------
# Validation & Track-B Compliance Helpers
# ---------------------------------------------------------------------------


def _require_finite_positive_float(value: float, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ContractValidationError(
            f"{field_name} must be a positive finite float, got {value!r}."
        )
    return float(value)


def _require_finite_non_negative_float(value: float, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ContractValidationError(
            f"{field_name} must be a non-negative finite float, got {value!r}."
        )
    return float(value)


def _require_finite_range(value: float, field_name: str, *, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractValidationError(f"{field_name} must be a finite float, got {value!r}.")
    fval = float(value)
    if not (low <= fval <= high):
        raise ContractValidationError(f"{field_name} must be in [{low}, {high}], got {fval}.")
    return fval


def _require_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractValidationError(f"{field_name} must be a positive integer, got {value!r}.")
    return value


def _validate_stft_params(n_fft: int, hop_length: int) -> None:
    _require_positive_int(n_fft, "n_fft")
    _require_positive_int(hop_length, "hop_length")
    if n_fft < 16 or (n_fft % 2) != 0:
        raise ContractValidationError(f"n_fft must be an even integer >= 16, got {n_fft}.")
    if hop_length > n_fft // 2:
        raise ContractValidationError(
            f"hop_length ({hop_length}) must be <= n_fft // 2 ({n_fft // 2}) for COLA overlap-add."
        )


def _validate_audio_array(
    audio: NDArray[np.float32],
    *,
    name: str = "audio",
) -> tuple[NDArray[np.float64], bool]:
    """Validate 1D or 2D (mono/stereo) finite floating-point audio, returning (2D f64, was_1d)."""
    arr = np.asarray(audio)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(
            f"{name} must be a floating-point audio array, got dtype {arr.dtype!r}."
        )
    if arr.ndim == 1:
        if arr.shape[0] <= 0:
            raise AudioProcessingError(f"{name} must contain at least one sample frame.")
        arr_2d = arr[:, np.newaxis]
        was_1d = True
    elif arr.ndim == 2:
        if arr.shape[0] <= 0:
            raise AudioProcessingError(f"{name} must contain at least one sample frame.")
        if arr.shape[1] not in (1, 2):
            raise AudioProcessingError(
                f"{name} must have 1 or 2 channels (mono or stereo), got {arr.shape[1]}."
            )
        arr_2d = arr
        was_1d = False
    else:
        raise AudioProcessingError(
            f"{name} must be 1D (frames,) or 2D (frames, channels), got {arr.ndim}D."
        )

    arr_f64 = np.ascontiguousarray(arr_2d, dtype=np.float64)
    if not np.all(np.isfinite(arr_f64)):
        raise AudioProcessingError(f"{name} contains NaN or infinite sample values.")
    return arr_f64, was_1d


def _restore_audio_shape(arr_2d: NDArray[np.float64], *, was_1d: bool) -> NDArray[np.float32]:
    out = arr_2d[:, 0] if was_1d else arr_2d
    return np.ascontiguousarray(out, dtype=np.float32)


def validate_track_b_model(
    model: ModelCheckpointRef | str,
    *,
    allow_gpl_external_data: bool = False,
    allow_unstated_verify: bool = False,
) -> None:
    """Enforce Licensing Track B on model IDs and ModelCheckpointRef metadata.

    Delegates directly to :mod:`mashup_studio.model_manager` as the single source of truth,
    rejecting non-commercial / research-only families (HTDemucs, madmom, becruily, Sucial,
    DeFormer, separator-split and version-suffixed variants) and unpermitted license tiers.
    """
    if isinstance(model, ModelCheckpointRef):
        model.assert_track_b_allowed()
        _mm_validate_track_b_model(
            model,
            allow_gpl_external_data=allow_gpl_external_data,
            allow_unstated_verify=allow_unstated_verify,
        )
        return
    if isinstance(model, str):
        if not model.strip():
            raise ContractValidationError("model_id must be a non-empty string.")
        validate_model_identifier(model)
        return
    raise ContractValidationError(
        f"model must be a ModelCheckpointRef or str, got {type(model).__name__}."
    )


def validate_track_b_model_path(model_path: Path | str) -> None:
    """Validate every non-root path component of ``model_path`` under Licensing Track B."""
    if not isinstance(model_path, (Path, str)) or not str(model_path).strip():
        raise ContractValidationError("model_path must be a non-empty Path or str.")
    path_obj = Path(model_path)
    anchor = path_obj.anchor
    for part in path_obj.parts:
        if not part or part == anchor:
            continue
        validate_model_identifier(part)


# ---------------------------------------------------------------------------
# Pure-NumPy Exact COLA STFT / iSTFT Engine
# ---------------------------------------------------------------------------


def _stft_2d(
    audio_2d: NDArray[np.float64],
    *,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
) -> NDArray[np.complex128]:
    """Compute root-Hann STFT of (frames, channels) -> (channels, n_freqs, n_time_frames)."""
    _validate_stft_params(n_fft, hop_length)
    num_frames, num_channels = audio_2d.shape
    pad_left = n_fft
    rem = (num_frames + n_fft) % hop_length
    pad_right = n_fft + ((hop_length - rem) % hop_length)

    if num_frames > 1 and max(pad_left, pad_right) < num_frames:
        padded = np.pad(audio_2d, ((pad_left, pad_right), (0, 0)), mode="reflect")
    else:
        padded = np.pad(audio_2d, ((pad_left, pad_right), (0, 0)), mode="constant")
    padded_len = int(padded.shape[0])
    n_stft_frames = 1 + (padded_len - n_fft) // hop_length

    hann = np.hanning(n_fft + 1)[:-1]
    window = np.sqrt(np.maximum(hann, 0.0))

    n_freqs = (n_fft // 2) + 1
    out = np.empty((num_channels, n_freqs, n_stft_frames), dtype=np.complex128)
    for ch in range(num_channels):
        chan = np.ascontiguousarray(padded[:, ch], dtype=np.float64)
        stride0 = chan.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            chan,
            shape=(n_stft_frames, n_fft),
            strides=(hop_length * stride0, stride0),
            writeable=False,
        )
        windowed = frames * window[np.newaxis, :]
        spec = np.fft.rfft(windowed, n=n_fft, axis=-1)
        out[ch] = spec.T
    return out


def _istft_2d(
    spec: NDArray[np.complex128],
    *,
    target_frames: int,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
) -> NDArray[np.float64]:
    """Invert root-Hann STFT (channels, n_freqs, n_time_frames) -> (target_frames, channels)."""
    _validate_stft_params(n_fft, hop_length)
    num_channels, _, n_stft_frames = spec.shape
    hann = np.hanning(n_fft + 1)[:-1]
    window = np.sqrt(np.maximum(hann, 0.0))
    window_sq = window * window

    padded_len = (n_stft_frames - 1) * hop_length + n_fft
    pad_left = n_fft

    norm = np.zeros(padded_len, dtype=np.float64)
    for idx in range(n_stft_frames):
        pos = idx * hop_length
        norm[pos : pos + n_fft] += window_sq

    safe_norm = np.where(norm > 1e-12, norm, 1.0)
    reconstructed = np.zeros((target_frames, num_channels), dtype=np.float64)

    for ch in range(num_channels):
        time_frames = np.fft.irfft(spec[ch].T, n=n_fft, axis=-1) * window[np.newaxis, :]
        acc = np.zeros(padded_len, dtype=np.float64)
        for idx in range(n_stft_frames):
            pos = idx * hop_length
            acc[pos : pos + n_fft] += time_frames[idx]
        acc /= safe_norm
        reconstructed[:, ch] = acc[pad_left : pad_left + target_frames]

    return reconstructed


# ---------------------------------------------------------------------------
# 1. Phase-Exact Instrumental Subtraction & Null Verification
# ---------------------------------------------------------------------------


def subtract_vocal_phase_exact(
    source_mix: NDArray[np.float32],
    vocal_stem: NDArray[np.float32],
    *,
    mode: SubtractionMode = SubtractionMode.POLARITY_INVERTED,
    direct_instrumental: NDArray[np.float32] | None = None,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
) -> NDArray[np.float32]:
    """Produce a phase-exact instrumental stem from ``source_mix`` and ``vocal_stem``.

    - ``SubtractionMode.POLARITY_INVERTED`` (default): polarity-inverts ``vocal_stem``
      (``-vocal_stem``) and sums against ``source_mix`` (``source_mix + (-vocal_stem)``),
      preserving master kick/snare transients and guaranteeing ``instrumental + vocal_stem``
      nulls against ``source_mix``.
    - ``SubtractionMode.MAGNITUDE_WITH_SUBTRACTION_PHASE``: combines the STFT magnitude
      of ``direct_instrumental`` with the complex phase of ``source_mix + (-vocal_stem)``
      using pure-NumPy STFT/iSTFT.
    """
    if not isinstance(mode, SubtractionMode):
        raise ContractValidationError(f"mode must be a SubtractionMode, got {mode!r}.")

    src_2d, src_1d = _validate_audio_array(source_mix, name="source_mix")
    voc_2d, voc_1d = _validate_audio_array(vocal_stem, name="vocal_stem")
    if src_1d != voc_1d or src_2d.shape != voc_2d.shape:
        raise AudioProcessingError(
            f"source_mix shape {np.asarray(source_mix).shape} does not match "
            f"vocal_stem shape {np.asarray(vocal_stem).shape}."
        )

    # Explicit polarity inversion followed by unity-gain summation.
    inverted_vocal = -voc_2d
    subtracted_2d = src_2d + inverted_vocal

    if mode is SubtractionMode.POLARITY_INVERTED:
        if direct_instrumental is not None:
            dir_2d, dir_1d = _validate_audio_array(direct_instrumental, name="direct_instrumental")
            if dir_1d != src_1d or dir_2d.shape != src_2d.shape:
                raise AudioProcessingError(
                    f"direct_instrumental shape {np.asarray(direct_instrumental).shape} "
                    f"does not match source_mix shape {np.asarray(source_mix).shape}."
                )
        return _restore_audio_shape(subtracted_2d, was_1d=src_1d)

    # Hybrid mode: neural direct instrumental magnitude + subtraction phase
    if direct_instrumental is None:
        raise AudioProcessingError(
            "direct_instrumental is required when mode is MAGNITUDE_WITH_SUBTRACTION_PHASE."
        )
    dir_2d, dir_1d = _validate_audio_array(direct_instrumental, name="direct_instrumental")
    if dir_1d != src_1d or dir_2d.shape != src_2d.shape:
        raise AudioProcessingError(
            f"direct_instrumental shape {np.asarray(direct_instrumental).shape} does not match "
            f"source_mix shape {np.asarray(source_mix).shape}."
        )

    z_sub = _stft_2d(subtracted_2d, n_fft=n_fft, hop_length=hop_length)
    z_dir = _stft_2d(dir_2d, n_fft=n_fft, hop_length=hop_length)

    sub_mag = np.abs(z_sub)
    dir_mag = np.abs(z_dir)
    sub_phase_unit = np.where(sub_mag > _EPS, z_sub / np.maximum(sub_mag, _EPS), 0.0 + 0.0j)
    dir_phase_unit = np.where(dir_mag > _EPS, z_dir / np.maximum(dir_mag, _EPS), 1.0 + 0.0j)
    phase_unit = np.where(sub_mag > _EPS, sub_phase_unit, dir_phase_unit)

    hybrid_spec = dir_mag * phase_unit
    hybrid_2d = _istft_2d(
        hybrid_spec,
        target_frames=int(src_2d.shape[0]),
        n_fft=n_fft,
        hop_length=hop_length,
    )
    return _restore_audio_shape(hybrid_2d, was_1d=src_1d)


def verify_vocal_subtraction_null(
    source_mix: NDArray[np.float32],
    vocal_stem: NDArray[np.float32],
    instrumental_stem: NDArray[np.float32],
    *,
    max_abs_tolerance: float = DEFAULT_NULL_MAX_ABS_TOLERANCE,
    null_depth_threshold_db: float = DEFAULT_NULL_DEPTH_THRESHOLD_DB,
) -> VocalNullMetrics:
    """Verify that ``instrumental_stem + vocal_stem`` nulls against ``source_mix``."""
    tol = _require_finite_non_negative_float(max_abs_tolerance, "max_abs_tolerance")
    if (
        isinstance(null_depth_threshold_db, bool)
        or not isinstance(null_depth_threshold_db, (int, float))
        or not math.isfinite(null_depth_threshold_db)
    ):
        raise ContractValidationError(
            f"null_depth_threshold_db must be finite, got {null_depth_threshold_db!r}."
        )

    src_2d, src_1d = _validate_audio_array(source_mix, name="source_mix")
    voc_2d, voc_1d = _validate_audio_array(vocal_stem, name="vocal_stem")
    inst_2d, inst_1d = _validate_audio_array(instrumental_stem, name="instrumental_stem")

    if src_1d != voc_1d or src_2d.shape != voc_2d.shape:
        raise AudioProcessingError(
            f"vocal_stem shape {np.asarray(vocal_stem).shape} does not match "
            f"source_mix shape {np.asarray(source_mix).shape}."
        )
    if src_1d != inst_1d or src_2d.shape != inst_2d.shape:
        raise AudioProcessingError(
            f"instrumental_stem shape {np.asarray(instrumental_stem).shape} does not match "
            f"source_mix shape {np.asarray(source_mix).shape}."
        )

    reconstructed = inst_2d + voc_2d
    residual = reconstructed - src_2d

    max_abs_error = float(np.max(np.abs(residual)))
    rms_error = float(math.sqrt(float(np.mean(residual * residual))))
    source_rms = float(math.sqrt(float(np.mean(src_2d * src_2d))))

    if rms_error == 0.0:
        null_depth_db = -math.inf
    elif source_rms == 0.0:
        null_depth_db = math.inf
    else:
        null_depth_db = 20.0 * math.log10(rms_error / source_rms)

    passes = (max_abs_error <= tol) and (null_depth_db <= float(null_depth_threshold_db))
    return VocalNullMetrics(
        max_abs_error=max_abs_error,
        rms_error=rms_error,
        null_depth_db=null_depth_db,
        passes=passes,
    )


# ---------------------------------------------------------------------------
# 2. Two-Stage Dry Lead Acapella Pipeline (Karaoke -> Dereverb)
# ---------------------------------------------------------------------------


def _smooth_2d_separable(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply a light 3-tap symmetric smoothing in frequency and time to suppress musical noise."""
    out = arr
    if out.shape[0] >= 3:
        out = 0.20 * np.roll(out, 1, axis=0) + 0.60 * out + 0.20 * np.roll(out, -1, axis=0)
        out[0, :] = arr[0, :]
        out[-1, :] = arr[-1, :]
    if out.shape[1] >= 3:
        smoothed = 0.20 * np.roll(out, 1, axis=1) + 0.60 * out + 0.20 * np.roll(out, -1, axis=1)
        smoothed[:, 0] = out[:, 0]
        smoothed[:, -1] = out[:, -1]
        out = smoothed
    return out


def _dsp_karaoke_stage(
    vocal_2d: NDArray[np.float64],
    *,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
    side_suppression: float = 2.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Stage-1 Track-B DSP Karaoke split: extract center lead vocals from backing harmonies."""
    num_frames, num_channels = vocal_2d.shape
    spec = _stft_2d(vocal_2d, n_fft=n_fft, hop_length=hop_length)

    if num_channels == 2:
        mid = 0.5 * (spec[0] + spec[1])
        side = 0.5 * (spec[0] - spec[1])
        mid_power = np.real(mid * np.conj(mid))
        side_power = np.real(side * np.conj(side))

        # Wiener center-coherence mask: center lead has |S| ~= 0 -> gain ~= 1.0,
        # while panned or stereo-widened backing vocals have strong |S|^2 -> gain -> 0.
        raw_gain = np.maximum(mid_power - (side_suppression * side_power), 0.0) / (
            mid_power + (side_suppression * side_power) + _EPS
        )
        center_gain = np.clip(_smooth_2d_separable(raw_gain), 0.0, 1.0)
        lead_mid = mid * center_gain
        lead_spec = np.stack([lead_mid, lead_mid], axis=0)
    else:
        # Mono fallback: foreground harmonic prominence relative to local spectral median floor.
        mag = np.abs(spec[0])
        mag_sq = mag * mag
        # Estimate softer backing-harmony background across local frequency neighborhood.
        pad_f = 4
        padded = np.pad(mag_sq, ((pad_f, pad_f), (0, 0)), mode="edge")
        local_bg = np.median(
            np.stack([padded[i : i + mag_sq.shape[0], :] for i in range(2 * pad_f + 1)], axis=0),
            axis=0,
        )
        fg_gain = np.maximum(mag_sq - (0.75 * local_bg), 0.0) / (mag_sq + (0.75 * local_bg) + _EPS)
        fg_gain = np.clip(_smooth_2d_separable(fg_gain), 0.0, 1.0)
        lead_spec = (spec[0] * fg_gain)[np.newaxis, :, :]

    lead_2d = _istft_2d(lead_spec, target_frames=num_frames, n_fft=n_fft, hop_length=hop_length)
    backing_2d = vocal_2d - lead_2d
    return lead_2d, backing_2d


def _dsp_dereverb_stage(
    lead_2d: NDArray[np.float64],
    sample_rate_hz: int,
    *,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
    early_delay_ms: float = 35.0,
    reverb_decay_ms: float = 340.0,
    tail_ratio_threshold: float = 0.68,
    suppression_exponent: float = 2.0,
    gain_floor: float = 0.03,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Stage-2 Track-B DSP Dereverb: attenuate late room wash and reverb decay tails."""
    num_frames, _num_channels = lead_2d.shape
    spec = _stft_2d(lead_2d, n_fft=n_fft, hop_length=hop_length)
    _, n_freqs, n_time = spec.shape

    hop_ms = (hop_length / float(sample_rate_hz)) * 1_000.0
    delay_frames = max(1, round(early_delay_ms / max(hop_ms, 1e-6)))
    decay_gamma = math.exp(-hop_ms / max(reverb_decay_ms, 1.0))

    # Joint stereo power keeps channel phase and stereo image coherent.
    power = np.mean(np.real(spec * np.conj(spec)), axis=0)  # (n_freqs, n_time)

    # Smooth power lightly across ~50 ms so steady vocal vibrato/beating does not inflate
    # the historical peak envelope and cause over-attenuation during active syllables.
    if n_time >= 5:
        kernel = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
        padded_p = np.pad(power, ((0, 0), (2, 2)), mode="edge")
        smooth_power = (
            kernel[0] * padded_p[:, :-4]
            + kernel[1] * padded_p[:, 1:-3]
            + kernel[2] * padded_p[:, 2:-2]
            + kernel[3] * padded_p[:, 3:-1]
            + kernel[4] * padded_p[:, 4:]
        )
    else:
        smooth_power = power

    # Track exponentially decaying past direct-energy envelope delayed past early reflections.
    hist_env = np.zeros((n_freqs, n_time), dtype=np.float64)
    prev = np.zeros(n_freqs, dtype=np.float64)
    for t_idx in range(n_time):
        decayed = decay_gamma * prev
        if t_idx >= delay_frames:
            delayed_p = smooth_power[:, t_idx - delay_frames]
            prev = np.maximum(decayed, delayed_p)
        else:
            prev = decayed
        hist_env[:, t_idx] = prev

    # Blend a light broadband delayed envelope to catch diffuse high-frequency room wash.
    broadband_env = np.mean(hist_env, axis=0, keepdims=True)
    effective_env = (0.90 * hist_env) + (0.10 * broadband_env)

    # Direct syllables stay near or above effective_env (ratio >= threshold -> gain 1.0);
    # decaying reverb tails sit significantly below effective_env and are smoothly attenuated.
    ratio = smooth_power / (effective_env + _EPS)
    norm_ratio = np.clip(ratio / tail_ratio_threshold, 0.0, 1.0)
    tail_gain = np.where(
        effective_env <= _EPS,
        1.0,
        np.where(
            ratio >= tail_ratio_threshold,
            1.0,
            np.maximum(gain_floor, np.power(norm_ratio, suppression_exponent)),
        ),
    )
    smoothed_gain = np.clip(_smooth_2d_separable(tail_gain), gain_floor, 1.0)

    dry_spec = spec * smoothed_gain[np.newaxis, :, :]
    dry_2d = _istft_2d(dry_spec, target_frames=num_frames, n_fft=n_fft, hop_length=hop_length)
    reverb_residual = lead_2d - dry_2d
    return dry_2d, reverb_residual


def _resolve_static_stft_spec(
    input_shape: tuple[object, ...],
    *,
    n_fft: int,
    hop_length: int,
) -> tuple[int, int, int | None, int | None]:
    """Derive effective ``(n_fft, hop_length, dim_f, dim_t)`` for a 4D ONNX STFT model."""
    raw_f = input_shape[2]
    raw_t = input_shape[3]
    dim_f = (
        int(raw_f) if isinstance(raw_f, int) and not isinstance(raw_f, bool) and raw_f > 0 else None
    )
    dim_t = (
        int(raw_t) if isinstance(raw_t, int) and not isinstance(raw_t, bool) and raw_t > 0 else None
    )
    eff_n_fft = n_fft
    eff_hop = hop_length
    if dim_f is not None:
        full_cfg_bins = (n_fft // 2) + 1
        if dim_f > full_cfg_bins:
            if dim_f == 2048:
                eff_n_fft = 6144
                eff_hop = 1024 if hop_length == DEFAULT_STFT_HOP_LENGTH else hop_length
            elif dim_f == 3072:
                eff_n_fft = 7680
                eff_hop = 1024 if hop_length == DEFAULT_STFT_HOP_LENGTH else hop_length
            else:
                eff_n_fft = max(n_fft, 2 * dim_f)
                if eff_n_fft % 2 != 0:
                    eff_n_fft += 1
                eff_hop = (
                    1024
                    if (dim_f >= 2048 and hop_length == DEFAULT_STFT_HOP_LENGTH)
                    else hop_length
                )
        eff_hop = min(eff_hop, eff_n_fft // 2)
    return (eff_n_fft, eff_hop, dim_f, dim_t)


def _centered_hann_stft_2d(
    audio_2d: NDArray[np.float64],
    *,
    n_fft: int,
    hop_length: int,
) -> NDArray[np.complex128]:
    """Centered periodic-Hann STFT matching MDX-Net ``(C, n_fft//2+1, 1 + ceil(N/hop))`` layout."""
    num_frames, num_channels = audio_2d.shape
    pad_left = n_fft // 2
    n_stft_frames = 1 + math.ceil(num_frames / hop_length)
    pad_right = ((n_stft_frames - 1) * hop_length + n_fft) - (pad_left + num_frames)
    if num_frames > max(pad_left, pad_right):
        padded = np.pad(audio_2d, ((pad_left, pad_right), (0, 0)), mode="reflect")
    else:
        padded = np.pad(audio_2d, ((pad_left, pad_right), (0, 0)), mode="constant")
    window = np.hanning(n_fft + 1)[:-1]
    n_freqs = (n_fft // 2) + 1
    out = np.empty((num_channels, n_freqs, n_stft_frames), dtype=np.complex128)
    for ch in range(num_channels):
        chan = np.ascontiguousarray(padded[:, ch], dtype=np.float64)
        stride0 = chan.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            chan,
            shape=(n_stft_frames, n_fft),
            strides=(hop_length * stride0, stride0),
            writeable=False,
        )
        out[ch] = np.fft.rfft(frames * window[np.newaxis, :], n=n_fft, axis=-1).T
    return out


def _centered_hann_istft_2d(
    spec: NDArray[np.complex128],
    *,
    target_frames: int,
    n_fft: int,
    hop_length: int,
) -> NDArray[np.float64]:
    """Inverse centered periodic-Hann STFT returning ``(target_frames, channels)``."""
    num_channels, _, n_stft_frames = spec.shape
    window = np.hanning(n_fft + 1)[:-1]
    window_sq = window * window
    out_len = n_fft + (n_stft_frames - 1) * hop_length
    norm = np.zeros(out_len, dtype=np.float64)
    for idx in range(n_stft_frames):
        pos = idx * hop_length
        norm[pos : pos + n_fft] += window_sq
    valid = norm > 1e-12
    pad = n_fft // 2
    reconstructed = np.zeros((target_frames, num_channels), dtype=np.float64)
    for ch in range(num_channels):
        time_frames = np.fft.irfft(spec[ch].T, n=n_fft, axis=-1) * window[np.newaxis, :]
        acc = np.zeros(out_len, dtype=np.float64)
        for idx in range(n_stft_frames):
            pos = idx * hop_length
            acc[pos : pos + n_fft] += time_frames[idx]
        acc[valid] /= norm[valid]
        end = pad + target_frames
        if end <= out_len:
            reconstructed[:, ch] = acc[pad:end]
        else:
            avail = max(0, out_len - pad)
            if avail > 0:
                reconstructed[:avail, ch] = acc[pad : pad + avail]
    return reconstructed


def _pad_or_trim_stage_spec(
    out_spec: NDArray[np.complex128],
    *,
    full_freq_bins: int,
    orig_time_frames: int,
) -> NDArray[np.complex128]:
    """Restore upper frequency bins (zero-padding) and original time-frame count."""
    spec = out_spec
    if spec.shape[1] < full_freq_bins:
        padded_f = np.zeros((spec.shape[0], full_freq_bins, spec.shape[2]), dtype=np.complex128)
        padded_f[:, : spec.shape[1], :] = spec
        spec = padded_f
    elif spec.shape[1] > full_freq_bins:
        spec = spec[:, :full_freq_bins, :]

    if spec.shape[2] > orig_time_frames:
        spec = spec[:, :, :orig_time_frames]
    elif spec.shape[2] < orig_time_frames:
        padded_t = np.zeros((spec.shape[0], full_freq_bins, orig_time_frames), dtype=np.complex128)
        padded_t[:, :, : spec.shape[2]] = spec
        spec = padded_t
    return spec


def _run_static_onnx_stft_post_stage(
    handle: OnnxSessionHandle,
    work_2d: NDArray[np.float64],
    *,
    stage_name: str,
    input_name: str,
    is_complex_stacked: bool,
    n_fft: int,
    hop_length: int,
    dim_f: int | None,
    dim_t: int | None,
    max_chunk_frames: int = DEFAULT_ONNX_STAGE_CHUNK_FRAMES,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Run static-shape 4D MDX-Net ONNX post-stage with Hann overlap-add chunking."""
    session = handle.session
    num_frames, num_channels = work_2d.shape
    seg_frames = (
        max(1, (dim_t - 1) * hop_length)
        if (dim_t is not None and dim_t > 1)
        else (
            max(1, hop_length // 2)
            if dim_t == 1
            else min(num_frames, max(1, int(max_chunk_frames)))
        )
    )
    hop_seg = max(1, seg_frames // 2)
    if num_frames <= seg_frames:
        starts = [0]
    else:
        starts = list(range(0, num_frames - seg_frames + 1, hop_seg))
        if starts[-1] + seg_frames < num_frames:
            starts.append(num_frames - seg_frames)

    idx_arr = np.arange(seg_frames, dtype=np.float64)
    win_1d = 0.5 * (1.0 - np.cos(2.0 * math.pi * (idx_arr + 0.5) / float(seg_frames)))
    win_2d = win_1d[:, np.newaxis]

    target_acc = np.zeros((num_frames, num_channels), dtype=np.float64)
    resid_acc: NDArray[np.float64] | None = None
    weight_acc = np.zeros(num_frames, dtype=np.float64)

    for start in starts:
        valid_len = min(seg_frames, num_frames - start)
        if valid_len == seg_frames:
            seg = work_2d[start : start + seg_frames]
        else:
            seg = np.zeros((seg_frames, num_channels), dtype=np.float64)
            seg[:valid_len] = work_2d[start : start + valid_len]

        spec = _centered_hann_stft_2d(seg, n_fft=n_fft, hop_length=hop_length)
        full_freq_bins = int(spec.shape[1])
        orig_time_frames = int(spec.shape[2])

        spec_in = spec
        if dim_f is not None:
            if full_freq_bins >= dim_f:
                spec_in = spec_in[:, :dim_f, :]
            else:
                padded_f = np.zeros((num_channels, dim_f, spec_in.shape[2]), dtype=np.complex128)
                padded_f[:, :full_freq_bins, :] = spec_in
                spec_in = padded_f
        if dim_t is not None and spec_in.shape[2] != dim_t:
            if spec_in.shape[2] > dim_t:
                spec_in = spec_in[:, :, :dim_t]
            else:
                padded_t = np.zeros((num_channels, spec_in.shape[1], dim_t), dtype=np.complex128)
                padded_t[:, :, : spec_in.shape[2]] = spec_in
                spec_in = padded_t

        if is_complex_stacked:
            parts: list[NDArray[np.float32]] = []
            for ch in range(num_channels):
                parts.append(np.real(spec_in[ch]).astype(np.float32))
                parts.append(np.imag(spec_in[ch]).astype(np.float32))
            feed = np.ascontiguousarray(
                np.stack(parts, axis=0)[np.newaxis, :, :, :], dtype=np.float32
            )
        else:
            feed = np.ascontiguousarray(
                np.abs(spec_in).astype(np.float32)[np.newaxis, :, :, :], dtype=np.float32
            )

        try:
            raw_outputs = session.run(None, {input_name: feed})
        except Exception as err:
            raise AudioProcessingError(
                f"ONNX {stage_name} spectrogram inference failed: {err}"
            ) from err
        if not raw_outputs:
            raise AudioProcessingError(f"ONNX {stage_name} model returned zero outputs.")

        target_tensor = np.asarray(raw_outputs[0], dtype=np.float64)
        if target_tensor.ndim != 4 or target_tensor.shape[0] != 1:
            raise AudioProcessingError(
                f"ONNX {stage_name} output must have shape (1, C, F, T), got {target_tensor.shape}."
            )
        target_spec = _reconstruct_stage_spec_from_tensor(
            target_tensor[0],
            source_spec=spec_in,
            is_complex_stacked=is_complex_stacked,
            stage_name=stage_name,
        )
        target_spec = _pad_or_trim_stage_spec(
            target_spec, full_freq_bins=full_freq_bins, orig_time_frames=orig_time_frames
        )
        target_seg = _centered_hann_istft_2d(
            target_spec, target_frames=seg_frames, n_fft=n_fft, hop_length=hop_length
        )

        w1 = win_1d[:valid_len]
        w2 = win_2d[:valid_len]
        weight_acc[start : start + valid_len] += w1
        target_acc[start : start + valid_len] += target_seg[:valid_len] * w2

        if len(raw_outputs) >= 2:
            resid_tensor = np.asarray(raw_outputs[1], dtype=np.float64)
            if resid_tensor.ndim != 4 or resid_tensor.shape[0] != 1:
                raise AudioProcessingError(
                    f"ONNX {stage_name} residual output must have shape (1, C, F, T), "
                    f"got {resid_tensor.shape}."
                )
            resid_spec = _reconstruct_stage_spec_from_tensor(
                resid_tensor[0],
                source_spec=spec_in,
                is_complex_stacked=is_complex_stacked,
                stage_name=stage_name,
            )
            resid_spec = _pad_or_trim_stage_spec(
                resid_spec, full_freq_bins=full_freq_bins, orig_time_frames=orig_time_frames
            )
            resid_seg = _centered_hann_istft_2d(
                resid_spec, target_frames=seg_frames, n_fft=n_fft, hop_length=hop_length
            )
            if resid_acc is None:
                resid_acc = np.zeros((num_frames, num_channels), dtype=np.float64)
            resid_acc[start : start + valid_len] += resid_seg[:valid_len] * w2

    inv_w = (1.0 / np.maximum(weight_acc, 1e-12))[:, np.newaxis]
    target_2d = target_acc * inv_w
    residual_2d = (resid_acc * inv_w) if resid_acc is not None else None
    return target_2d, residual_2d


def _run_dynamic_onnx_stft_chunk(
    handle: OnnxSessionHandle,
    seg_2d: NDArray[np.float64],
    *,
    stage_name: str,
    input_name: str,
    is_complex_stacked: bool,
    n_fft: int,
    hop_length: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    session = handle.session
    seg_frames, work_channels = seg_2d.shape
    spec = _stft_2d(seg_2d, n_fft=n_fft, hop_length=hop_length)

    if is_complex_stacked:
        parts: list[NDArray[np.float32]] = []
        for ch in range(work_channels):
            parts.append(np.real(spec[ch]).astype(np.float32))
            parts.append(np.imag(spec[ch]).astype(np.float32))
        stacked = np.stack(parts, axis=0)[np.newaxis, :, :, :]
        feed = np.ascontiguousarray(stacked, dtype=np.float32)
    else:
        mag = np.abs(spec).astype(np.float32)
        feed = np.ascontiguousarray(mag[np.newaxis, :, :, :], dtype=np.float32)

    try:
        raw_outputs = session.run(None, {input_name: feed})
    except Exception as err:
        raise AudioProcessingError(
            f"ONNX {stage_name} spectrogram inference failed: {err}"
        ) from err

    if not raw_outputs:
        raise AudioProcessingError(f"ONNX {stage_name} model returned zero outputs.")

    target_tensor = np.asarray(raw_outputs[0], dtype=np.float64)
    if target_tensor.ndim != 4 or target_tensor.shape[0] != 1:
        raise AudioProcessingError(
            f"ONNX {stage_name} output must have shape (1, C, F, T), got {target_tensor.shape}."
        )
    target_spec = _reconstruct_stage_spec_from_tensor(
        target_tensor[0],
        source_spec=spec,
        is_complex_stacked=is_complex_stacked,
        stage_name=stage_name,
    )
    target_seg = _istft_2d(
        target_spec, target_frames=seg_frames, n_fft=n_fft, hop_length=hop_length
    )

    resid_seg: NDArray[np.float64] | None = None
    if len(raw_outputs) >= 2:
        resid_tensor = np.asarray(raw_outputs[1], dtype=np.float64)
        if resid_tensor.ndim != 4 or resid_tensor.shape[0] != 1:
            raise AudioProcessingError(
                f"ONNX {stage_name} residual output must have shape (1, C, F, T), "
                f"got {resid_tensor.shape}."
            )
        resid_spec = _reconstruct_stage_spec_from_tensor(
            resid_tensor[0],
            source_spec=spec,
            is_complex_stacked=is_complex_stacked,
            stage_name=stage_name,
        )
        resid_seg = _istft_2d(
            resid_spec, target_frames=seg_frames, n_fft=n_fft, hop_length=hop_length
        )

    return target_seg, resid_seg


def _run_waveform_onnx_chunk(
    handle: OnnxSessionHandle,
    seg_2d: NDArray[np.float64],
    *,
    stage_name: str,
    input_name: str,
    channels_first: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    session = handle.session
    seg_frames, work_channels = seg_2d.shape
    if channels_first:
        feed = np.ascontiguousarray(seg_2d.T[np.newaxis, :, :], dtype=np.float32)
    else:
        feed = np.ascontiguousarray(seg_2d[np.newaxis, :, :], dtype=np.float32)

    try:
        raw_outputs = session.run(None, {input_name: feed})
    except Exception as err:
        raise AudioProcessingError(f"ONNX {stage_name} waveform inference failed: {err}") from err

    if not raw_outputs:
        raise AudioProcessingError(f"ONNX {stage_name} model returned zero outputs.")

    target_seg = _parse_waveform_tensor(
        raw_outputs[0],
        num_frames=seg_frames,
        num_channels=work_channels,
        channels_first=channels_first,
        stage_name=stage_name,
    )
    resid_seg: NDArray[np.float64] | None = None
    if len(raw_outputs) >= 2:
        resid_seg = _parse_waveform_tensor(
            raw_outputs[1],
            num_frames=seg_frames,
            num_channels=work_channels,
            channels_first=channels_first,
            stage_name=stage_name,
        )
    return target_seg, resid_seg


def _ola_chunked_stage_runner(
    work_2d: NDArray[np.float64],
    *,
    seg_frames: int,
    pad_to_seg: bool,
    run_chunk: Callable[
        [NDArray[np.float64]],
        tuple[NDArray[np.float64], NDArray[np.float64] | None],
    ],
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Run bounded-memory Hann overlap-add chunking over ``work_2d``."""
    num_frames, work_channels = work_2d.shape
    if num_frames <= seg_frames and not pad_to_seg:
        return run_chunk(work_2d)

    hop_seg = max(1, seg_frames // 2)
    if num_frames <= seg_frames:
        starts = [0]
    else:
        starts = list(range(0, num_frames - seg_frames + 1, hop_seg))
        if starts[-1] + seg_frames < num_frames:
            starts.append(num_frames - seg_frames)

    idx_arr = np.arange(seg_frames, dtype=np.float64)
    win_1d = 0.5 * (1.0 - np.cos(2.0 * math.pi * (idx_arr + 0.5) / float(seg_frames)))
    win_2d = win_1d[:, np.newaxis]

    target_acc = np.zeros((num_frames, work_channels), dtype=np.float64)
    resid_acc: NDArray[np.float64] | None = None
    weight_acc = np.zeros(num_frames, dtype=np.float64)

    for start in starts:
        valid_len = min(seg_frames, num_frames - start)
        if valid_len == seg_frames:
            seg = work_2d[start : start + seg_frames]
        elif pad_to_seg:
            seg = np.zeros((seg_frames, work_channels), dtype=np.float64)
            seg[:valid_len] = work_2d[start : start + valid_len]
        else:
            seg = work_2d[start : start + valid_len]

        target_seg, resid_seg = run_chunk(seg)
        w1 = win_1d[:valid_len]
        w2 = win_2d[:valid_len]
        weight_acc[start : start + valid_len] += w1
        target_acc[start : start + valid_len] += target_seg[:valid_len] * w2
        if resid_seg is not None:
            if resid_acc is None:
                resid_acc = np.zeros((num_frames, work_channels), dtype=np.float64)
            resid_acc[start : start + valid_len] += resid_seg[:valid_len] * w2

    inv_w = (1.0 / np.maximum(weight_acc, 1e-12))[:, np.newaxis]
    return target_acc * inv_w, (resid_acc * inv_w if resid_acc is not None else None)


def _resample_stage_back(
    arr_2d: NDArray[np.float64],
    *,
    model_sample_rate_hz: int,
    sample_rate_hz: int,
    orig_frames: int,
) -> NDArray[np.float64]:
    back = resample_audio(
        np.ascontiguousarray(arr_2d, dtype=np.float32),
        model_sample_rate_hz,
        sample_rate_hz,
    ).astype(np.float64)
    if back.shape[0] > orig_frames:
        return back[:orig_frames]
    if back.shape[0] < orig_frames:
        pad_n = orig_frames - int(back.shape[0])
        return np.pad(back, ((0, pad_n), (0, 0)), mode="constant")
    return back


def _run_onnx_post_stage(
    handle: OnnxSessionHandle,
    audio_2d: NDArray[np.float64],
    *,
    stage_name: str,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    model_sample_rate_hz: int | None = None,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
    compensate: float = 1.0,
    invert_primary_output: bool = False,
    max_chunk_frames: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Execute an ONNX Runtime post-processing stage with NumPy STFT/iSTFT outside the graph."""
    orig_frames = int(audio_2d.shape[0])
    needs_resample = (
        model_sample_rate_hz is not None
        and model_sample_rate_hz > 0
        and model_sample_rate_hz != sample_rate_hz
    )
    if needs_resample:
        assert model_sample_rate_hz is not None
        resampled = resample_audio(
            np.ascontiguousarray(audio_2d, dtype=np.float32),
            sample_rate_hz,
            model_sample_rate_hz,
        )
        proc_in = np.ascontiguousarray(resampled, dtype=np.float64)
    else:
        proc_in = audio_2d

    target_2d, residual_2d, has_explicit_residual = _run_onnx_post_stage_native(
        handle,
        proc_in,
        stage_name=stage_name,
        n_fft=n_fft,
        hop_length=hop_length,
        max_chunk_frames=max_chunk_frames,
    )

    if abs(compensate - 1.0) > 1e-9:
        comp = float(compensate)
        target_2d = target_2d * comp
        residual_2d = (residual_2d * comp) if has_explicit_residual else (proc_in - target_2d)

    if needs_resample:
        assert model_sample_rate_hz is not None
        target_2d = _resample_stage_back(
            target_2d,
            model_sample_rate_hz=model_sample_rate_hz,
            sample_rate_hz=sample_rate_hz,
            orig_frames=orig_frames,
        )
        if has_explicit_residual:
            residual_2d = _resample_stage_back(
                residual_2d,
                model_sample_rate_hz=model_sample_rate_hz,
                sample_rate_hz=sample_rate_hz,
                orig_frames=orig_frames,
            )
        else:
            residual_2d = audio_2d - target_2d

    if invert_primary_output:
        # E.g. UVR_MDXNET_KARA_2.onnx outputs the karaoke/backing stem as its primary tensor;
        # lead vocal is recovered as mix - backing so lead + backing == vocal_mix.
        return residual_2d, target_2d
    return target_2d, residual_2d


def _run_onnx_post_stage_native(
    handle: OnnxSessionHandle,
    audio_2d: NDArray[np.float64],
    *,
    stage_name: str,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
    max_chunk_frames: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    """Execute an ONNX Runtime post-processing stage at the model's native sample rate."""
    session = handle.session
    inputs = session.get_inputs()
    if not inputs:
        raise AudioProcessingError(f"ONNX {stage_name} model declares no input tensors.")

    input_meta = inputs[0]
    input_shape = tuple(input_meta.shape)
    _num_frames, num_channels = audio_2d.shape
    resolved_max_chunk = (
        DEFAULT_ONNX_STAGE_CHUNK_FRAMES if max_chunk_frames is None else int(max_chunk_frames)
    )
    chunk_limit = max(n_fft * 2, resolved_max_chunk)

    if len(input_shape) == 4:
        expected_ch = input_shape[1]
        promoted_mono = (
            num_channels == 1
            and isinstance(expected_ch, int)
            and not isinstance(expected_ch, bool)
            and expected_ch in (2, 4)
        )
        work_2d = np.repeat(audio_2d, 2, axis=1) if promoted_mono else audio_2d
        work_channels = int(work_2d.shape[1])
        is_complex_stacked = (
            isinstance(expected_ch, int)
            and not isinstance(expected_ch, bool)
            and expected_ch == (2 * work_channels)
        )
        eff_n_fft, eff_hop, dim_f, dim_t = _resolve_static_stft_spec(
            input_shape, n_fft=n_fft, hop_length=hop_length
        )

        if dim_f is not None or dim_t is not None:
            target_work, resid_work = _run_static_onnx_stft_post_stage(
                handle,
                work_2d,
                stage_name=stage_name,
                input_name=input_meta.name,
                is_complex_stacked=is_complex_stacked,
                n_fft=eff_n_fft,
                hop_length=eff_hop,
                dim_f=dim_f,
                dim_t=dim_t,
                max_chunk_frames=chunk_limit,
            )
            has_explicit_residual = resid_work is not None
            if promoted_mono:
                target_2d = np.mean(target_work, axis=1, keepdims=True)
                residual_2d = (
                    np.mean(resid_work, axis=1, keepdims=True)
                    if resid_work is not None
                    else (audio_2d - target_2d)
                )
            else:
                target_2d = target_work
                residual_2d = resid_work if resid_work is not None else (audio_2d - target_2d)
            return target_2d, residual_2d, has_explicit_residual

        # Dynamic spectrogram model: run pure-NumPy STFT outside ONNX Runtime with bounded chunking.
        target_work, resid_work = _ola_chunked_stage_runner(
            work_2d,
            seg_frames=chunk_limit,
            pad_to_seg=False,
            run_chunk=lambda seg: _run_dynamic_onnx_stft_chunk(
                handle,
                seg,
                stage_name=stage_name,
                input_name=input_meta.name,
                is_complex_stacked=is_complex_stacked,
                n_fft=eff_n_fft,
                hop_length=eff_hop,
            ),
        )
        has_explicit_residual = resid_work is not None
        if resid_work is None:
            resid_work = work_2d - target_work

        if promoted_mono:
            target_2d = np.mean(target_work, axis=1, keepdims=True)
            residual_2d = np.mean(resid_work, axis=1, keepdims=True)
            return target_2d, residual_2d, has_explicit_residual
        return target_work, resid_work, has_explicit_residual

    if len(input_shape) == 3:
        # Waveform model: (1, C, T) or (1, T, C) with mono->stereo promotion and OLA chunking.
        raw_d1, raw_d2 = input_shape[1], input_shape[2]
        d1_int = (
            int(raw_d1)
            if isinstance(raw_d1, int) and not isinstance(raw_d1, bool) and raw_d1 > 0
            else None
        )
        d2_int = (
            int(raw_d2)
            if isinstance(raw_d2, int) and not isinstance(raw_d2, bool) and raw_d2 > 0
            else None
        )

        if d1_int in (1, 2) and d2_int not in (1, 2):
            channels_first = True
            expected_ch_3d: int | None = d1_int
            static_t: int | None = d2_int
        elif d2_int in (1, 2) and d1_int not in (1, 2):
            channels_first = False
            expected_ch_3d = d2_int
            static_t = d1_int
        else:
            channels_first = d1_int == num_channels and d2_int != num_channels
            expected_ch_3d = d1_int if channels_first else d2_int
            static_t = d2_int if channels_first else d1_int

        promoted_mono = num_channels == 1 and expected_ch_3d == 2
        work_2d = np.repeat(audio_2d, 2, axis=1) if promoted_mono else audio_2d

        seg_frames = static_t if static_t is not None else chunk_limit
        target_work, resid_work = _ola_chunked_stage_runner(
            work_2d,
            seg_frames=seg_frames,
            pad_to_seg=(static_t is not None),
            run_chunk=lambda seg: _run_waveform_onnx_chunk(
                handle,
                seg,
                stage_name=stage_name,
                input_name=input_meta.name,
                channels_first=channels_first,
            ),
        )
        has_explicit_residual = resid_work is not None
        if promoted_mono:
            target_2d = np.mean(target_work, axis=1, keepdims=True)
            residual_2d = (
                np.mean(resid_work, axis=1, keepdims=True)
                if resid_work is not None
                else (audio_2d - target_2d)
            )
            return target_2d, residual_2d, has_explicit_residual
        return (
            target_work,
            (resid_work if resid_work is not None else (audio_2d - target_work)),
            has_explicit_residual,
        )

    raise AudioProcessingError(
        f"Unsupported ONNX {stage_name} input rank {len(input_shape)} (shape {input_shape}); "
        "expected 3D waveform (1, C, T)/(1, T, C) or 4D spectrogram (1, C, F, T)."
    )


def _reconstruct_stage_spec_from_tensor(
    tensor_cft: NDArray[np.float64],
    *,
    source_spec: NDArray[np.complex128],
    is_complex_stacked: bool,
    stage_name: str,
) -> NDArray[np.complex128]:
    if not np.all(np.isfinite(tensor_cft)):
        raise AudioProcessingError(f"ONNX {stage_name} produced non-finite spectrogram values.")
    num_channels, n_freqs, n_time = source_spec.shape
    if is_complex_stacked:
        expected = (2 * num_channels, n_freqs, n_time)
        if tensor_cft.shape != expected:
            raise AudioProcessingError(
                f"ONNX {stage_name} complex output shape {tensor_cft.shape} != expected {expected}."
            )
        rebuilt = np.empty_like(source_spec)
        for ch in range(num_channels):
            rebuilt[ch] = tensor_cft[2 * ch] + (1j * tensor_cft[2 * ch + 1])
        return rebuilt

    expected_mag = (num_channels, n_freqs, n_time)
    if tensor_cft.shape != expected_mag:
        raise AudioProcessingError(
            f"ONNX {stage_name} magnitude output shape {tensor_cft.shape} != "
            f"expected {expected_mag}."
        )
    src_mag = np.abs(source_spec)
    phase_unit = np.where(src_mag > _EPS, source_spec / np.maximum(src_mag, _EPS), 1.0 + 0.0j)
    return np.maximum(tensor_cft, 0.0) * phase_unit


def _parse_waveform_tensor(
    raw: object,
    *,
    num_frames: int,
    num_channels: int,
    channels_first: bool,
    stage_name: str,
) -> NDArray[np.float64]:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise AudioProcessingError(
            f"ONNX {stage_name} waveform output must be 2D/3D, got shape {arr.shape}."
        )
    if channels_first and arr.shape == (num_channels, num_frames):
        arr = arr.T
    elif arr.shape == (num_frames, num_channels):
        pass
    elif arr.shape == (num_channels, num_frames):
        arr = arr.T
    else:
        raise AudioProcessingError(
            f"ONNX {stage_name} waveform output shape {arr.shape} does not match "
            f"({num_frames}, {num_channels})."
        )
    if not np.all(np.isfinite(arr)):
        raise AudioProcessingError(f"ONNX {stage_name} produced non-finite waveform samples.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _invoke_stage_callable(
    fn: StageCallable,
    audio_2d: NDArray[np.float64],
    sample_rate_hz: int,
    *,
    was_1d: bool,
    stage_name: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    inp = _restore_audio_shape(audio_2d, was_1d=was_1d)
    result = fn(inp, sample_rate_hz)
    if isinstance(result, tuple):
        if len(result) != 2:
            raise AudioProcessingError(
                f"{stage_name} callable must return array or (target, residual) pair."
            )
        target_2d, t_1d = _validate_audio_array(result[0], name=f"{stage_name}_target")
        resid_2d, r_1d = _validate_audio_array(result[1], name=f"{stage_name}_residual")
        if t_1d != was_1d or target_2d.shape != audio_2d.shape:
            raise AudioProcessingError(
                f"{stage_name} target shape {np.asarray(result[0]).shape} does not match input."
            )
        if r_1d != was_1d or resid_2d.shape != audio_2d.shape:
            raise AudioProcessingError(
                f"{stage_name} residual shape {np.asarray(result[1]).shape} does not match input."
            )
        return target_2d, resid_2d

    target_2d, t_1d = _validate_audio_array(result, name=f"{stage_name}_target")
    if t_1d != was_1d or target_2d.shape != audio_2d.shape:
        raise AudioProcessingError(
            f"{stage_name} target shape {np.asarray(result).shape} does not match input."
        )
    return target_2d, audio_2d - target_2d


class DryVocalPipeline:
    """Two-stage Dry Lead Acapella pipeline executing Stage 1 Karaoke -> Stage 2 Dereverb.

    Strictly processes a pre-isolated vocal stem sequentially:
    1. Karaoke lead/backing split (e.g., ``UVR_MDXNET_KARA_2.onnx`` or DSP center-lead).
    2. Dereverb room-wash stripping on the Stage-1 lead vocal (e.g., ``UVR-DeEcho-DeReverb``
       or DSP late-reverb suppression).
    """

    def __init__(
        self,
        *,
        karaoke_model_path: Path | str | None = None,
        dereverb_model_path: Path | str | None = None,
        karaoke_checkpoint: ModelCheckpointRef | None = None,
        dereverb_checkpoint: ModelCheckpointRef | None = None,
        karaoke_model_id: str | None = None,
        dereverb_model_id: str | None = None,
        karaoke_fn: StageCallable | None = None,
        dereverb_fn: StageCallable | None = None,
        verify_sha256: bool = False,
        prefer_gpu: bool = True,
        preferred_providers: Sequence[str] | None = None,
        allow_cpu_fallback: bool = True,
        n_fft: int = DEFAULT_STFT_N_FFT,
        hop_length: int = DEFAULT_STFT_HOP_LENGTH,
        karaoke_n_fft: int | None = None,
        karaoke_hop_length: int | None = None,
        karaoke_compensate: float = 1.0,
        karaoke_invert_primary_output: bool = False,
        karaoke_model_sample_rate_hz: int | None = None,
        dereverb_n_fft: int | None = None,
        dereverb_hop_length: int | None = None,
        dereverb_compensate: float = 1.0,
        dereverb_invert_primary_output: bool = False,
        dereverb_model_sample_rate_hz: int | None = None,
        allow_gpl_external_data: bool = False,
        allow_unstated_verify: bool = False,
    ) -> None:
        _validate_stft_params(n_fft, hop_length)
        self._n_fft = n_fft
        self._hop_length = hop_length
        self._karaoke_n_fft = n_fft if karaoke_n_fft is None else karaoke_n_fft
        self._karaoke_hop_length = hop_length if karaoke_hop_length is None else karaoke_hop_length
        _validate_stft_params(self._karaoke_n_fft, self._karaoke_hop_length)
        self._karaoke_compensate = _require_finite_positive_float(
            karaoke_compensate, "karaoke_compensate"
        )
        self._karaoke_invert_primary_output = bool(karaoke_invert_primary_output)
        self._karaoke_model_sample_rate_hz = (
            _require_positive_int(karaoke_model_sample_rate_hz, "karaoke_model_sample_rate_hz")
            if karaoke_model_sample_rate_hz is not None
            else None
        )

        self._dereverb_n_fft = n_fft if dereverb_n_fft is None else dereverb_n_fft
        self._dereverb_hop_length = (
            hop_length if dereverb_hop_length is None else dereverb_hop_length
        )
        _validate_stft_params(self._dereverb_n_fft, self._dereverb_hop_length)
        self._dereverb_compensate = _require_finite_positive_float(
            dereverb_compensate, "dereverb_compensate"
        )
        self._dereverb_invert_primary_output = bool(dereverb_invert_primary_output)
        self._dereverb_model_sample_rate_hz = (
            _require_positive_int(dereverb_model_sample_rate_hz, "dereverb_model_sample_rate_hz")
            if dereverb_model_sample_rate_hz is not None
            else None
        )

        if karaoke_model_path is not None and karaoke_fn is not None:
            raise ContractValidationError(
                "Specify either karaoke_model_path or karaoke_fn, not both."
            )
        if dereverb_model_path is not None and dereverb_fn is not None:
            raise ContractValidationError(
                "Specify either dereverb_model_path or dereverb_fn, not both."
            )

        allow_gpl = bool(allow_gpl_external_data)
        allow_unstated = bool(allow_unstated_verify)

        # Enforce Track-B compliance on all provided checkpoint/model metadata and full paths.
        if karaoke_checkpoint is not None:
            validate_track_b_model(
                karaoke_checkpoint,
                allow_gpl_external_data=allow_gpl,
                allow_unstated_verify=allow_unstated,
            )
        if dereverb_checkpoint is not None:
            validate_track_b_model(
                dereverb_checkpoint,
                allow_gpl_external_data=allow_gpl,
                allow_unstated_verify=allow_unstated,
            )
        if karaoke_model_id is not None:
            validate_track_b_model(
                karaoke_model_id,
                allow_gpl_external_data=allow_gpl,
                allow_unstated_verify=allow_unstated,
            )
        if dereverb_model_id is not None:
            validate_track_b_model(
                dereverb_model_id,
                allow_gpl_external_data=allow_gpl,
                allow_unstated_verify=allow_unstated,
            )
        if karaoke_model_path is not None:
            validate_track_b_model_path(karaoke_model_path)
            if verify_sha256 and karaoke_checkpoint is None:
                raise ContractValidationError(
                    "verify_sha256=True requires karaoke_checkpoint when "
                    "karaoke_model_path is provided."
                )
        if dereverb_model_path is not None:
            validate_track_b_model_path(dereverb_model_path)
            if verify_sha256 and dereverb_checkpoint is None:
                raise ContractValidationError(
                    "verify_sha256=True requires dereverb_checkpoint when "
                    "dereverb_model_path is provided."
                )

        self._karaoke_fn = karaoke_fn
        self._dereverb_fn = dereverb_fn

        self._karaoke_onnx: OnnxSessionHandle | None = None
        if karaoke_model_path is not None:
            ref = karaoke_checkpoint
            expected_sha = ref.sha256 if (verify_sha256 and ref is not None) else None
            self._karaoke_onnx = create_onnx_inference_session(
                karaoke_model_path,
                preferred_providers=preferred_providers,
                prefer_gpu=prefer_gpu,
                allow_cpu_fallback=allow_cpu_fallback,
                expected_sha256=expected_sha,
                checkpoint=ref,
                allow_gpl_external_data=allow_gpl,
                allow_unstated_verify=allow_unstated,
            )

        self._dereverb_onnx: OnnxSessionHandle | None = None
        if dereverb_model_path is not None:
            ref = dereverb_checkpoint
            expected_sha = ref.sha256 if (verify_sha256 and ref is not None) else None
            self._dereverb_onnx = create_onnx_inference_session(
                dereverb_model_path,
                preferred_providers=preferred_providers,
                prefer_gpu=prefer_gpu,
                allow_cpu_fallback=allow_cpu_fallback,
                expected_sha256=expected_sha,
                checkpoint=ref,
                allow_gpl_external_data=allow_gpl,
                allow_unstated_verify=allow_unstated,
            )

        self._karaoke_info = self._build_stage_info(
            stage_name="karaoke",
            stage_order=1,
            onnx_handle=self._karaoke_onnx,
            fn=self._karaoke_fn,
            checkpoint=karaoke_checkpoint,
            model_id=karaoke_model_id,
            default_dsp_id="track-b-dsp-karaoke-center-lead",
        )
        self._dereverb_info = self._build_stage_info(
            stage_name="dereverb",
            stage_order=2,
            onnx_handle=self._dereverb_onnx,
            fn=self._dereverb_fn,
            checkpoint=dereverb_checkpoint,
            model_id=dereverb_model_id,
            default_dsp_id="track-b-dsp-dereverb-late-tail",
        )

    @staticmethod
    def _build_stage_info(
        *,
        stage_name: str,
        stage_order: int,
        onnx_handle: OnnxSessionHandle | None,
        fn: StageCallable | None,
        checkpoint: ModelCheckpointRef | None,
        model_id: str | None,
        default_dsp_id: str,
    ) -> StageExecutionInfo:
        if onnx_handle is not None:
            resolved_id = (
                checkpoint.model_id
                if checkpoint is not None
                else (model_id if model_id is not None else f"onnx-{stage_name}")
            )
            return StageExecutionInfo(
                stage_name=stage_name,
                stage_order=stage_order,
                backend=DryVocalStageBackend.ONNX,
                model_id=resolved_id,
                attribution=checkpoint.attribution if checkpoint is not None else None,
                active_providers=onnx_handle.active_providers,
            )
        if fn is not None:
            resolved_id = (
                checkpoint.model_id
                if checkpoint is not None
                else (model_id if model_id is not None else f"callable-{stage_name}")
            )
            return StageExecutionInfo(
                stage_name=stage_name,
                stage_order=stage_order,
                backend=DryVocalStageBackend.CALLABLE,
                model_id=resolved_id,
                attribution=checkpoint.attribution if checkpoint is not None else None,
            )
        resolved_id = (
            checkpoint.model_id
            if checkpoint is not None
            else (model_id if model_id is not None else default_dsp_id)
        )
        return StageExecutionInfo(
            stage_name=stage_name,
            stage_order=stage_order,
            backend=DryVocalStageBackend.DSP,
            model_id=resolved_id,
            attribution=checkpoint.attribution if checkpoint is not None else None,
        )

    @property
    def karaoke_stage_info(self) -> StageExecutionInfo:
        return self._karaoke_info

    @property
    def dereverb_stage_info(self) -> StageExecutionInfo:
        return self._dereverb_info

    def process(
        self,
        vocal_stem: NDArray[np.float32],
        sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    ) -> DryVocalResult:
        """Run Stage 1 (Karaoke) then Stage 2 (Dereverb) sequentially on ``vocal_stem``."""
        sr = _require_positive_int(sample_rate_hz, "sample_rate_hz")
        vocal_2d, was_1d = _validate_audio_array(vocal_stem, name="vocal_stem")

        # Stage 1: Karaoke Lead / Backing Harmony Split
        if self._karaoke_onnx is not None:
            stage1_lead_2d, backing_2d = _run_onnx_post_stage(
                self._karaoke_onnx,
                vocal_2d,
                stage_name="karaoke",
                sample_rate_hz=sr,
                model_sample_rate_hz=self._karaoke_model_sample_rate_hz,
                n_fft=self._karaoke_n_fft,
                hop_length=self._karaoke_hop_length,
                compensate=self._karaoke_compensate,
                invert_primary_output=self._karaoke_invert_primary_output,
            )
        elif self._karaoke_fn is not None:
            stage1_lead_2d, backing_2d = _invoke_stage_callable(
                self._karaoke_fn,
                vocal_2d,
                sr,
                was_1d=was_1d,
                stage_name="karaoke",
            )
        else:
            stage1_lead_2d, backing_2d = _dsp_karaoke_stage(
                vocal_2d, n_fft=self._n_fft, hop_length=self._hop_length
            )

        # Stage 2: Dereverb on Stage-1 Lead Output (strict sequential dependency)
        if self._dereverb_onnx is not None:
            dry_lead_2d, reverb_resid_2d = _run_onnx_post_stage(
                self._dereverb_onnx,
                stage1_lead_2d,
                stage_name="dereverb",
                sample_rate_hz=sr,
                model_sample_rate_hz=self._dereverb_model_sample_rate_hz,
                n_fft=self._dereverb_n_fft,
                hop_length=self._dereverb_hop_length,
                compensate=self._dereverb_compensate,
                invert_primary_output=self._dereverb_invert_primary_output,
            )
        elif self._dereverb_fn is not None:
            dry_lead_2d, reverb_resid_2d = _invoke_stage_callable(
                self._dereverb_fn,
                stage1_lead_2d,
                sr,
                was_1d=was_1d,
                stage_name="dereverb",
            )
        else:
            dry_lead_2d, reverb_resid_2d = _dsp_dereverb_stage(
                stage1_lead_2d,
                sr,
                n_fft=self._n_fft,
                hop_length=self._hop_length,
            )

        return DryVocalResult(
            dry_lead_vocals=_restore_audio_shape(dry_lead_2d, was_1d=was_1d),
            stage1_lead_vocals=_restore_audio_shape(stage1_lead_2d, was_1d=was_1d),
            backing_vocals=_restore_audio_shape(backing_2d, was_1d=was_1d),
            reverb_residual=_restore_audio_shape(reverb_resid_2d, was_1d=was_1d),
            sample_rate_hz=sr,
            stages=(self._karaoke_info, self._dereverb_info),
        )


def extract_dry_lead_vocal(
    vocal_stem: NDArray[np.float32],
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    *,
    karaoke_model_path: Path | str | None = None,
    dereverb_model_path: Path | str | None = None,
    karaoke_checkpoint: ModelCheckpointRef | None = None,
    dereverb_checkpoint: ModelCheckpointRef | None = None,
    karaoke_model_id: str | None = None,
    dereverb_model_id: str | None = None,
    karaoke_fn: StageCallable | None = None,
    dereverb_fn: StageCallable | None = None,
    verify_sha256: bool = False,
    prefer_gpu: bool = True,
    preferred_providers: Sequence[str] | None = None,
    allow_cpu_fallback: bool = True,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
    karaoke_n_fft: int | None = None,
    karaoke_hop_length: int | None = None,
    karaoke_compensate: float = 1.0,
    karaoke_invert_primary_output: bool = False,
    karaoke_model_sample_rate_hz: int | None = None,
    dereverb_n_fft: int | None = None,
    dereverb_hop_length: int | None = None,
    dereverb_compensate: float = 1.0,
    dereverb_invert_primary_output: bool = False,
    dereverb_model_sample_rate_hz: int | None = None,
    allow_gpl_external_data: bool = False,
    allow_unstated_verify: bool = False,
) -> DryVocalResult:
    """Convenience wrapper executing ``DryVocalPipeline`` (Karaoke -> Dereverb)."""
    pipeline = DryVocalPipeline(
        karaoke_model_path=karaoke_model_path,
        dereverb_model_path=dereverb_model_path,
        karaoke_checkpoint=karaoke_checkpoint,
        dereverb_checkpoint=dereverb_checkpoint,
        karaoke_model_id=karaoke_model_id,
        dereverb_model_id=dereverb_model_id,
        karaoke_fn=karaoke_fn,
        dereverb_fn=dereverb_fn,
        verify_sha256=verify_sha256,
        prefer_gpu=prefer_gpu,
        preferred_providers=preferred_providers,
        allow_cpu_fallback=allow_cpu_fallback,
        n_fft=n_fft,
        hop_length=hop_length,
        karaoke_n_fft=karaoke_n_fft,
        karaoke_hop_length=karaoke_hop_length,
        karaoke_compensate=karaoke_compensate,
        karaoke_invert_primary_output=karaoke_invert_primary_output,
        karaoke_model_sample_rate_hz=karaoke_model_sample_rate_hz,
        dereverb_n_fft=dereverb_n_fft,
        dereverb_hop_length=dereverb_hop_length,
        dereverb_compensate=dereverb_compensate,
        dereverb_invert_primary_output=dereverb_invert_primary_output,
        dereverb_model_sample_rate_hz=dereverb_model_sample_rate_hz,
        allow_gpl_external_data=allow_gpl_external_data,
        allow_unstated_verify=allow_unstated_verify,
    )
    return pipeline.process(vocal_stem, sample_rate_hz=sample_rate_hz)


# ---------------------------------------------------------------------------
# 3. 10-Second Chunked Wiener Soft-Mask + RMS Bleed Gate
# ---------------------------------------------------------------------------


def _wiener_soft_mask_chunk(
    chunk_2d: NDArray[np.float64],
    interference_2d: NDArray[np.float64] | None,
    config: WienerBleedGateConfig,
) -> NDArray[np.float64]:
    """Apply Stage A magnitude Wiener soft mask to a single bounded chunk."""
    num_frames = int(chunk_2d.shape[0])
    z_sig = _stft_2d(chunk_2d, n_fft=config.n_fft, hop_length=config.hop_length)
    sig_mag = np.abs(z_sig)

    int_mag: NDArray[np.float64] | None
    if interference_2d is not None:
        z_int = _stft_2d(interference_2d, n_fft=config.n_fft, hop_length=config.hop_length)
        int_mag = np.abs(z_int)
    else:
        # Adaptive spectral noise floor estimation from quietest frames in the chunk.
        # Compute stereo-linked broadband frame energy to identify genuine pauses vs. steady voice.
        frame_energy = np.mean(sig_mag * sig_mag, axis=(0, 1))
        p_low = float(np.percentile(frame_energy, config.noise_percentile))
        p_high = float(np.percentile(frame_energy, 85.0))
        chunk_rms_db = 10.0 * math.log10(max(float(np.mean(chunk_2d * chunk_2d)), _EPS))

        if p_high > _EPS and p_low < (0.25 * p_high):
            quiet_mask = frame_energy <= max(p_low, _EPS)
            if not np.any(quiet_mask):
                quiet_mask[int(np.argmin(frame_energy))] = True
            noise_mag_f = np.mean(sig_mag[:, :, quiet_mask], axis=2, keepdims=True)
            # Smooth across adjacent frequency bins to avoid spectral notches.
            if noise_mag_f.shape[1] >= 3:
                smoothed_f = (
                    0.25 * np.roll(noise_mag_f, 1, axis=1)
                    + 0.50 * noise_mag_f
                    + 0.25 * np.roll(noise_mag_f, -1, axis=1)
                )
                smoothed_f[:, 0, :] = noise_mag_f[:, 0, :]
                smoothed_f[:, -1, :] = noise_mag_f[:, -1, :]
                noise_mag_f = smoothed_f
            int_mag = noise_mag_f
        elif chunk_rms_db < config.threshold_db:
            # Entire chunk sits below vocal threshold (extended pause with ghost bleed).
            int_mag = np.median(sig_mag, axis=2, keepdims=True)
        else:
            # Continuous active vocal with no pauses in this chunk: pass through cleanly.
            int_mag = None

    if int_mag is None or config.interference_scale <= 0.0:
        wiener_gain = np.ones_like(sig_mag)
    else:
        # Normalize magnitudes by max(sig_mag, int_mag) before raising to wiener_exponent
        # so values stay in [0.0, 1.0] and overflow to inf/inf = NaN is impossible.
        max_mag = np.maximum(sig_mag, int_mag)
        safe_max = np.where(max_mag > 0.0, max_mag, 1.0)
        norm_sig = np.where(max_mag > 0.0, sig_mag / safe_max, 0.0)
        norm_int = np.where(max_mag > 0.0, int_mag / safe_max, 0.0)
        sig_pow = np.power(norm_sig, config.wiener_exponent)
        noise_pow = config.interference_scale * np.power(norm_int, config.wiener_exponent)
        denom = sig_pow + noise_pow
        ratio = np.where(
            np.isposinf(denom),
            0.0,
            sig_pow / np.maximum(denom, 1e-300),
        )
        wiener_gain = np.where(
            noise_pow <= 0.0,
            1.0,
            np.where(denom > 0.0, ratio, config.wiener_floor),
        )
    wiener_gain = np.clip(wiener_gain, config.wiener_floor, 1.0)
    # Gently smooth the soft mask across time/freq per channel to eliminate musical noise.
    for ch in range(wiener_gain.shape[0]):
        wiener_gain[ch] = np.clip(_smooth_2d_separable(wiener_gain[ch]), config.wiener_floor, 1.0)

    masked_spec = z_sig * wiener_gain
    return _istft_2d(
        masked_spec,
        target_frames=num_frames,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )


@dataclass(slots=True)
class _RmsGateState:
    """Carried state across consecutive chunks for click-free Stage B RMS gating."""

    power_history: NDArray[np.float64]
    current_gain: float
    hold_remaining_ms: float


def _soft_knee_gate_target_gain(level_db: float, config: WienerBleedGateConfig) -> float:
    thresh = config.threshold_db
    knee = config.knee_db
    half_knee = 0.5 * knee
    ratio = config.ratio

    if level_db >= thresh + half_knee:
        gain_db = 0.0
    elif knee > 0.0 and level_db > thresh - half_knee:
        delta = (thresh + half_knee) - level_db
        gain_db = (1.0 - ratio) * (delta * delta) / (2.0 * knee)
    else:
        gain_db = (1.0 - ratio) * (thresh - level_db)

    gain_db = max(config.floor_db, min(0.0, gain_db))
    return math.pow(10.0, gain_db / 20.0)


def _apply_rms_gate_chunk(
    chunk_2d: NDArray[np.float64],
    sample_rate_hz: int,
    config: WienerBleedGateConfig,
    state: _RmsGateState | None,
) -> tuple[NDArray[np.float64], _RmsGateState]:
    """Apply Stage B stereo-linked RMS-envelope soft gate with carried chunk state."""
    num_frames = int(chunk_2d.shape[0])
    rms_win = max(1, round((config.rms_window_ms / 1_000.0) * sample_rate_hz))
    # 1 ms control-rate sub-blocks keep attack/hold/release accurate and fast (<20 ms for 25 s).
    control_hop = max(1, round(0.001 * sample_rate_hz))
    full_dt_ms = (control_hop / float(sample_rate_hz)) * 1_000.0

    full_attack_alpha = 1.0 - math.exp(-full_dt_ms / max(config.attack_ms, 1e-6))
    full_release_alpha = 1.0 - math.exp(-full_dt_ms / max(config.release_ms, 1e-6))
    open_threshold_db = config.threshold_db - (0.5 * config.knee_db)

    inst_power = np.mean(chunk_2d * chunk_2d, axis=1)  # Stereo-linked instantaneous power.
    if state is None:
        hist_len = rms_win - 1
        # Pre-fill power history with the leading window's mean power so an active vocal
        # starting at t=0 never experiences an artificial zero-padded RMS startup dip.
        first_win = inst_power[: min(rms_win, num_frames)]
        init_mean_power = max(float(np.mean(first_win)), 0.0) if first_win.size > 0 else 0.0
        power_hist = np.full(hist_len, init_mean_power, dtype=np.float64)
        init_rms = math.sqrt(init_mean_power)
        init_db = 20.0 * math.log10(max(init_rms, _EPS))
        current_gain = _soft_knee_gate_target_gain(init_db, config)
        hold_remaining_ms = config.hold_ms if init_db >= open_threshold_db else 0.0
    else:
        power_hist = state.power_history
        current_gain = state.current_gain
        hold_remaining_ms = state.hold_remaining_ms

    # Exact causal moving-average RMS over [n - rms_win + 1 .. n] using cumulative sum.
    if rms_win == 1:
        rms_vals = np.sqrt(np.maximum(inst_power, 0.0))
        next_hist = np.zeros(0, dtype=np.float64)
    else:
        combined = np.concatenate([power_hist, inst_power])
        csum = np.empty(combined.shape[0] + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(combined, out=csum[1:])
        win_means = (csum[rms_win:] - csum[:-rms_win]) / float(rms_win)
        rms_vals = np.sqrt(np.maximum(win_means, 0.0))
        next_hist = combined[-(rms_win - 1) :].copy()

    # Sample RMS at control-rate knots and propagate exact dt_ms attack/hold/release ballistics.
    knot_indices = np.arange(control_hop - 1, num_frames, control_hop, dtype=np.int64)
    if knot_indices.size == 0 or int(knot_indices[-1]) != (num_frames - 1):
        knot_indices = np.append(knot_indices, num_frames - 1)

    knot_gains = np.empty(knot_indices.size, dtype=np.float64)
    prev_gain_start = current_gain
    prev_sample_idx = -1

    for idx_k, sample_idx in enumerate(knot_indices):
        s_idx = int(sample_idx)
        step_samples = s_idx - prev_sample_idx
        prev_sample_idx = s_idx

        if step_samples == control_hop:
            step_dt_ms = full_dt_ms
            step_attack_alpha = full_attack_alpha
            step_release_alpha = full_release_alpha
        else:
            step_dt_ms = (step_samples / float(sample_rate_hz)) * 1_000.0
            step_attack_alpha = 1.0 - math.exp(-step_dt_ms / max(config.attack_ms, 1e-6))
            step_release_alpha = 1.0 - math.exp(-step_dt_ms / max(config.release_ms, 1e-6))

        rms_val = float(rms_vals[s_idx])
        level_db = 20.0 * math.log10(max(rms_val, _EPS))
        target_gain = _soft_knee_gate_target_gain(level_db, config)

        if target_gain >= current_gain:
            current_gain += step_attack_alpha * (target_gain - current_gain)
            if level_db >= open_threshold_db:
                hold_remaining_ms = config.hold_ms
        else:
            if level_db >= open_threshold_db:
                hold_remaining_ms = config.hold_ms
            if hold_remaining_ms > 0.0:
                if hold_remaining_ms >= step_dt_ms:
                    hold_remaining_ms -= step_dt_ms
                else:
                    rem_dt_ms = step_dt_ms - hold_remaining_ms
                    hold_remaining_ms = 0.0
                    rem_alpha = 1.0 - math.exp(-rem_dt_ms / max(config.release_ms, 1e-6))
                    current_gain += rem_alpha * (target_gain - current_gain)
            else:
                current_gain += step_release_alpha * (target_gain - current_gain)

        knot_gains[idx_k] = current_gain

    # Linearly interpolate control knots back to every audio sample (zero zipper noise).
    x_knots = np.concatenate(([0.0], (knot_indices + 1).astype(np.float64)))
    y_knots = np.concatenate(([prev_gain_start], knot_gains))
    sample_grid = np.arange(1, num_frames + 1, dtype=np.float64)
    sample_gains = np.interp(sample_grid, x_knots, y_knots)

    gated = chunk_2d * sample_gains[:, np.newaxis]
    next_state = _RmsGateState(
        power_history=next_hist,
        current_gain=current_gain,
        hold_remaining_ms=hold_remaining_ms,
    )
    return gated, next_state


def apply_wiener_bleed_gate(
    audio: NDArray[np.float32],
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    *,
    interference_audio: NDArray[np.float32] | None = None,
    config: WienerBleedGateConfig | None = None,
) -> NDArray[np.float32]:
    """Run memory-bounded ~10-second chunked Wiener soft-mask + RMS bleed gating.

    Processes audio in chunks of ``config.chunk_seconds`` (default 10.0 s) with smooth
    C1 Hann crossfading across chunk boundaries and continuous carried RMS/ballistic
    gate state so arbitrary-length tracks have zero clicks or seams at chunk boundaries.
    """
    sr = _require_positive_int(sample_rate_hz, "sample_rate_hz")
    cfg = WienerBleedGateConfig() if config is None else config
    if not isinstance(cfg, WienerBleedGateConfig):
        raise ContractValidationError(
            f"config must be a WienerBleedGateConfig, got {type(cfg).__name__}."
        )

    sig_2d, was_1d = _validate_audio_array(audio, name="audio")
    int_2d: NDArray[np.float64] | None = None
    if interference_audio is not None:
        int_2d, int_1d = _validate_audio_array(interference_audio, name="interference_audio")
        if int_1d != was_1d or int_2d.shape != sig_2d.shape:
            raise AudioProcessingError(
                f"interference_audio shape {np.asarray(interference_audio).shape} does not match "
                f"audio shape {np.asarray(audio).shape}."
            )

    total_frames, num_channels = sig_2d.shape
    chunk_frames = max(cfg.n_fft * 2, round(cfg.chunk_seconds * sr))
    fade_frames = min(round(cfg.overlap_seconds * sr), chunk_frames // 2)

    # Single-chunk fast path when signal fits within one nominal chunk.
    if total_frames <= chunk_frames:
        wiener_out = _wiener_soft_mask_chunk(sig_2d, int_2d, cfg)
        if cfg.gate_enabled:
            gated_out, _ = _apply_rms_gate_chunk(wiener_out, sr, cfg, state=None)
            return _restore_audio_shape(gated_out, was_1d=was_1d)
        return _restore_audio_shape(wiener_out, was_1d=was_1d)

    # Multi-chunk bounded-memory pipeline:
    # Nominal boundaries sit at multiples of chunk_frames (e.g., 10 s, 20 s, ...).
    # Each chunk processes a padded halo so STFT edge effects lie outside the fade zone,
    # crossfades across [fade_lo, fade_hi) around every boundary with a C1 Hann ramp,
    # and streams finalized blocks through Stage B with carried RMS/ballistic state.
    half_fade = fade_frames // 2
    fade_len = 2 * half_fade
    halo_frames = max(cfg.n_fft, fade_len)

    num_chunks = math.ceil(total_frames / chunk_frames)
    fade_windows: list[tuple[int, int]] = []
    for k in range(num_chunks - 1):
        boundary = (k + 1) * chunk_frames
        lo = max(0, boundary - half_fade)
        if fade_windows:
            lo = max(lo, fade_windows[-1][1])
        hi = min(total_frames, boundary + half_fade)
        hi = max(lo, hi)
        fade_windows.append((lo, hi))

    output_2d = np.empty((total_frames, num_channels), dtype=np.float64)
    gate_state: _RmsGateState | None = None
    prev_tail: NDArray[np.float64] | None = None
    write_cursor = 0

    for chunk_idx in range(num_chunks):
        is_first = chunk_idx == 0
        is_last = chunk_idx == (num_chunks - 1)

        need_start = 0 if is_first else fade_windows[chunk_idx - 1][0]
        need_end = total_frames if is_last else fade_windows[chunk_idx][1]

        # Add STFT halo outside [need_start, need_end) so STFT borders stay outside the fade.
        slice_start = max(0, need_start - halo_frames)
        slice_end = min(total_frames, need_end + halo_frames)

        sig_slice = sig_2d[slice_start:slice_end]
        int_slice = int_2d[slice_start:slice_end] if int_2d is not None else None
        wiener_slice = _wiener_soft_mask_chunk(sig_slice, int_slice, cfg)

        rel_start = need_start - slice_start
        rel_end = need_end - slice_start
        core = wiener_slice[rel_start:rel_end]

        ready_parts: list[NDArray[np.float64]] = []
        in_fade = (
            0 if is_first else (fade_windows[chunk_idx - 1][1] - fade_windows[chunk_idx - 1][0])
        )
        out_fade = 0 if is_last else (fade_windows[chunk_idx][1] - fade_windows[chunk_idx][0])

        if not is_first and in_fade > 0 and prev_tail is not None:
            ph = np.linspace(0.0, math.pi, in_fade, endpoint=False, dtype=np.float64)
            w_in = (0.5 * (1.0 - np.cos(ph)))[:, np.newaxis]
            w_out = 1.0 - w_in
            blended = (prev_tail * w_out) + (core[:in_fade] * w_in)
            ready_parts.append(blended)

        body_end_rel = core.shape[0] - out_fade
        if body_end_rel > in_fade:
            ready_parts.append(core[in_fade:body_end_rel])

        prev_tail = core[body_end_rel:].copy() if out_fade > 0 else None

        if ready_parts:
            finalized = (
                ready_parts[0] if len(ready_parts) == 1 else np.concatenate(ready_parts, axis=0)
            )
            if finalized.shape[0] > 0:
                if cfg.gate_enabled:
                    gated_part, gate_state = _apply_rms_gate_chunk(
                        finalized, sr, cfg, state=gate_state
                    )
                else:
                    gated_part = finalized
                next_cursor = write_cursor + int(gated_part.shape[0])
                output_2d[write_cursor:next_cursor] = gated_part
                write_cursor = next_cursor

    if write_cursor != total_frames:
        raise AudioProcessingError(
            f"Chunked bleed gate wrote {write_cursor} frames, expected {total_frames}."
        )

    return _restore_audio_shape(output_2d, was_1d=was_1d)


__all__ = [
    "BLOCKED_NONCOMMERCIAL_MODEL_FAMILIES",
    "DEFAULT_CHUNK_SECONDS",
    "DEFAULT_NULL_DEPTH_THRESHOLD_DB",
    "DEFAULT_NULL_MAX_ABS_TOLERANCE",
    "DEFAULT_OVERLAP_SECONDS",
    "DEFAULT_STFT_HOP_LENGTH",
    "DEFAULT_STFT_N_FFT",
    "UVR_DEECHO_DEREVERB_CHECKPOINT",
    "UVR_MANDATORY_ATTRIBUTION",
    "UVR_MDXNET_KARA_2_CHECKPOINT",
    "DryVocalPipeline",
    "DryVocalResult",
    "DryVocalStageBackend",
    "StageCallable",
    "StageExecutionInfo",
    "SubtractionMode",
    "VocalNullMetrics",
    "WienerBleedGateConfig",
    "apply_wiener_bleed_gate",
    "extract_dry_lead_vocal",
    "subtract_vocal_phase_exact",
    "validate_track_b_model",
    "validate_track_b_model_path",
    "verify_vocal_subtraction_null",
]
