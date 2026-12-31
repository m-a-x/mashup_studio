"""Rhythm MIR pipeline: sample-exact decoding, CPJKU/beat_this tracking, and grid ops.

Implements Licensing Track B (permissive/LGPL) rhythm analysis:
- Sample-exact streaming ``soundfile`` decoding to standardized 44.1 / 48 kHz float32
  without trusting compressed file headers for frame counts.
- ``CPJKU/beat_this`` (MIT code & weights) 22,050 Hz / 50 FPS Slaney log-mel
  spectrogram extraction, shift-tolerant peak-picking beat & Bar-1 downbeat decoding
  without DBN metrical rigidity, and ``small0`` ONNX / ``final0`` GPU backend routing.
- Genre BPM range-folding presets (``70-140`` vs. ``90-180``) and one-click grid
  multipliers (``x2``, ``/2``, ``/3x2``) preserving all frozen ``BeatGrid`` invariants.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import numpy as np
import soundfile
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample, resample_poly

from mashup_studio.app import find_bundled_executable
from mashup_studio.contracts import (
    DEFAULT_SAMPLE_RATE_HZ,
    MAX_BPM,
    MIN_BPM,
    SUPPORTED_PROJECT_SAMPLE_RATES,
    AudioProcessingError,
    BeatGrid,
    BeatMarker,
    BpmRangePreset,
    CacheIntegrityError,
    ContractValidationError,
    ModelCheckpointRef,
    ModelLicenseTier,
    validate_sha256,
)
from mashup_studio.model_manager import (
    validate_model_identifier,
    validate_track_b_model,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# CPJKU/beat_this Constants & Track B Model Checkpoint Registry
# ---------------------------------------------------------------------------

BEAT_THIS_SAMPLE_RATE_HZ: Final[int] = 22_050
BEAT_THIS_N_FFT: Final[int] = 1_024
BEAT_THIS_HOP_LENGTH: Final[int] = 441  # 22_050 / 441 == 50.0 FPS exact
BEAT_THIS_FPS: Final[float] = BEAT_THIS_SAMPLE_RATE_HZ / BEAT_THIS_HOP_LENGTH
BEAT_THIS_N_MELS: Final[int] = 128
BEAT_THIS_F_MIN_HZ: Final[float] = 30.0
BEAT_THIS_F_MAX_HZ: Final[float] = 11_000.0
BEAT_THIS_LOG_MULTIPLIER: Final[float] = 1_000.0
BEAT_THIS_PEAK_WINDOW_FRAMES: Final[int] = 7
BEAT_THIS_MAX_CHUNK_FRAMES: Final[int] = 1_500  # 30 s at 50 FPS (CPJKU/beat_this RoPE window)
BEAT_THIS_CHUNK_BORDER_FRAMES: Final[int] = 6

_DEFAULT_FALLBACK_BPM: Final[float] = 120.0
_MAX_POLYPHASE_FACTOR: Final[int] = 2_048

BPM_RANGE_PRESET_BOUNDS: Final[Mapping[BpmRangePreset, tuple[float, float]]] = {
    BpmRangePreset.BPM_70_140: (70.0, 140.0),
    BpmRangePreset.BPM_90_180: (90.0, 180.0),
}

_GPU_EXECUTION_PROVIDERS: Final[frozenset[str]] = frozenset(
    {
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CoreMLExecutionProvider",
        "ROCMExecutionProvider",
        "TensorrtExecutionProvider",
    }
)


class BeatThisVariant(StrEnum):
    """Supported CPJKU/beat_this checkpoint variants (MIT code and weights)."""

    SMALL0 = "small0"
    FINAL0 = "final0"


class BeatThisBackend(StrEnum):
    """Execution backend routing modes for BeatThisTracker."""

    AUTO = "auto"
    ONNX = "onnx"
    TORCH_GPU = "torch_gpu"
    DSP_FALLBACK = "dsp_fallback"
    CALLABLE = "callable"


class GridMultiplier(StrEnum):
    """One-click beatgrid tempo multiplier transformations."""

    DOUBLE = "\u00d72"
    HALF = "\u00f72"
    TWO_THIRDS = "\u00f73\u00d72"

    @property
    def factor(self) -> float:
        """Return multiplicative tempo factor applied to nominal BPM."""
        if self is GridMultiplier.DOUBLE:
            return 2.0
        if self is GridMultiplier.HALF:
            return 0.5
        return 2.0 / 3.0

    @classmethod
    def parse(cls, value: GridMultiplier | str) -> GridMultiplier:
        """Parse Unicode or ASCII multiplier notation into a GridMultiplier."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ContractValidationError(
                f"multiplier must be a GridMultiplier or str, got {type(value).__name__}."
            )
        normalized = value.strip().lower().replace(" ", "")
        aliases: dict[str, GridMultiplier] = {
            "\u00d72": cls.DOUBLE,
            "x2": cls.DOUBLE,
            "*2": cls.DOUBLE,
            "2": cls.DOUBLE,
            "2x": cls.DOUBLE,
            "double": cls.DOUBLE,
            "\u00f72": cls.HALF,
            "/2": cls.HALF,
            "0.5": cls.HALF,
            "0.5x": cls.HALF,
            "half": cls.HALF,
            "\u00f73\u00d72": cls.TWO_THIRDS,
            "\u00f73x2": cls.TWO_THIRDS,
            "/3\u00d72": cls.TWO_THIRDS,
            "/3x2": cls.TWO_THIRDS,
            "2/3": cls.TWO_THIRDS,
            "two_thirds": cls.TWO_THIRDS,
        }
        resolved = aliases.get(normalized)
        if resolved is None:
            raise ContractValidationError(
                f"Unsupported grid multiplier {value!r}; expected one of 'x2', '/2', '/3x2'."
            )
        return resolved


@dataclass(frozen=True, slots=True)
class BeatThisModelSpec:
    """Descriptor pairing a Track B ModelCheckpointRef with deployment metadata."""

    variant: BeatThisVariant
    checkpoint: ModelCheckpointRef
    approx_size_mb: float
    preferred_device: str
    description: str


BEAT_THIS_SMALL0_CHECKPOINT: Final[ModelCheckpointRef] = ModelCheckpointRef(
    model_id="cpjku-beat-this-small0",
    filename="beat_this_small0.onnx",
    sha256="53fda6e96afae7f44d898fa5f020272eda967a92839306bf7a3d0898fb8a0d9a",
    code_license="MIT",
    weights_tier=ModelLicenseTier.MIT,
    attribution="CPJKU/beat_this (ISMIR 2024, Foscarin et al.)",
)

BEAT_THIS_FINAL0_CHECKPOINT: Final[ModelCheckpointRef] = ModelCheckpointRef(
    model_id="cpjku-beat-this-final0",
    filename="beat_this_final0.onnx",
    sha256="a7e2c68b27f9db6a73416017f784ea8551a01373f4955a98db018827760c4a14",
    code_license="MIT",
    weights_tier=ModelLicenseTier.MIT,
    attribution="CPJKU/beat_this (ISMIR 2024, Foscarin et al.)",
)

BEAT_THIS_CHECKPOINTS: Final[Mapping[BeatThisVariant, ModelCheckpointRef]] = {
    BeatThisVariant.SMALL0: BEAT_THIS_SMALL0_CHECKPOINT,
    BeatThisVariant.FINAL0: BEAT_THIS_FINAL0_CHECKPOINT,
}

BEAT_THIS_MODEL_SPECS: Final[Mapping[BeatThisVariant, BeatThisModelSpec]] = {
    BeatThisVariant.SMALL0: BeatThisModelSpec(
        variant=BeatThisVariant.SMALL0,
        checkpoint=BEAT_THIS_SMALL0_CHECKPOINT,
        approx_size_mb=8.1,
        preferred_device="cpu",
        description="Compact 8.1 MB CPJKU/beat_this small0 ONNX checkpoint for CPU/accelerator.",
    ),
    BeatThisVariant.FINAL0: BeatThisModelSpec(
        variant=BeatThisVariant.FINAL0,
        checkpoint=BEAT_THIS_FINAL0_CHECKPOINT,
        approx_size_mb=78.0,
        preferred_device="gpu",
        description="Full 78 MB CPJKU/beat_this final0 checkpoint for GPU acceleration.",
    ),
}


# ---------------------------------------------------------------------------
# Public Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DecodedAudio:
    """Sample-exact decoded and standardized audio buffer with source integrity metadata."""

    audio: NDArray[np.float32]
    sample_rate_hz: int
    source_sample_rate_hz: int
    source_frames: int
    total_frames: int
    channels: int
    duration_seconds: float
    source_sha256: str
    source_format: str
    source_subtype: str


@dataclass(frozen=True, slots=True)
class BeatActivations:
    """Frame-wise beat and downbeat logits at 50 FPS produced by beat_this or DSP."""

    beat_logits: NDArray[np.float32]
    downbeat_logits: NDArray[np.float32]
    fps: float = BEAT_THIS_FPS

    def __post_init__(self) -> None:
        beat = np.asarray(self.beat_logits)
        downbeat = np.asarray(self.downbeat_logits)
        if beat.ndim != 1 or downbeat.ndim != 1:
            raise AudioProcessingError(
                f"beat_logits and downbeat_logits must be 1D arrays, "
                f"got shapes {beat.shape} and {downbeat.shape}."
            )
        if beat.shape != downbeat.shape:
            raise AudioProcessingError(
                f"beat_logits shape {beat.shape} does not match "
                f"downbeat_logits shape {downbeat.shape}."
            )
        if not np.all(np.isfinite(beat)) or not np.all(np.isfinite(downbeat)):
            raise AudioProcessingError(
                "beat_logits and downbeat_logits must contain finite values."
            )
        if (
            isinstance(self.fps, bool)
            or not isinstance(self.fps, (int, float))
            or not math.isfinite(self.fps)
            or self.fps <= 0.0
        ):
            raise AudioProcessingError(f"fps must be a positive finite number, got {self.fps!r}.")


@dataclass(frozen=True, slots=True)
class DecodedBeatEvents:
    """Peak-picked beat timestamps and snapped Bar-1 downbeat indices."""

    beat_times_seconds: tuple[float, ...]
    beat_confidences: tuple[float, ...]
    downbeat_indices: tuple[int, ...]
    downbeat_confidences: tuple[float, ...]


class _OnnxNodeArgProtocol(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def shape(self) -> Sequence[object]: ...


class _OnnxInferenceSessionProtocol(Protocol):
    def get_inputs(self) -> Sequence[_OnnxNodeArgProtocol]: ...

    def get_outputs(self) -> Sequence[_OnnxNodeArgProtocol]: ...

    def get_providers(self) -> Sequence[str]: ...

    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: Mapping[str, NDArray[np.float32]],
    ) -> Sequence[object]: ...


class _OnnxSessionOptionsProtocol(Protocol):
    enable_mem_pattern: bool
    execution_mode: object


class _OnnxExecutionModeProtocol(Protocol):
    ORT_SEQUENTIAL: object


class _OnnxRuntimeModuleProtocol(Protocol):
    ExecutionMode: _OnnxExecutionModeProtocol

    def get_available_providers(self) -> Sequence[str]: ...

    def SessionOptions(self) -> _OnnxSessionOptionsProtocol: ...

    def InferenceSession(
        self,
        path_or_bytes: str,
        sess_options: object | None = None,
        providers: Sequence[str] | None = None,
    ) -> _OnnxInferenceSessionProtocol: ...


@dataclass(frozen=True, slots=True)
class OnnxSessionHandle:
    """Initialized ONNX Runtime inference session and resolved execution provider state."""

    session: _OnnxInferenceSessionProtocol
    requested_providers: tuple[str, ...]
    active_providers: tuple[str, ...]
    fell_back_to_cpu: bool = False
    fallback_reason: str | None = None


# ---------------------------------------------------------------------------
# Internal Validation Helpers
# ---------------------------------------------------------------------------


def _require_project_sample_rate(sample_rate_hz: int, *, as_contract_error: bool = False) -> int:
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        msg = f"sample_rate_hz must be an integer, got {type(sample_rate_hz).__name__}."
        raise ContractValidationError(msg) if as_contract_error else AudioProcessingError(msg)
    if sample_rate_hz not in SUPPORTED_PROJECT_SAMPLE_RATES:
        msg = (
            f"sample_rate_hz must be one of {SUPPORTED_PROJECT_SAMPLE_RATES}, got {sample_rate_hz}."
        )
        raise ContractValidationError(msg) if as_contract_error else AudioProcessingError(msg)
    return sample_rate_hz


def _require_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AudioProcessingError(f"{field_name} must be a positive integer, got {value!r}.")
    return value


def _validate_audio_array(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(audio)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(f"Expected floating-point audio array, got dtype {arr.dtype!r}.")
    if arr.ndim not in (1, 2):
        raise AudioProcessingError(
            f"Expected 1D (frames,) or 2D (frames, channels) audio array, got {arr.ndim}D."
        )
    if arr.shape[0] <= 0:
        raise AudioProcessingError("Audio array must contain at least one sample frame.")
    if arr.ndim == 2 and arr.shape[1] < 1:
        raise AudioProcessingError("Audio channel count must be >= 1.")
    if not np.all(np.isfinite(arr)):
        raise AudioProcessingError("Audio array contains NaN or infinite sample values.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _sigmoid(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(logits, -60.0, 60.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Sample-Exact Streaming soundfile Decoding & Resampling
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Path | str, *, chunk_bytes: int = 1_048_576) -> str:
    """Compute and validate the SHA-256 hex digest of a file by streaming chunks."""
    _require_positive_int(chunk_bytes, "chunk_bytes")
    file_path = Path(path)
    if not file_path.is_file():
        raise AudioProcessingError(f"Audio or model file does not exist: {file_path}")
    hasher = hashlib.sha256()
    try:
        with file_path.open("rb") as handle:
            while True:
                block = handle.read(chunk_bytes)
                if not block:
                    break
                hasher.update(block)
    except OSError as err:
        raise AudioProcessingError(f"Failed to read file {file_path}: {err}") from err
    return validate_sha256(hasher.hexdigest(), field_name="source_sha256")


def resample_audio(
    audio: NDArray[np.float32],
    source_sample_rate_hz: int,
    target_sample_rate_hz: int,
) -> NDArray[np.float32]:
    """Resample 1D or 2D audio accurately using polyphase filtering to float32."""
    src_sr = _require_positive_int(source_sample_rate_hz, "source_sample_rate_hz")
    dst_sr = _require_positive_int(target_sample_rate_hz, "target_sample_rate_hz")
    arr = _validate_audio_array(audio)
    if src_sr == dst_sr:
        return arr

    divisor = math.gcd(dst_sr, src_sr)
    up = dst_sr // divisor
    down = src_sr // divisor

    arr_f64 = arr.astype(np.float64, copy=False)
    if max(up, down) <= _MAX_POLYPHASE_FACTOR:
        padtype = "line" if arr_f64.shape[0] > 1 else "mean"
        resampled = resample_poly(arr_f64, up, down, axis=0, padtype=padtype)
    else:
        target_frames = max(1, round(arr.shape[0] * dst_sr / src_sr))
        resampled = resample(arr_f64, target_frames, axis=0)

    out = np.ascontiguousarray(resampled, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise AudioProcessingError("Resampled audio contains non-finite values.")
    return out


def _downmix_multichannel_to_stereo(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    """Fold >2-channel audio deterministically to stereo float32 without clipping."""
    channels = int(audio.shape[1])
    if channels <= 2:
        return audio
    arr_f64 = audio.astype(np.float64, copy=False)
    inv_sqrt2 = math.sqrt(0.5)
    if channels == 3:
        # 3.0 layout: L(0), R(1), C(2)
        norm = 1.0 / (1.0 + inv_sqrt2)
        left = (arr_f64[:, 0] + inv_sqrt2 * arr_f64[:, 2]) * norm
        right = (arr_f64[:, 1] + inv_sqrt2 * arr_f64[:, 2]) * norm
    elif channels == 4:
        # Quad layout: L(0), R(1), Ls(2), Rs(3)
        norm = 1.0 / (1.0 + inv_sqrt2)
        left = (arr_f64[:, 0] + inv_sqrt2 * arr_f64[:, 2]) * norm
        right = (arr_f64[:, 1] + inv_sqrt2 * arr_f64[:, 3]) * norm
    elif channels == 5:
        # ITU-R BS.775 5.0 layout: L(0), R(1), C(2), Ls(3), Rs(4)
        norm = 1.0 / (1.0 + math.sqrt(2.0))
        left = (arr_f64[:, 0] + inv_sqrt2 * arr_f64[:, 2] + inv_sqrt2 * arr_f64[:, 3]) * norm
        right = (arr_f64[:, 1] + inv_sqrt2 * arr_f64[:, 2] + inv_sqrt2 * arr_f64[:, 4]) * norm
    elif channels == 6:
        # ITU-R BS.775 5.1 layout: L(0), R(1), C(2), LFE(3), Ls(4), Rs(5)
        norm = 1.0 / (1.0 + math.sqrt(2.0))
        left = (arr_f64[:, 0] + inv_sqrt2 * arr_f64[:, 2] + inv_sqrt2 * arr_f64[:, 4]) * norm
        right = (arr_f64[:, 1] + inv_sqrt2 * arr_f64[:, 2] + inv_sqrt2 * arr_f64[:, 5]) * norm
    elif channels == 7:
        # 6.1 layout: FL(0), FR(1), FC(2), LFE(3), BC(4), SL(5), SR(6)
        norm = 1.0 / (1.0 + 2.0 * inv_sqrt2 + 0.5)
        left = (
            arr_f64[:, 0]
            + inv_sqrt2 * arr_f64[:, 2]
            + 0.5 * arr_f64[:, 4]
            + inv_sqrt2 * arr_f64[:, 5]
        ) * norm
        right = (
            arr_f64[:, 1]
            + inv_sqrt2 * arr_f64[:, 2]
            + 0.5 * arr_f64[:, 4]
            + inv_sqrt2 * arr_f64[:, 6]
        ) * norm
    elif channels == 8:
        # 7.1 layout: FL(0), FR(1), FC(2), LFE(3), BL(4), BR(5), SL(6), SR(7)
        norm = 1.0 / (1.0 + 3.0 * inv_sqrt2)
        left = (
            arr_f64[:, 0]
            + inv_sqrt2 * arr_f64[:, 2]
            + inv_sqrt2 * arr_f64[:, 4]
            + inv_sqrt2 * arr_f64[:, 6]
        ) * norm
        right = (
            arr_f64[:, 1]
            + inv_sqrt2 * arr_f64[:, 2]
            + inv_sqrt2 * arr_f64[:, 5]
            + inv_sqrt2 * arr_f64[:, 7]
        ) * norm
    else:
        # Generic >8ch fallback: pair even/odd channels, sharing any trailing odd channel equally
        even_count = channels - (channels % 2)
        left_sum = np.sum(arr_f64[:, 0:even_count:2], axis=1)
        right_sum = np.sum(arr_f64[:, 1:even_count:2], axis=1)
        weight_total = float(even_count // 2)
        if channels % 2 == 1:
            left_sum = left_sum + inv_sqrt2 * arr_f64[:, -1]
            right_sum = right_sum + inv_sqrt2 * arr_f64[:, -1]
            weight_total += inv_sqrt2
        left = left_sum / weight_total
        right = right_sum / weight_total
    stereo = np.stack((left, right), axis=1)
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _probe_audio_stream_with_ffprobe(
    resolved_path: Path,
) -> tuple[int, int, str] | None:
    """Probe native (sample_rate, channels, codec_name) via LGPL ffprobe safely."""
    ffprobe_bin = find_bundled_executable("ffprobe") or shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels,codec_name",
        "-of",
        "json",
        f"file:{resolved_path}",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30.0)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    streams = parsed.get("streams") if isinstance(parsed, dict) else None
    if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
        return None
    stream0 = streams[0]
    try:
        native_sr = int(stream0["sample_rate"])
        native_ch = int(stream0["channels"])
    except (KeyError, TypeError, ValueError):
        return None
    if native_sr <= 0 or native_ch <= 0:
        return None
    codec_name = str(stream0.get("codec_name") or "FFMPEG").upper()
    return (native_sr, native_ch, codec_name)


def _decode_with_ffmpeg(
    file_path: Path,
    *,
    target_sample_rate_hz: int,
) -> tuple[tuple[NDArray[np.float32], int, str, str] | None, str | None]:
    """Decode formats unsupported by libsndfile (e.g. M4A/AAC/ALAC/MP4) via LGPL ffmpeg.

    Uses ``-protocol_whitelist file`` with ``file:<resolved_path>`` to prevent protocol
    injection on paths containing colons (e.g. ``12:30_mix.m4a``), probes native sample
    rate and channel count via ``ffprobe`` so source metadata stays accurate, and returns
    explicit stderr/timeout diagnostics when decoding fails.
    """
    ffmpeg_bin = find_bundled_executable("ffmpeg") or shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None, "LGPL ffmpeg executable not found"

    resolved_path = file_path.resolve()
    probed = _probe_audio_stream_with_ffprobe(resolved_path)
    if probed is not None:
        decode_sr, decode_ch, codec_subtype = probed
    else:
        decode_sr, decode_ch, codec_subtype = target_sample_rate_hz, 2, "FFMPEG_F32LE"

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "file",
        "-i",
        f"file:{resolved_path}",
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        str(decode_ch),
        "-ar",
        str(decode_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            check=False,
            timeout=120.0,
        )
    except subprocess.TimeoutExpired:
        return None, "ffmpeg decode timed out after 120s"
    except (OSError, subprocess.SubprocessError) as err:
        return None, f"ffmpeg invocation failed: {err}"

    if proc.returncode != 0:
        stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
        detail = stderr_text or f"exit code {proc.returncode}"
        return None, f"ffmpeg exited with code {proc.returncode}: {detail}"

    raw_bytes = proc.stdout
    frame_bytes = decode_ch * 4
    usable_bytes = len(raw_bytes) - (len(raw_bytes) % frame_bytes)
    if usable_bytes <= 0:
        stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
        detail = f" ({stderr_text})" if stderr_text else ""
        return None, f"ffmpeg produced zero audio samples{detail}"

    samples = np.frombuffer(raw_bytes[:usable_bytes], dtype="<f4").reshape(-1, decode_ch).copy()
    audio = np.ascontiguousarray(samples, dtype=np.float32)
    fmt = file_path.suffix.lstrip(".").upper() or "FFMPEG"
    return (audio, decode_sr, fmt, codec_subtype), None


def decode_audio_file(
    path: Path | str,
    *,
    target_sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    block_frames: int = 65_536,
) -> DecodedAudio:
    """Decode an audio file to standardized 44.1/48 kHz float32 without header trust.

    Streams frames via ``soundfile.SoundFile.read`` until EOF rather than relying on
    ``SoundFile.frames`` (which can be an estimate on compressed VBR formats),
    falls back to LGPL ``ffmpeg`` for containers unsupported by ``libsndfile``
    (such as ``.m4a`` / ``.aac`` / ALAC / ``.stem.m4a``), downmixes ``>2ch``
    surround files cleanly to stereo, computes the exact SHA-256 digest of the raw
    source bytes, and resamples via polyphase filtering when the source rate differs
    from ``target_sample_rate_hz``.
    """
    target_sr = _require_project_sample_rate(target_sample_rate_hz, as_contract_error=False)
    chunk_len = _require_positive_int(block_frames, "block_frames")
    file_path = Path(path)
    if not file_path.is_file():
        raise AudioProcessingError(f"Audio file does not exist: {file_path}")

    source_sha256 = compute_file_sha256(file_path)

    chunks: list[NDArray[np.float32]] = []
    raw_audio: NDArray[np.float32] | None = None
    source_sr = target_sr
    source_format = ""
    source_subtype = ""
    try:
        with soundfile.SoundFile(str(file_path), mode="r") as sf_handle:
            source_sr = int(sf_handle.samplerate)
            source_format = str(sf_handle.format)
            source_subtype = str(sf_handle.subtype)
            if source_sr <= 0:
                raise AudioProcessingError(
                    f"Decoded file {file_path} reported invalid sample rate {source_sr}."
                )
            while True:
                block = sf_handle.read(frames=chunk_len, dtype="float32", always_2d=True)
                block_arr = np.asarray(block, dtype=np.float32)
                if block_arr.shape[0] == 0:
                    break
                chunks.append(block_arr)
    except AudioProcessingError:
        raise
    except (soundfile.LibsndfileError, OSError, RuntimeError, ValueError) as err:
        ff_decoded, ff_error = _decode_with_ffmpeg(file_path, target_sample_rate_hz=target_sr)
        if ff_decoded is None:
            detail = f"; ffmpeg fallback failed: {ff_error}" if ff_error else ""
            raise AudioProcessingError(
                f"Failed to decode audio file {file_path}: {err}{detail}"
            ) from err
        raw_audio, source_sr, source_format, source_subtype = ff_decoded

    if raw_audio is None:
        if not chunks:
            raise AudioProcessingError(f"Decoded audio file {file_path} contains zero frames.")
        raw_audio = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)

    if raw_audio.ndim != 2 or raw_audio.shape[0] <= 0 or raw_audio.shape[1] <= 0:
        raise AudioProcessingError(
            f"Decoded audio file {file_path} produced invalid shape {raw_audio.shape}."
        )
    if not np.all(np.isfinite(raw_audio)):
        raise AudioProcessingError(
            f"Decoded audio file {file_path} contains NaN or infinite sample values."
        )

    if raw_audio.shape[1] > 2:
        raw_audio = _downmix_multichannel_to_stereo(raw_audio)

    source_frames = int(raw_audio.shape[0])
    standardized = (
        raw_audio if source_sr == target_sr else resample_audio(raw_audio, source_sr, target_sr)
    )
    total_frames = int(standardized.shape[0])
    channels = int(standardized.shape[1])

    return DecodedAudio(
        audio=standardized,
        sample_rate_hz=target_sr,
        source_sample_rate_hz=source_sr,
        source_frames=source_frames,
        total_frames=total_frames,
        channels=channels,
        duration_seconds=total_frames / target_sr,
        source_sha256=source_sha256,
        source_format=source_format,
        source_subtype=source_subtype,
    )


# ---------------------------------------------------------------------------
# 2. CPJKU/beat_this 22,050 Hz / 50 FPS Log-Mel Spectrogram Extraction
# ---------------------------------------------------------------------------


def _hz_to_slaney_mel(freq_hz: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1_000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if freq_hz >= min_log_hz:
        return min_log_mel + math.log(freq_hz / min_log_hz) / logstep
    return freq_hz / f_sp


def _slaney_mel_to_hz(mel: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1_000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if mel >= min_log_mel:
        return min_log_hz * math.exp(logstep * (mel - min_log_mel))
    return f_sp * mel


@functools.lru_cache(maxsize=8)
def slaney_mel_filterbank(
    sample_rate_hz: int = BEAT_THIS_SAMPLE_RATE_HZ,
    n_fft: int = BEAT_THIS_N_FFT,
    n_mels: int = BEAT_THIS_N_MELS,
    f_min_hz: float = BEAT_THIS_F_MIN_HZ,
    f_max_hz: float = BEAT_THIS_F_MAX_HZ,
) -> NDArray[np.float64]:
    """Build a Slaney-scale, area-normalized mel filterbank of shape (n_freqs, n_mels)."""
    n_freqs = (n_fft // 2) + 1
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)

    mel_min = _hz_to_slaney_mel(f_min_hz)
    mel_max = _hz_to_slaney_mel(f_max_hz)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_points = np.array([_slaney_mel_to_hz(float(m)) for m in mel_points], dtype=np.float64)

    fb = np.zeros((n_freqs, n_mels), dtype=np.float64)
    for mel_idx in range(n_mels):
        f_left = float(hz_points[mel_idx])
        f_center = float(hz_points[mel_idx + 1])
        f_right = float(hz_points[mel_idx + 2])

        lower_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-12)
        upper_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-12)
        triangle = np.maximum(0.0, np.minimum(lower_slope, upper_slope))
        enorm = 2.0 / max(f_right - f_left, 1e-12)
        fb[:, mel_idx] = triangle * enorm

    fb.setflags(write=False)
    return fb


def extract_beat_this_log_mel(
    audio: NDArray[np.float32],
    sample_rate_hz: int,
) -> NDArray[np.float32]:
    """Extract CPJKU/beat_this log-mel spectrogram at 22,050 Hz / 50 FPS.

    Matches the official CPJKU/beat_this preprocessing parameters:
    - Monophonic downmix resampled to 22,050 Hz.
    - Centered STFT with ``n_fft=1024``, ``hop_length=441`` (50.0 FPS), periodic Hann
      window, magnitude spectrum (``power=1``), ``1/sqrt(n_fft)`` frame normalization.
    - 128 Slaney mel bands spanning 30-11,000 Hz.
    - Logarithmic compression ``ln(1 + 1000 * x)``.

    Returns a C-contiguous ``float32`` array of shape ``(time_frames, 128)``.
    """
    src_sr = _require_positive_int(sample_rate_hz, "sample_rate_hz")
    arr = _validate_audio_array(audio)

    mono_f64: NDArray[np.float64]
    if arr.ndim == 2:
        mono_f64 = np.mean(arr, axis=1, dtype=np.float64)
    else:
        mono_f64 = arr.astype(np.float64, copy=False)

    # Remove DC offset BEFORE resampling so polyphase boundary filters never see a DC step
    if mono_f64.shape[0] > 0:
        mono_f64 = mono_f64 - float(np.mean(mono_f64))
    mono_f32 = np.ascontiguousarray(mono_f64, dtype=np.float32)

    mono_22k = (
        mono_f32
        if src_sr == BEAT_THIS_SAMPLE_RATE_HZ
        else resample_audio(mono_f32, src_sr, BEAT_THIS_SAMPLE_RATE_HZ)
    )
    signal = mono_22k.astype(np.float64, copy=False)
    if signal.shape[0] > 0:
        signal = signal - float(np.mean(signal))

    pad = BEAT_THIS_N_FFT // 2
    if signal.shape[0] > pad:
        padded = np.pad(signal, (pad, pad), mode="reflect")
    else:
        padded = np.pad(signal, (pad, pad), mode="constant")

    num_frames = 1 + ((padded.shape[0] - BEAT_THIS_N_FFT) // BEAT_THIS_HOP_LENGTH)
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(num_frames, BEAT_THIS_N_FFT),
        strides=(BEAT_THIS_HOP_LENGTH * stride, stride),
        writeable=False,
    )

    # Periodic Hann window matching torch.hann_window(1024, periodic=True)
    window = np.hanning(BEAT_THIS_N_FFT + 1)[:-1]
    windowed = frames * window[np.newaxis, :]
    magnitude = np.abs(np.fft.rfft(windowed, axis=-1)) / math.sqrt(float(BEAT_THIS_N_FFT))

    filterbank = slaney_mel_filterbank()
    mel = np.matmul(magnitude, filterbank)
    log_mel = np.log1p(np.maximum(mel, 0.0) * BEAT_THIS_LOG_MULTIPLIER)
    return np.ascontiguousarray(log_mel, dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. Shift-Tolerant Peak-Picking Decoder (No DBN Metrical Rigidity)
# ---------------------------------------------------------------------------


def _pick_shift_tolerant_peaks(
    logits: NDArray[np.float32],
    *,
    fps: float,
    logit_threshold: float,
    peak_window_frames: int,
    min_peak_distance_frames: int,
) -> tuple[list[float], list[float]]:
    """Extract shift-tolerant local maxima with plateau deduplication and parabolic refinement."""
    num_frames = int(logits.shape[0])
    if num_frames == 0:
        return [], []

    scores = logits.astype(np.float64, copy=False)
    probs = _sigmoid(scores)

    window = max(1, int(peak_window_frames))
    if window % 2 == 0:
        window += 1
    local_max = maximum_filter1d(scores, size=window, mode="nearest")
    raw_indices = np.flatnonzero((scores > logit_threshold) & (scores >= local_max - 1e-12))
    if raw_indices.size == 0:
        return [], []

    # Group contiguous plateaus or peaks closer than min_peak_distance_frames
    clusters: list[list[int]] = [[int(raw_indices[0])]]
    for raw_idx in raw_indices[1:]:
        idx_int = int(raw_idx)
        if idx_int - clusters[-1][-1] <= min_peak_distance_frames:
            clusters[-1].append(idx_int)
        else:
            clusters.append([idx_int])

    peak_times: list[float] = []
    peak_confs: list[float] = []
    max_frame_idx = float(num_frames - 1)

    for cluster in clusters:
        cluster_scores = np.array([scores[i] for i in cluster], dtype=np.float64)
        max_score = float(np.max(cluster_scores))
        top_members = [i for i in cluster if scores[i] >= max_score - 1e-9]

        if len(top_members) > 1:
            # Flat-top plateau deduplication (centroid of equal peak frames)
            refined_frame = float(np.mean(top_members))
            peak_idx = top_members[len(top_members) // 2]
        else:
            peak_idx = top_members[0]
            delta = 0.0
            if 0 < peak_idx < num_frames - 1:
                y_prev = float(probs[peak_idx - 1])
                y_curr = float(probs[peak_idx])
                y_next = float(probs[peak_idx + 1])
                denom = y_prev - (2.0 * y_curr) + y_next
                if denom < -1e-12:
                    raw_delta = 0.5 * (y_prev - y_next) / denom
                    delta = max(-0.5, min(0.5, raw_delta))
            refined_frame = float(peak_idx) + delta

        refined_frame = max(0.0, min(max_frame_idx, refined_frame))
        time_sec = refined_frame / fps
        conf = float(np.clip(probs[peak_idx], 0.0, 1.0))

        # Guarantee strict temporal increase after refinement
        if peak_times and time_sec <= peak_times[-1]:
            if conf > peak_confs[-1]:
                peak_times[-1] = time_sec
                peak_confs[-1] = conf
        else:
            peak_times.append(time_sec)
            peak_confs.append(conf)

    return peak_times, peak_confs


def decode_beat_activations(
    activations: BeatActivations,
    *,
    logit_threshold: float = 0.0,
    peak_window_frames: int = BEAT_THIS_PEAK_WINDOW_FRAMES,
    min_peak_distance_frames: int = 3,
    max_downbeat_snap_seconds: float = 0.15,
) -> DecodedBeatEvents:
    """Decode 50 FPS beat and downbeat logits using minimal shift-tolerant peak picking.

    Follows CPJKU/beat_this minimal postprocessing (without DBN metrical rigidity):
    1. Independent 7-frame local-maximum peak picking on beat and downbeat logits.
    2. Plateau deduplication and parabolic sub-frame timing refinement.
    3. Snapping each detected downbeat to its nearest beat peak without forcing
       constant tempo or fixed bar lengths.
    """
    if isinstance(logit_threshold, bool) or not isinstance(logit_threshold, (int, float)):
        raise AudioProcessingError("logit_threshold must be a finite float.")
    if not math.isfinite(logit_threshold):
        raise AudioProcessingError("logit_threshold must be finite.")
    _require_positive_int(peak_window_frames, "peak_window_frames")
    _require_positive_int(min_peak_distance_frames, "min_peak_distance_frames")
    if (
        isinstance(max_downbeat_snap_seconds, bool)
        or not isinstance(max_downbeat_snap_seconds, (int, float))
        or not math.isfinite(max_downbeat_snap_seconds)
        or max_downbeat_snap_seconds <= 0.0
    ):
        raise AudioProcessingError("max_downbeat_snap_seconds must be a positive finite float.")

    beat_times, beat_confs = _pick_shift_tolerant_peaks(
        activations.beat_logits,
        fps=activations.fps,
        logit_threshold=float(logit_threshold),
        peak_window_frames=peak_window_frames,
        min_peak_distance_frames=min_peak_distance_frames,
    )
    db_times, db_confs = _pick_shift_tolerant_peaks(
        activations.downbeat_logits,
        fps=activations.fps,
        logit_threshold=float(logit_threshold),
        peak_window_frames=peak_window_frames,
        min_peak_distance_frames=min_peak_distance_frames,
    )

    if not beat_times and db_times:
        return DecodedBeatEvents(
            beat_times_seconds=tuple(db_times),
            beat_confidences=tuple(db_confs),
            downbeat_indices=tuple(range(len(db_times))),
            downbeat_confidences=tuple(db_confs),
        )

    if not beat_times:
        return DecodedBeatEvents(
            beat_times_seconds=(),
            beat_confidences=(),
            downbeat_indices=(),
            downbeat_confidences=(),
        )

    beat_arr = np.asarray(beat_times, dtype=np.float64)
    snapped: dict[int, float] = {}
    for db_time, db_conf in zip(db_times, db_confs, strict=True):
        nearest_idx = int(np.argmin(np.abs(beat_arr - db_time)))
        if abs(float(beat_arr[nearest_idx]) - db_time) <= max_downbeat_snap_seconds:
            prev_conf = snapped.get(nearest_idx, -1.0)
            if db_conf > prev_conf:
                snapped[nearest_idx] = db_conf

    sorted_db_indices = sorted(snapped.keys())
    return DecodedBeatEvents(
        beat_times_seconds=tuple(beat_times),
        beat_confidences=tuple(beat_confs),
        downbeat_indices=tuple(sorted_db_indices),
        downbeat_confidences=tuple(snapped[idx] for idx in sorted_db_indices),
    )


def estimate_dsp_beat_activations(
    log_mel: NDArray[np.float32],
    *,
    fps: float = BEAT_THIS_FPS,
) -> BeatActivations:
    """Deterministic spectral-flux beat & downbeat logit estimator on 50 FPS log-mel.

    Operates directly on the CPJKU/beat_this ``(T, 128)`` log-mel representation without
    global constant-tempo assumptions, supporting variable-tempo tracks and pickup fills
    preceding Bar 1.
    """
    mel = np.asarray(log_mel)
    if mel.ndim != 2 or mel.shape[1] != BEAT_THIS_N_MELS:
        raise AudioProcessingError(
            f"Expected log_mel of shape (T, {BEAT_THIS_N_MELS}), got {mel.shape}."
        )
    if not np.all(np.isfinite(mel)):
        raise AudioProcessingError("log_mel contains non-finite values.")

    num_frames = int(mel.shape[0])
    if num_frames == 0:
        empty = np.zeros(0, dtype=np.float32)
        return BeatActivations(beat_logits=empty, downbeat_logits=empty, fps=fps)

    mel_f64 = mel.astype(np.float64, copy=False)
    # Prepend zeros so an attack right at frame 0 (t=0.0s) retains full spectral flux
    zeros_first = np.zeros((1, BEAT_THIS_N_MELS), dtype=np.float64)
    flux = np.maximum(0.0, np.diff(mel_f64, axis=0, prepend=zeros_first))

    onset_all = np.mean(flux, axis=1)
    # Bins 0..13 span ~30-420 Hz (kick fundamental & sub-bass weight for Bar-1 detection)
    onset_low = np.mean(flux[:, :14], axis=1)

    peak_all = float(np.max(onset_all))
    if peak_all < 1e-6:
        silent = np.full(num_frames, -10.0, dtype=np.float32)
        return BeatActivations(beat_logits=silent, downbeat_logits=silent.copy(), fps=fps)

    # Adaptive local baseline subtraction (~0.42 s) to isolate crisp percussive transients
    baseline_win = min(num_frames, max(3, round(0.42 * fps)))
    baseline_all = uniform_filter1d(onset_all, size=baseline_win, mode="nearest")
    novelty_all = np.maximum(0.0, onset_all - (0.85 * baseline_all))

    baseline_low = uniform_filter1d(onset_low, size=baseline_win, mode="nearest")
    novelty_low = np.maximum(0.0, onset_low - (0.85 * baseline_low))

    # Mild 3-tap symmetric smoothing preserving exact peak location for parabolic refinement
    if num_frames >= 3:
        kernel = np.array([0.15, 0.70, 0.15], dtype=np.float64)
        novelty_all = np.convolve(novelty_all, kernel, mode="same")
        novelty_low = np.convolve(novelty_low, kernel, mode="same")

    max_novelty = float(np.max(novelty_all))
    if max_novelty < 1e-6:
        silent = np.full(num_frames, -10.0, dtype=np.float32)
        return BeatActivations(beat_logits=silent, downbeat_logits=silent.copy(), fps=fps)

    local_win = min(num_frames, max(7, round(2.0 * fps)))
    local_scale = maximum_filter1d(novelty_all, size=local_win, mode="nearest")
    scale = np.maximum(local_scale, 0.12 * max_novelty)
    norm_beat = novelty_all / (scale + 1e-12)

    beat_logits_f64 = np.clip((norm_beat - 0.35) * 10.0, -12.0, 12.0)

    # Identify candidate beat peak frames to compute Bar-1 / downbeat accent logits
    peak_win = BEAT_THIS_PEAK_WINDOW_FRAMES
    beat_local_max = maximum_filter1d(beat_logits_f64, size=peak_win, mode="nearest")
    cand_raw = np.flatnonzero((beat_logits_f64 > 0.0) & (beat_logits_f64 >= beat_local_max - 1e-12))

    # Deduplicate adjacent candidate frames
    beat_frames: list[int] = []
    for raw_idx in cand_raw:
        idx_int = int(raw_idx)
        if beat_frames and (idx_int - beat_frames[-1]) <= 3:
            if beat_logits_f64[idx_int] > beat_logits_f64[beat_frames[-1]]:
                beat_frames[-1] = idx_int
        else:
            beat_frames.append(idx_int)

    downbeat_logits_f64 = np.full(num_frames, -6.0, dtype=np.float64)
    if len(beat_frames) >= 2:
        low_vals = np.array([novelty_low[i] for i in beat_frames], dtype=np.float64)
        all_vals = np.array([novelty_all[i] for i in beat_frames], dtype=np.float64)

        low_max = float(np.max(low_vals))
        all_max = float(np.max(all_vals))
        low_norm = low_vals / (low_max + 1e-12) if low_max > 1e-6 else np.zeros_like(low_vals)
        all_norm = all_vals / (all_max + 1e-12) if all_max > 1e-6 else np.zeros_like(all_vals)
        accents = (0.75 * low_norm) + (0.25 * all_norm)

        p50 = float(np.median(accents))
        p90 = float(np.percentile(accents, 90))
        low_p90 = float(np.percentile(low_norm, 90))

        if p90 > p50 * 1.25 and (p90 - p50) > 0.08:
            # Clear accented downbeats (kick/bass emphasis or non-kick pickups before Bar 1)
            db_thresh = 0.5 * (p50 + p90)
            span = max(p90 - db_thresh, 0.05)
            for frame_idx, accent in zip(beat_frames, accents, strict=True):
                if accent >= db_thresh:
                    logit_val = min(10.0, 1.5 + 4.5 * ((float(accent) - db_thresh) / span))
                    downbeat_logits_f64[frame_idx] = logit_val
        elif low_p90 > 0.25:
            # Uniform 4-on-the-floor kick body, possibly preceded by non-kick pickup hits
            first_kick_pos = next(
                (i for i, val in enumerate(low_norm) if float(val) >= 0.40 * low_p90),
                0,
            )
            for pos in range(first_kick_pos, len(beat_frames), 4):
                downbeat_logits_f64[beat_frames[pos]] = 3.0

    return BeatActivations(
        beat_logits=np.ascontiguousarray(beat_logits_f64, dtype=np.float32),
        downbeat_logits=np.ascontiguousarray(downbeat_logits_f64, dtype=np.float32),
        fps=fps,
    )


# ---------------------------------------------------------------------------
# 4. BeatGrid Construction, BPM Range-Folding, and Grid Multipliers
# ---------------------------------------------------------------------------


def _infer_beats_per_bar(downbeat_indices: Sequence[int]) -> int:
    if len(downbeat_indices) < 2:
        return 4
    spans = [
        downbeat_indices[i + 1] - downbeat_indices[i]
        for i in range(len(downbeat_indices) - 1)
        if 1 <= (downbeat_indices[i + 1] - downbeat_indices[i]) <= 16
    ]
    if not spans:
        return 4
    counts: dict[int, int] = {}
    for span in spans:
        counts[span] = counts.get(span, 0) + 1
    # Prefer the most frequent span; break ties in favor of 4/4, then smaller common meter
    return max(counts.keys(), key=lambda s: (counts[s], s == 4, -s))


def _estimate_tempo_and_variability(beat_times: Sequence[float]) -> tuple[float, bool]:
    if len(beat_times) < 2:
        return _DEFAULT_FALLBACK_BPM, False

    intervals = np.diff(np.asarray(beat_times, dtype=np.float64))
    positive = intervals[intervals > 1e-6]
    if positive.size == 0:
        return _DEFAULT_FALLBACK_BPM, False

    median_ibi = float(np.median(positive))
    # Filter extreme breakdown/silence gaps when assessing nominal tempo & tempo drift
    valid = positive[(positive >= 0.5 * median_ibi) & (positive <= 2.0 * median_ibi)]
    if valid.size == 0:
        valid = positive

    nominal_ibi = float(np.median(valid))
    nominal_bpm = 60.0 / nominal_ibi

    is_variable = False
    if valid.size >= 4:
        mean_ibi = float(np.mean(valid))
        std_ibi = float(np.std(valid))
        cv = std_ibi / max(mean_ibi, 1e-9)
        p10 = float(np.percentile(valid, 10))
        p90 = float(np.percentile(valid, 90))
        rel_spread = (p90 - p10) / max(nominal_ibi, 1e-9)
        is_variable = (cv > 0.025) or (rel_spread > 0.05)

    return nominal_bpm, is_variable


def _validate_beats_per_bar(beats_per_bar: int) -> int:
    if isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, int):
        raise ContractValidationError(
            f"beats_per_bar must be an integer, got {type(beats_per_bar).__name__}."
        )
    if not (1 <= beats_per_bar <= 16):
        raise ContractValidationError(
            f"beats_per_bar must be between 1 and 16, got {beats_per_bar}."
        )
    return beats_per_bar


def _assign_metrical_markers(
    sample_frames: Sequence[int],
    confidences: Sequence[float],
    *,
    sample_rate_hz: int,
    total_frames: int,
    beats_per_bar: int,
    downbeat_indices: Sequence[int],
) -> tuple[tuple[BeatMarker, ...], int]:
    """Build strictly valid BeatMarker tuple and first_downbeat_frame for BeatGrid."""
    beats_per_bar = _validate_beats_per_bar(beats_per_bar)
    if not sample_frames:
        return (), 0

    cleaned_frames: list[int] = []
    cleaned_confs: list[float] = []
    index_remap: dict[int, int] = {}

    for orig_idx, (frame, conf) in enumerate(zip(sample_frames, confidences, strict=True)):
        clamped_frame = max(0, min(total_frames - 1, int(frame)))
        clamped_conf = float(min(1.0, max(0.0, conf)))
        if cleaned_frames and clamped_frame <= cleaned_frames[-1]:
            if clamped_conf > cleaned_confs[-1]:
                cleaned_confs[-1] = clamped_conf
            index_remap[orig_idx] = len(cleaned_frames) - 1
            continue
        index_remap[orig_idx] = len(cleaned_frames)
        cleaned_frames.append(clamped_frame)
        cleaned_confs.append(clamped_conf)

    count = len(cleaned_frames)
    if count == 0:
        return (), 0

    if beats_per_bar == 1:
        markers = tuple(
            BeatMarker(
                time_seconds=frame / sample_rate_hz,
                sample_frame=frame,
                beat_in_bar=1,
                bar_index=idx,
                is_downbeat=True,
                confidence=conf,
            )
            for idx, (frame, conf) in enumerate(zip(cleaned_frames, cleaned_confs, strict=True))
        )
        return markers, cleaned_frames[0]

    remapped_dbs = sorted({index_remap[idx] for idx in downbeat_indices if idx in index_remap})
    if not remapped_dbs:
        remapped_dbs = list(range(0, count, beats_per_bar))

    # Backfill full pre-Bar-1 bars whenever >= beats_per_bar pickup beats precede the first
    # downbeat so every bar has valid 1..beats_per_bar numbering with zero duplicate beat_in_bar.
    if remapped_dbs[0] >= beats_per_bar:
        first_orig_db = remapped_dbs[0]
        backfilled = list(range(first_orig_db % beats_per_bar, first_orig_db, beats_per_bar))
        remapped_dbs = backfilled + remapped_dbs

    first_db_idx = remapped_dbs[0]
    db_set = set(remapped_dbs)
    first_downbeat_frame = cleaned_frames[first_db_idx]

    markers_list: list[BeatMarker] = []
    current_bar = 1 if first_db_idx > 0 else 0
    pos_in_bar = 1

    for idx, (frame, conf) in enumerate(zip(cleaned_frames, cleaned_confs, strict=True)):
        if idx < first_db_idx:
            distance_to_bar1 = first_db_idx - idx
            beat_in_bar = beats_per_bar - distance_to_bar1 + 1
            bar_index = 0
            is_downbeat = False
        elif idx == first_db_idx:
            beat_in_bar = 1
            pos_in_bar = 1
            bar_index = current_bar
            is_downbeat = True
        elif idx in db_set:
            current_bar += 1
            beat_in_bar = 1
            pos_in_bar = 1
            bar_index = current_bar
            is_downbeat = True
        else:
            pos_in_bar += 1
            beat_in_bar = min(pos_in_bar, beats_per_bar)
            bar_index = current_bar
            is_downbeat = False

        markers_list.append(
            BeatMarker(
                time_seconds=frame / sample_rate_hz,
                sample_frame=frame,
                beat_in_bar=beat_in_bar,
                bar_index=bar_index,
                is_downbeat=is_downbeat,
                confidence=conf,
            )
        )

    return tuple(markers_list), first_downbeat_frame


def fold_bpm_to_preset(bpm: float, preset: BpmRangePreset) -> tuple[float, int]:
    """Fold a positive BPM by powers of two into the genre preset's octave range.

    Returns ``(folded_bpm, octave_shift)`` satisfying
    ``folded_bpm == bpm * (2 ** octave_shift)`` and ``low <= folded_bpm <= high``.
    """
    if (
        isinstance(bpm, bool)
        or not isinstance(bpm, (int, float))
        or not math.isfinite(bpm)
        or bpm <= 0.0
    ):
        raise ContractValidationError(f"bpm must be a positive finite number, got {bpm!r}.")
    if not isinstance(preset, BpmRangePreset):
        raise ContractValidationError(f"preset must be a BpmRangePreset, got {preset!r}.")

    low, high = BPM_RANGE_PRESET_BOUNDS[preset]
    folded = float(bpm)
    octave_shift = 0
    while folded < low:
        folded *= 2.0
        octave_shift += 1
    while folded > high:
        folded /= 2.0
        octave_shift -= 1
    return folded, octave_shift


def _find_anchor_beat_index(beats: Sequence[BeatMarker]) -> int:
    for idx, beat in enumerate(beats):
        if beat.is_downbeat:
            return idx
    return 0


def _transform_beat_grid_unchecked(
    grid: BeatGrid,
    mult: GridMultiplier,
    new_bpm: float,
) -> BeatGrid:
    """Apply a multiplier's beat-density transformation and build a valid BeatGrid."""
    beats = grid.beats
    if not beats:
        return BeatGrid(
            sample_rate_hz=grid.sample_rate_hz,
            total_frames=grid.total_frames,
            nominal_bpm=new_bpm,
            beats=(),
            beats_per_bar=grid.beats_per_bar,
            first_downbeat_frame=grid.first_downbeat_frame,
            slip_offset_frames=grid.slip_offset_frames,
            range_preset=grid.range_preset,
            is_variable_tempo=grid.is_variable_tempo,
        )

    sr = grid.sample_rate_hz
    total_frames = grid.total_frames
    anchor_idx = _find_anchor_beat_index(beats)

    new_frames: list[int] = []
    new_confs: list[float] = []
    new_anchor_pos = 0

    if mult is GridMultiplier.DOUBLE:
        for idx, beat in enumerate(beats):
            if idx == anchor_idx:
                new_anchor_pos = len(new_frames)
            new_frames.append(beat.sample_frame)
            new_confs.append(beat.confidence)

            if idx + 1 < len(beats):
                nxt = beats[idx + 1]
                mid_time = 0.5 * (beat.time_seconds + nxt.time_seconds)
                mid_frame = round(mid_time * sr)
                if beat.sample_frame < mid_frame < nxt.sample_frame and mid_frame < total_frames:
                    new_frames.append(mid_frame)
                    new_confs.append(0.5 * (beat.confidence + nxt.confidence))

        # Extrapolate one trailing half-beat so (/2 -> x2) and (x2 -> /2) round-trip cleanly
        last_beat = beats[-1]
        if len(beats) >= 2:
            step_seconds = 0.5 * (last_beat.time_seconds - beats[-2].time_seconds)
        else:
            step_seconds = 0.5 * (60.0 / grid.nominal_bpm)
        trailing_frame = round((last_beat.time_seconds + step_seconds) * sr)
        if last_beat.sample_frame < trailing_frame < total_frames:
            new_frames.append(trailing_frame)
            new_confs.append(last_beat.confidence)

    elif mult is GridMultiplier.HALF:
        for idx, beat in enumerate(beats):
            if (idx - anchor_idx) % 2 == 0:
                if idx == anchor_idx:
                    new_anchor_pos = len(new_frames)
                new_frames.append(beat.sample_frame)
                new_confs.append(beat.confidence)

    else:
        # /3x2: 3 original beats map to 2 new beats anchored at u = 0 (anchor_idx)
        # New beat k sits at continuous original beat coordinate u = 1.5 * k.
        times = np.array([b.time_seconds for b in beats], dtype=np.float64)
        confs = np.array([b.confidence for b in beats], dtype=np.float64)
        num_orig = len(beats)
        u_min = -anchor_idx
        u_max = (num_orig - 1) - anchor_idx

        k_min = math.ceil(u_min / 1.5)
        k_max = math.floor(u_max / 1.5)

        for k in range(k_min, k_max + 1):
            u = 1.5 * k
            orig_pos = float(anchor_idx) + u
            low_idx = math.floor(orig_pos)
            high_idx = min(num_orig - 1, math.ceil(orig_pos))
            frac = orig_pos - low_idx

            if low_idx == high_idx or frac <= 1e-12:
                interp_time = float(times[low_idx])
                interp_conf = float(confs[low_idx])
                frame = beats[low_idx].sample_frame
            else:
                interp_time = ((1.0 - frac) * float(times[low_idx])) + (
                    frac * float(times[high_idx])
                )
                interp_conf = ((1.0 - frac) * float(confs[low_idx])) + (
                    frac * float(confs[high_idx])
                )
                frame = round(interp_time * sr)

            if frame < 0 or frame >= total_frames:
                continue
            if new_frames and frame <= new_frames[-1]:
                continue
            if k == 0:
                new_anchor_pos = len(new_frames)
            new_frames.append(frame)
            new_confs.append(interp_conf)

    first_pre_db = new_anchor_pos % grid.beats_per_bar
    downbeat_indices = tuple(range(first_pre_db, len(new_frames), grid.beats_per_bar))
    markers, first_db_frame = _assign_metrical_markers(
        new_frames,
        new_confs,
        sample_rate_hz=sr,
        total_frames=total_frames,
        beats_per_bar=grid.beats_per_bar,
        downbeat_indices=downbeat_indices,
    )

    return BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=new_bpm,
        beats=markers,
        beats_per_bar=grid.beats_per_bar,
        first_downbeat_frame=first_db_frame,
        slip_offset_frames=grid.slip_offset_frames,
        range_preset=grid.range_preset,
        is_variable_tempo=grid.is_variable_tempo,
    )


def apply_grid_multiplier(
    grid: BeatGrid,
    multiplier: GridMultiplier | str,
) -> BeatGrid:
    """Transform a BeatGrid by ``x2``, ``/2``, or ``/3x2`` while preserving all invariants.

    Anchors the transformation to Bar-1 Beat 1 (``first_downbeat_frame``) so downbeat
    phase stays locked across interpolations, decimations, and triplet rescalings.
    Raises ``ContractValidationError`` if the resulting ``nominal_bpm`` falls outside
    ``[MIN_BPM, MAX_BPM]``.
    """
    if not isinstance(grid, BeatGrid):
        raise ContractValidationError(f"grid must be a BeatGrid, got {type(grid).__name__}.")
    mult = GridMultiplier.parse(multiplier)

    new_bpm = grid.nominal_bpm * mult.factor
    if not (MIN_BPM <= new_bpm <= MAX_BPM):
        raise ContractValidationError(
            f"Applying grid multiplier {mult.value!r} to {grid.nominal_bpm:.2f} BPM "
            f"yields {new_bpm:.2f} BPM, outside [{MIN_BPM}, {MAX_BPM}]."
        )

    return _transform_beat_grid_unchecked(grid, mult, new_bpm)


def fold_beat_grid_to_preset(grid: BeatGrid, preset: BpmRangePreset) -> BeatGrid:
    """Fold a BeatGrid's tempo and beat markers into ``preset`` (70-140 or 90-180 BPM)."""
    if not isinstance(grid, BeatGrid):
        raise ContractValidationError(f"grid must be a BeatGrid, got {type(grid).__name__}.")
    _, octave_shift = fold_bpm_to_preset(grid.nominal_bpm, preset)

    transformed = grid
    if octave_shift > 0:
        for _ in range(octave_shift):
            transformed = apply_grid_multiplier(transformed, GridMultiplier.DOUBLE)
    elif octave_shift < 0:
        for _ in range(-octave_shift):
            transformed = apply_grid_multiplier(transformed, GridMultiplier.HALF)

    if transformed.range_preset is preset:
        return transformed
    return BeatGrid(
        sample_rate_hz=transformed.sample_rate_hz,
        total_frames=transformed.total_frames,
        nominal_bpm=transformed.nominal_bpm,
        beats=transformed.beats,
        beats_per_bar=transformed.beats_per_bar,
        first_downbeat_frame=transformed.first_downbeat_frame,
        slip_offset_frames=transformed.slip_offset_frames,
        range_preset=preset,
        is_variable_tempo=transformed.is_variable_tempo,
    )


def build_beat_grid_from_events(
    events: DecodedBeatEvents,
    *,
    sample_rate_hz: int,
    total_frames: int,
    preset: BpmRangePreset = BpmRangePreset.BPM_70_140,
    beats_per_bar: int | None = None,
) -> BeatGrid:
    """Construct a contract-validated, range-folded BeatGrid from decoded peak events."""
    sr = _require_project_sample_rate(sample_rate_hz, as_contract_error=True)
    if isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames <= 0:
        raise ContractValidationError(f"total_frames must be > 0, got {total_frames!r}.")
    if not isinstance(preset, BpmRangePreset):
        raise ContractValidationError(f"preset must be a BpmRangePreset, got {preset!r}.")
    validated_bpb: int | None = (
        None if beats_per_bar is None else _validate_beats_per_bar(beats_per_bar)
    )

    if not events.beat_times_seconds:
        default_bpm, _ = fold_bpm_to_preset(_DEFAULT_FALLBACK_BPM, preset)
        return BeatGrid(
            sample_rate_hz=sr,
            total_frames=total_frames,
            nominal_bpm=default_bpm,
            beats=(),
            beats_per_bar=4 if validated_bpb is None else validated_bpb,
            first_downbeat_frame=0,
            slip_offset_frames=0,
            range_preset=preset,
            is_variable_tempo=False,
        )

    # Filter any events that map at or beyond total_frames while remapping downbeat indices
    in_bounds_frames: list[int] = []
    in_bounds_times: list[float] = []
    in_bounds_confs: list[float] = []
    old_to_new: dict[int, int] = {}

    for old_idx, (t_sec, conf) in enumerate(
        zip(events.beat_times_seconds, events.beat_confidences, strict=True)
    ):
        frame = round(t_sec * sr)
        if frame < 0 or frame >= total_frames:
            continue
        if in_bounds_frames and frame <= in_bounds_frames[-1]:
            if conf > in_bounds_confs[-1]:
                in_bounds_confs[-1] = conf
            old_to_new[old_idx] = len(in_bounds_frames) - 1
            continue
        old_to_new[old_idx] = len(in_bounds_frames)
        in_bounds_frames.append(frame)
        in_bounds_times.append(frame / sr)
        in_bounds_confs.append(conf)

    if not in_bounds_frames:
        default_bpm, _ = fold_bpm_to_preset(_DEFAULT_FALLBACK_BPM, preset)
        return BeatGrid(
            sample_rate_hz=sr,
            total_frames=total_frames,
            nominal_bpm=default_bpm,
            beats=(),
            beats_per_bar=4 if validated_bpb is None else validated_bpb,
            first_downbeat_frame=0,
            slip_offset_frames=0,
            range_preset=preset,
            is_variable_tempo=False,
        )

    remapped_dbs = sorted({old_to_new[i] for i in events.downbeat_indices if i in old_to_new})
    resolved_bpb = _infer_beats_per_bar(remapped_dbs) if validated_bpb is None else validated_bpb
    raw_bpm, is_variable_tempo = _estimate_tempo_and_variability(in_bounds_times)
    folded_bpm, octave_shift = fold_bpm_to_preset(raw_bpm, preset)

    # Ensure raw grid fits within [MIN_BPM, MAX_BPM] before applying octave folding
    if MIN_BPM <= raw_bpm <= MAX_BPM:
        markers, first_db_frame = _assign_metrical_markers(
            in_bounds_frames,
            in_bounds_confs,
            sample_rate_hz=sr,
            total_frames=total_frames,
            beats_per_bar=resolved_bpb,
            downbeat_indices=remapped_dbs,
        )
        raw_grid = BeatGrid(
            sample_rate_hz=sr,
            total_frames=total_frames,
            nominal_bpm=raw_bpm,
            beats=markers,
            beats_per_bar=resolved_bpb,
            first_downbeat_frame=first_db_frame,
            slip_offset_frames=0,
            range_preset=preset,
            is_variable_tempo=is_variable_tempo,
        )
        return fold_beat_grid_to_preset(raw_grid, preset)

    # Raw tempo exceeded [MIN_BPM, MAX_BPM] (e.g., extreme >400 BPM or <20 BPM pulse);
    # scale beat density by the exact octave_shift while storing the folded nominal_bpm.
    markers, first_db_frame = _assign_metrical_markers(
        in_bounds_frames,
        in_bounds_confs,
        sample_rate_hz=sr,
        total_frames=total_frames,
        beats_per_bar=resolved_bpb,
        downbeat_indices=remapped_dbs,
    )
    adjusted = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=folded_bpm,
        beats=markers,
        beats_per_bar=resolved_bpb,
        first_downbeat_frame=first_db_frame,
        slip_offset_frames=0,
        range_preset=preset,
        is_variable_tempo=is_variable_tempo,
    )
    if octave_shift > 0:
        for _ in range(octave_shift):
            adjusted = _transform_beat_grid_unchecked(adjusted, GridMultiplier.DOUBLE, folded_bpm)
    elif octave_shift < 0:
        for _ in range(-octave_shift):
            adjusted = _transform_beat_grid_unchecked(adjusted, GridMultiplier.HALF, folded_bpm)
    return adjusted


# ---------------------------------------------------------------------------
# 5. ONNX Runtime & GPU Backend Routing (with Corrupt-Model Error Discrimination)
# ---------------------------------------------------------------------------


def _import_onnxruntime() -> _OnnxRuntimeModuleProtocol:
    try:
        return cast("_OnnxRuntimeModuleProtocol", importlib.import_module("onnxruntime"))
    except ImportError as err:
        raise AudioProcessingError(
            "onnxruntime is required for ONNX beat_this execution. "
            "Install it via `pixi add 'onnxruntime=*=*_cpu'`."
        ) from err


def _is_corrupted_onnx_model_error(err: BaseException) -> bool:
    """Distinguish InvalidProtobuf / InvalidGraph model corruption from hardware EP errors."""
    cls_name = type(err).__name__
    if cls_name in {"InvalidProtobuf", "InvalidGraph"}:
        return True

    try:
        capi = importlib.import_module("onnxruntime.capi.onnxruntime_pybind11_state")
        invalid_proto = getattr(capi, "InvalidProtobuf", None)
        invalid_graph = getattr(capi, "InvalidGraph", None)
        error_types = tuple(t for t in (invalid_proto, invalid_graph) if isinstance(t, type))
        if error_types and isinstance(err, error_types):
            return True
    except ImportError:
        pass

    msg = str(err)
    markers = (
        "INVALID_PROTOBUF",
        "InvalidProtobuf",
        "Protobuf parsing failed",
        "INVALID_GRAPH",
        "InvalidGraph",
    )
    return any(marker in msg for marker in markers)


def select_onnx_providers(
    *,
    prefer_gpu: bool = True,
    platform_name: str | None = None,
    available_providers: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Select platform-appropriate ONNX execution providers with CPU fallback."""
    plat = sys.platform if platform_name is None else platform_name
    if available_providers is None:
        ort = _import_onnxruntime()
        avail = tuple(ort.get_available_providers())
    else:
        avail = tuple(available_providers)

    if not prefer_gpu:
        return ("CPUExecutionProvider",)

    priority: tuple[str, ...]
    if plat == "win32":
        priority = ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
    elif plat == "darwin":
        priority = ("CoreMLExecutionProvider", "CPUExecutionProvider")
    else:
        priority = ("CUDAExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider")

    selected = [provider for provider in priority if provider in avail]
    if "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    return tuple(selected)


def _available_gpu_onnx_providers(
    available_providers: Sequence[str] | None = None,
) -> tuple[str, ...]:
    if available_providers is None:
        try:
            ort = _import_onnxruntime()
            avail = tuple(ort.get_available_providers())
        except AudioProcessingError:
            return ()
    else:
        avail = tuple(available_providers)
    return tuple(provider for provider in avail if provider in _GPU_EXECUTION_PROVIDERS)


def _detect_torch_gpu_device() -> str | None:
    """Return 'cuda' or 'mps' if PyTorch GPU acceleration is available, else None."""
    try:
        torch_mod = importlib.import_module("torch")
    except ImportError:
        return None
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
        return "cuda"
    backends = getattr(torch_mod, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    if mps is not None and callable(getattr(mps, "is_available", None)) and mps.is_available():
        return "mps"
    return None


def _build_onnx_session_options(
    ort_mod: _OnnxRuntimeModuleProtocol,
    providers: Sequence[str],
) -> _OnnxSessionOptionsProtocol:
    options = ort_mod.SessionOptions()
    if "DmlExecutionProvider" in providers:
        # Per docs/SPEC.md: DirectML requires memory patterns disabled and sequential execution
        options.enable_mem_pattern = False
        exec_mode = getattr(ort_mod, "ExecutionMode", None)
        if exec_mode is not None and hasattr(exec_mode, "ORT_SEQUENTIAL"):
            options.execution_mode = exec_mode.ORT_SEQUENTIAL
    return options


def _validate_track_b_model_path(model_path: Path | str) -> None:
    if not isinstance(model_path, (Path, str)) or not str(model_path).strip():
        raise ContractValidationError("model_path must be a non-empty Path or str.")
    path_obj = Path(model_path)
    anchor = path_obj.anchor
    for part in path_obj.parts:
        if not part or part == anchor:
            continue
        validate_model_identifier(part)


def create_onnx_inference_session(
    model_path: Path | str,
    *,
    preferred_providers: Sequence[str] | None = None,
    prefer_gpu: bool = True,
    allow_cpu_fallback: bool = True,
    expected_sha256: str | None = None,
    checkpoint: ModelCheckpointRef | None = None,
    allow_gpl_external_data: bool = False,
    allow_unstated_verify: bool = False,
    session_factory: Callable[..., object] | None = None,
    available_providers: Sequence[str] | None = None,
) -> OnnxSessionHandle:
    """Load an ONNX checkpoint with strict Track B, SHA-256, and error discrimination.

    Explicitly distinguishes ``InvalidProtobuf`` and ``InvalidGraph`` errors (raising
    ``CacheIntegrityError`` immediately without silent CPU fallback) from hardware
    execution provider initialization failures (falling back to ``CPUExecutionProvider``
    when ``allow_cpu_fallback=True``).
    """
    if checkpoint is not None:
        validate_track_b_model(
            checkpoint,
            allow_gpl_external_data=allow_gpl_external_data,
            allow_unstated_verify=allow_unstated_verify,
        )
    _validate_track_b_model_path(model_path)

    path_obj = Path(model_path)
    if not path_obj.is_file():
        raise AudioProcessingError(f"ONNX model checkpoint does not exist: {path_obj}")
    if path_obj.stat().st_size == 0:
        raise CacheIntegrityError(
            f"ONNX model checkpoint {path_obj} is empty (0 bytes); re-download or re-export."
        )

    if expected_sha256 is not None:
        target_digest = validate_sha256(expected_sha256, field_name="expected_sha256")
        actual_digest = compute_file_sha256(path_obj)
        if actual_digest != target_digest:
            raise CacheIntegrityError(
                f"SHA-256 mismatch for ONNX model {path_obj}: "
                f"expected {target_digest}, got {actual_digest}."
            )

    ort_mod = _import_onnxruntime()
    factory: Callable[..., object] = (
        session_factory if session_factory is not None else ort_mod.InferenceSession
    )

    if preferred_providers is not None:
        if not preferred_providers:
            raise AudioProcessingError("preferred_providers must not be empty.")
        requested = tuple(preferred_providers)
    else:
        requested = select_onnx_providers(
            prefer_gpu=prefer_gpu,
            available_providers=available_providers,
        )

    sess_options = _build_onnx_session_options(ort_mod, requested)
    has_non_cpu = any(provider != "CPUExecutionProvider" for provider in requested)

    try:
        session = cast(
            "_OnnxInferenceSessionProtocol",
            factory(str(path_obj), sess_options=sess_options, providers=list(requested)),
        )
    except Exception as err:
        if _is_corrupted_onnx_model_error(err):
            raise CacheIntegrityError(
                f"ONNX model {path_obj} is corrupted or has an invalid graph "
                f"({type(err).__name__}: {err}). Re-download or re-export the checkpoint."
            ) from err

        if not (allow_cpu_fallback and has_non_cpu):
            raise AudioProcessingError(
                f"Failed to initialize ONNX session for {path_obj} with providers "
                f"{requested}: {err}"
            ) from err

        # Hardware EP failed; retry strictly on CPUExecutionProvider
        cpu_providers = ("CPUExecutionProvider",)
        cpu_options = _build_onnx_session_options(ort_mod, cpu_providers)
        try:
            cpu_session = cast(
                "_OnnxInferenceSessionProtocol",
                factory(str(path_obj), sess_options=cpu_options, providers=list(cpu_providers)),
            )
            active = tuple(cpu_session.get_providers())
            return OnnxSessionHandle(
                session=cpu_session,
                requested_providers=requested,
                active_providers=active,
                fell_back_to_cpu=True,
                fallback_reason=f"{type(err).__name__}: {err}",
            )
        except Exception as cpu_err:
            if _is_corrupted_onnx_model_error(cpu_err):
                raise CacheIntegrityError(
                    f"ONNX model {path_obj} is corrupted or has an invalid graph "
                    f"({type(cpu_err).__name__}: {cpu_err}). Re-download or re-export."
                ) from cpu_err
            raise AudioProcessingError(
                f"ONNX session failed on both hardware providers {requested} ({err}) "
                f"and CPUExecutionProvider ({cpu_err})."
            ) from cpu_err

    active = tuple(session.get_providers())
    active_non_cpu = tuple(provider for provider in active if provider != "CPUExecutionProvider")
    if has_non_cpu and not active_non_cpu:
        if not allow_cpu_fallback:
            raise AudioProcessingError(
                f"Requested non-CPU ONNX execution providers {requested} for {path_obj}, "
                f"but onnxruntime activated only {active} and allow_cpu_fallback=False."
            )
        return OnnxSessionHandle(
            session=session,
            requested_providers=requested,
            active_providers=active,
            fell_back_to_cpu=True,
            fallback_reason=(
                f"Requested non-CPU providers {requested} were unavailable; "
                f"onnxruntime fell back to {active}."
            ),
        )

    return OnnxSessionHandle(
        session=session,
        requested_providers=requested,
        active_providers=active,
        fell_back_to_cpu=False,
        fallback_reason=None,
    )


def _run_onnx_beat_chunk(
    session: _OnnxInferenceSessionProtocol,
    input_meta: _OnnxNodeArgProtocol,
    log_mel_chunk: NDArray[np.float32],
) -> BeatActivations:
    input_shape = tuple(input_meta.shape)
    num_frames = int(log_mel_chunk.shape[0])

    feed: NDArray[np.float32]
    if len(input_shape) == 3:
        if input_shape[1] == BEAT_THIS_N_MELS and input_shape[2] != BEAT_THIS_N_MELS:
            feed = np.ascontiguousarray(log_mel_chunk.T[np.newaxis, :, :], dtype=np.float32)
        else:
            feed = np.ascontiguousarray(log_mel_chunk[np.newaxis, :, :], dtype=np.float32)
    elif len(input_shape) == 2:
        if input_shape[0] == BEAT_THIS_N_MELS and input_shape[1] != BEAT_THIS_N_MELS:
            feed = np.ascontiguousarray(log_mel_chunk.T, dtype=np.float32)
        else:
            feed = np.ascontiguousarray(log_mel_chunk, dtype=np.float32)
    else:
        feed = np.ascontiguousarray(log_mel_chunk[np.newaxis, :, :], dtype=np.float32)

    try:
        raw_outputs = session.run(None, {input_meta.name: feed})
    except Exception as err:
        raise AudioProcessingError(f"ONNX beat_this inference execution failed: {err}") from err

    output_metas = session.get_outputs()
    return _parse_model_outputs(raw_outputs, output_metas, expected_frames=num_frames)


def _run_chunked_beat_inference(
    log_mel: NDArray[np.float32],
    run_chunk: Callable[[NDArray[np.float32]], BeatActivations],
    *,
    chunk_size: int = BEAT_THIS_MAX_CHUNK_FRAMES,
    border_size: int = BEAT_THIS_CHUNK_BORDER_FRAMES,
) -> BeatActivations:
    """Run windowed <=1500-frame chunked inference with keep-first border stitching."""
    num_frames = int(log_mel.shape[0])
    if num_frames <= chunk_size:
        return run_chunk(log_mel)

    # CPJKU/beat_this windowed chunking (<= 1500 frames per call) prevents RoPE degradation
    # on full-length 3-60 minute DJ tracks while discarding border edge artifacts cleanly.
    step = max(1, chunk_size - (2 * border_size))
    starts: list[int] = []
    pos = 0
    while pos < num_frames:
        end = min(num_frames, pos + chunk_size)
        if end == num_frames and num_frames >= chunk_size:
            pos = num_frames - chunk_size
        starts.append(pos)
        if pos + chunk_size >= num_frames:
            break
        pos += step

    beat_out = np.zeros(num_frames, dtype=np.float32)
    downbeat_out = np.zeros(num_frames, dtype=np.float32)
    written = np.zeros(num_frames, dtype=np.bool_)

    for idx, start in enumerate(starts):
        end = min(num_frames, start + chunk_size)
        chunk_act = run_chunk(log_mel[start:end])
        left_trim = 0 if idx == 0 else border_size
        right_trim = 0 if idx == (len(starts) - 1) else border_size
        valid_lo = start + left_trim
        valid_hi = end - right_trim
        if valid_hi <= valid_lo:
            continue
        src_lo = left_trim
        src_hi = (end - start) - right_trim
        # Keep-first aggregation inside overlap border (matches CPJKU/beat_this reference)
        dest_mask = ~written[valid_lo:valid_hi]
        if np.any(dest_mask):
            beat_slice = chunk_act.beat_logits[src_lo:src_hi]
            db_slice = chunk_act.downbeat_logits[src_lo:src_hi]
            beat_out[valid_lo:valid_hi][dest_mask] = beat_slice[dest_mask]
            downbeat_out[valid_lo:valid_hi][dest_mask] = db_slice[dest_mask]
            written[valid_lo:valid_hi][dest_mask] = True

    return BeatActivations(
        beat_logits=np.ascontiguousarray(beat_out, dtype=np.float32),
        downbeat_logits=np.ascontiguousarray(downbeat_out, dtype=np.float32),
        fps=BEAT_THIS_FPS,
    )


def _run_onnx_beat_inference(
    session: _OnnxInferenceSessionProtocol,
    log_mel: NDArray[np.float32],
    *,
    chunk_size: int = BEAT_THIS_MAX_CHUNK_FRAMES,
    border_size: int = BEAT_THIS_CHUNK_BORDER_FRAMES,
) -> BeatActivations:
    inputs = session.get_inputs()
    if not inputs:
        raise AudioProcessingError("ONNX beat_this model declares no input tensors.")

    input_meta = inputs[0]
    return _run_chunked_beat_inference(
        log_mel,
        lambda chunk_mel: _run_onnx_beat_chunk(session, input_meta, chunk_mel),
        chunk_size=chunk_size,
        border_size=border_size,
    )


def _squeeze_1d_logits(array_obj: object, expected_frames: int, label: str) -> NDArray[np.float32]:
    arr = np.asarray(array_obj, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    elif arr.ndim == 3 and arr.shape[0] == 1:
        if arr.shape[1] == 1:
            arr = arr[0, 0, :]
        elif arr.shape[2] == 1:
            arr = arr[0, :, 0]
    if arr.ndim != 1 or arr.shape[0] != expected_frames:
        raise AudioProcessingError(
            f"Expected {label} logits of length {expected_frames}, got shape {arr.shape}."
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _parse_model_outputs(
    raw_outputs: Sequence[object],
    output_metas: Sequence[_OnnxNodeArgProtocol],
    *,
    expected_frames: int,
) -> BeatActivations:
    if len(raw_outputs) >= 2:
        names = [meta.name.lower() for meta in output_metas] if output_metas else []
        beat_idx: int | None = None
        downbeat_idx: int | None = None
        for idx, name in enumerate(names):
            if "downbeat" in name:
                if downbeat_idx is None:
                    downbeat_idx = idx
            elif "beat" in name and beat_idx is None:
                beat_idx = idx
        if beat_idx is None and downbeat_idx is None:
            beat_idx, downbeat_idx = 0, 1
        elif beat_idx is None:
            assert downbeat_idx is not None
            beat_idx = next(i for i in range(len(raw_outputs)) if i != downbeat_idx)
        elif downbeat_idx is None:
            downbeat_idx = next(i for i in range(len(raw_outputs)) if i != beat_idx)
        beat_logits = _squeeze_1d_logits(raw_outputs[beat_idx], expected_frames, "beat")
        downbeat_logits = _squeeze_1d_logits(raw_outputs[downbeat_idx], expected_frames, "downbeat")
        return BeatActivations(
            beat_logits=beat_logits,
            downbeat_logits=downbeat_logits,
            fps=BEAT_THIS_FPS,
        )

    if len(raw_outputs) == 1:
        combined = np.asarray(raw_outputs[0], dtype=np.float32)
        if combined.ndim == 3 and combined.shape[0] == 1:
            combined = combined[0]
        if combined.ndim == 2 and combined.shape == (expected_frames, 2):
            return BeatActivations(
                beat_logits=np.ascontiguousarray(combined[:, 0], dtype=np.float32),
                downbeat_logits=np.ascontiguousarray(combined[:, 1], dtype=np.float32),
                fps=BEAT_THIS_FPS,
            )
        if combined.ndim == 2 and combined.shape == (2, expected_frames):
            return BeatActivations(
                beat_logits=np.ascontiguousarray(combined[0, :], dtype=np.float32),
                downbeat_logits=np.ascontiguousarray(combined[1, :], dtype=np.float32),
                fps=BEAT_THIS_FPS,
            )
        raise AudioProcessingError(
            f"Unsupported single-output ONNX shape {combined.shape} for {expected_frames} frames; "
            "expected (B, T, 2), (T, 2), (B, 2, T), or (2, T)."
        )

    raise AudioProcessingError("ONNX beat_this model produced zero output tensors.")


def _run_torch_gpu_checkpoint(
    model_path: Path,
    log_mel: NDArray[np.float32],
    *,
    device_name: str,
    chunk_size: int = BEAT_THIS_MAX_CHUNK_FRAMES,
    border_size: int = BEAT_THIS_CHUNK_BORDER_FRAMES,
) -> BeatActivations:
    """Execute a PyTorch beat_this final0 checkpoint on CUDA or MPS with RoPE chunking."""
    try:
        torch_mod = importlib.import_module("torch")
    except ImportError as err:
        raise AudioProcessingError(
            "PyTorch is not installed; final0 GPU PyTorch execution is unavailable. "
            "Use BeatThisVariant.SMALL0 with ONNX Runtime for CPU execution."
        ) from err

    try:
        beat_this_inference = importlib.import_module("beat_this.inference")
    except ImportError as err:
        raise AudioProcessingError(
            "The optional `beat_this` PyTorch runtime is not installed for loading .ckpt "
            f"weights ({model_path.name}) on {device_name}. Export to ONNX or use "
            "BeatThisVariant.SMALL0 with ONNX Runtime."
        ) from err

    load_model = getattr(beat_this_inference, "load_model", None)
    if not callable(load_model):
        raise AudioProcessingError(
            "Installed `beat_this.inference` module does not expose `load_model`."
        )

    try:
        model = load_model(str(model_path), device=device_name)

        def _run_torch_chunk(chunk_mel: NDArray[np.float32]) -> BeatActivations:
            expected_frames = int(chunk_mel.shape[0])
            contiguous = np.ascontiguousarray(chunk_mel, dtype=np.float32)
            spect_tensor = torch_mod.from_numpy(contiguous).unsqueeze(0).to(device_name)
            output = model(spect_tensor)
            if isinstance(output, Mapping):
                beat_arr = output["beat"].squeeze(0).detach().cpu().numpy()
                db_arr = output["downbeat"].squeeze(0).detach().cpu().numpy()
            else:
                beat_arr = output[0].squeeze(0).detach().cpu().numpy()
                db_arr = output[1].squeeze(0).detach().cpu().numpy()
            return BeatActivations(
                beat_logits=_squeeze_1d_logits(beat_arr, expected_frames, "beat"),
                downbeat_logits=_squeeze_1d_logits(db_arr, expected_frames, "downbeat"),
                fps=BEAT_THIS_FPS,
            )

        with torch_mod.inference_mode():
            return _run_chunked_beat_inference(
                log_mel,
                _run_torch_chunk,
                chunk_size=chunk_size,
                border_size=border_size,
            )
    except AudioProcessingError:
        raise
    except Exception as err:
        raise AudioProcessingError(
            f"PyTorch GPU inference failed for {model_path} on {device_name}: {err}"
        ) from err


# ---------------------------------------------------------------------------
# 6. BeatThisTracker (Conforming to contracts.BeatTracker Protocol)
# ---------------------------------------------------------------------------


class BeatThisTracker:
    """Variable-tempo beat and Bar-1 downbeat tracker implementing ``contracts.BeatTracker``.

    Routes ``small0`` (8.1 MB ONNX CPU/accelerator) and ``final0`` (78 MB GPU) checkpoints,
    extracts real 22,050 Hz / 50 FPS CPJKU/beat_this log-mel spectrograms, and applies
    shift-tolerant peak picking without DBN metrical rigidity.
    """

    def __init__(
        self,
        *,
        variant: BeatThisVariant = BeatThisVariant.SMALL0,
        backend: BeatThisBackend = BeatThisBackend.AUTO,
        model_path: Path | str | None = None,
        models_dir: Path | None = None,
        checkpoint: ModelCheckpointRef | None = None,
        allow_gpl_external_data: bool = False,
        allow_unstated_verify: bool = False,
        verify_sha256: bool = False,
        prefer_gpu: bool | None = None,
        preferred_providers: Sequence[str] | None = None,
        allow_cpu_fallback: bool | None = None,
        allow_dsp_fallback: bool | None = None,
        inference_fn: Callable[
            [NDArray[np.float32]],
            BeatActivations | tuple[NDArray[np.float32], NDArray[np.float32]],
        ]
        | None = None,
        logit_threshold: float = 0.0,
        peak_window_frames: int = BEAT_THIS_PEAK_WINDOW_FRAMES,
        session_factory: Callable[..., object] | None = None,
        available_providers: Sequence[str] | None = None,
    ) -> None:
        if not isinstance(variant, BeatThisVariant):
            raise ContractValidationError(f"variant must be a BeatThisVariant, got {variant!r}.")
        if not isinstance(backend, BeatThisBackend):
            raise ContractValidationError(f"backend must be a BeatThisBackend, got {backend!r}.")
        if (
            isinstance(logit_threshold, bool)
            or not isinstance(logit_threshold, (int, float))
            or not math.isfinite(logit_threshold)
        ):
            raise ContractValidationError(
                f"logit_threshold must be a finite float, got {logit_threshold!r}."
            )
        _require_positive_int(peak_window_frames, "peak_window_frames")

        resolved_checkpoint = BEAT_THIS_CHECKPOINTS[variant] if checkpoint is None else checkpoint
        # Enforce full Licensing Track B compliance (non-commercial families, code_license, tiers)
        validate_track_b_model(
            resolved_checkpoint,
            allow_gpl_external_data=allow_gpl_external_data,
            allow_unstated_verify=allow_unstated_verify,
        )

        self._variant = variant
        self._requested_backend = backend
        self._checkpoint = resolved_checkpoint
        self._allow_gpl_external_data = bool(allow_gpl_external_data)
        self._allow_unstated_verify = bool(allow_unstated_verify)
        self._model_spec = BEAT_THIS_MODEL_SPECS[variant]
        self._verify_sha256 = bool(verify_sha256)
        self._prefer_gpu = (variant is BeatThisVariant.FINAL0) if prefer_gpu is None else prefer_gpu
        self._preferred_providers = (
            tuple(preferred_providers) if preferred_providers is not None else None
        )
        self._allow_cpu_fallback = (
            (variant is BeatThisVariant.SMALL0)
            if allow_cpu_fallback is None
            else bool(allow_cpu_fallback)
        )
        self._allow_dsp_fallback = (
            (variant is BeatThisVariant.SMALL0)
            if allow_dsp_fallback is None
            else bool(allow_dsp_fallback)
        )
        self._inference_fn = inference_fn
        self._logit_threshold = float(logit_threshold)
        self._peak_window_frames = int(peak_window_frames)
        self._session_factory = session_factory
        self._available_providers = (
            tuple(available_providers) if available_providers is not None else None
        )

        self._model_path: Path | None = Path(model_path) if model_path is not None else None
        if self._model_path is None and models_dir is not None:
            candidate = Path(models_dir) / self._checkpoint.filename
            if candidate.is_file():
                self._model_path = candidate
        if self._model_path is not None:
            _validate_track_b_model_path(self._model_path)

        self._onnx_handle: OnnxSessionHandle | None = None
        self._torch_device: str | None = None
        self._resolved_backend: BeatThisBackend = self._resolve_and_initialize_backend()

    @property
    def variant(self) -> BeatThisVariant:
        return self._variant

    @property
    def backend(self) -> BeatThisBackend:
        return self._requested_backend

    @property
    def resolved_backend(self) -> BeatThisBackend:
        return self._resolved_backend

    @property
    def checkpoint(self) -> ModelCheckpointRef:
        return self._checkpoint

    @property
    def model_spec(self) -> BeatThisModelSpec:
        return self._model_spec

    @property
    def active_providers(self) -> tuple[str, ...]:
        if self._onnx_handle is not None:
            return self._onnx_handle.active_providers
        return ()

    @property
    def fell_back_to_cpu(self) -> bool:
        if self._onnx_handle is not None:
            return self._onnx_handle.fell_back_to_cpu
        return False

    def _resolve_and_initialize_backend(self) -> BeatThisBackend:
        if self._inference_fn is not None:
            if self._requested_backend not in (BeatThisBackend.AUTO, BeatThisBackend.CALLABLE):
                raise AudioProcessingError(
                    f"Cannot combine inference_fn with backend={self._requested_backend.value!r}."
                )
            return BeatThisBackend.CALLABLE

        if self._requested_backend is BeatThisBackend.CALLABLE:
            raise AudioProcessingError(
                "backend=BeatThisBackend.CALLABLE requires a non-None inference_fn."
            )

        if self._requested_backend is BeatThisBackend.DSP_FALLBACK:
            return BeatThisBackend.DSP_FALLBACK

        if self._requested_backend is BeatThisBackend.ONNX:
            self._init_onnx_backend()
            return BeatThisBackend.ONNX

        if self._requested_backend is BeatThisBackend.TORCH_GPU:
            self._init_torch_gpu_backend()
            return BeatThisBackend.TORCH_GPU

        # AUTO routing
        if self._variant is BeatThisVariant.FINAL0:
            if self._model_path is not None and self._model_path.suffix.lower() == ".onnx":
                self._init_onnx_backend()
                return BeatThisBackend.ONNX
            self._init_torch_gpu_backend()
            return BeatThisBackend.TORCH_GPU

        # SMALL0 AUTO routing: prefer ONNX checkpoint when present, else offline DSP fallback
        if self._model_path is not None:
            self._init_onnx_backend()
            return BeatThisBackend.ONNX

        if self._allow_dsp_fallback:
            return BeatThisBackend.DSP_FALLBACK

        raise AudioProcessingError(
            f"No local ONNX checkpoint found for {self._checkpoint.model_id} "
            f"({self._checkpoint.filename}) and allow_dsp_fallback=False."
        )

    def _init_onnx_backend(self) -> None:
        if self._model_path is None:
            raise AudioProcessingError(
                f"ONNX backend requires a local checkpoint path for {self._checkpoint.model_id} "
                f"({self._checkpoint.filename})."
            )
        if self._variant is BeatThisVariant.FINAL0 and not self._allow_cpu_fallback:
            gpu_eps = _available_gpu_onnx_providers(self._available_providers)
            if self._preferred_providers is not None:
                requested_gpu = tuple(
                    ep for ep in self._preferred_providers if ep in _GPU_EXECUTION_PROVIDERS
                )
            else:
                requested_gpu = gpu_eps
            if not gpu_eps or not requested_gpu:
                raise AudioProcessingError(
                    "CPJKU/beat_this final0 (78 MB GPU checkpoint) requires a GPU ONNX "
                    "execution provider (CUDA, DirectML, CoreML, or ROCm), but none is "
                    "available. Use BeatThisVariant.SMALL0 (8.1 MB ONNX) for CPU execution."
                )

        expected_digest = self._checkpoint.sha256 if self._verify_sha256 else None
        self._onnx_handle = create_onnx_inference_session(
            self._model_path,
            preferred_providers=self._preferred_providers,
            prefer_gpu=self._prefer_gpu,
            allow_cpu_fallback=self._allow_cpu_fallback,
            expected_sha256=expected_digest,
            checkpoint=self._checkpoint,
            allow_gpl_external_data=self._allow_gpl_external_data,
            allow_unstated_verify=self._allow_unstated_verify,
            session_factory=self._session_factory,
            available_providers=self._available_providers,
        )

    def _init_torch_gpu_backend(self) -> None:
        device = _detect_torch_gpu_device()
        if device is None:
            raise AudioProcessingError(
                "CPJKU/beat_this final0 (78 MB GPU checkpoint) requires PyTorch with CUDA or "
                "Apple MPS GPU acceleration, which is unavailable in this environment. "
                "Use BeatThisVariant.SMALL0 (8.1 MB ONNX) for CPU execution."
            )
        if self._model_path is None or not self._model_path.is_file():
            raise AudioProcessingError(
                f"CPJKU/beat_this final0 checkpoint weights not found "
                f"(expected {self._checkpoint.filename}). Download the MIT weights into your "
                "models directory or use BeatThisVariant.SMALL0."
            )
        if self._verify_sha256:
            actual = compute_file_sha256(self._model_path)
            if actual != self._checkpoint.sha256:
                raise CacheIntegrityError(
                    f"SHA-256 mismatch for {self._model_path}: "
                    f"expected {self._checkpoint.sha256}, got {actual}."
                )
        self._torch_device = device

    def _predict_activations(self, log_mel: NDArray[np.float32]) -> BeatActivations:
        if self._resolved_backend is BeatThisBackend.CALLABLE:
            assert self._inference_fn is not None
            raw = self._inference_fn(log_mel)
            if isinstance(raw, BeatActivations):
                return raw
            beat_arr, db_arr = raw
            return BeatActivations(
                beat_logits=np.ascontiguousarray(beat_arr, dtype=np.float32),
                downbeat_logits=np.ascontiguousarray(db_arr, dtype=np.float32),
                fps=BEAT_THIS_FPS,
            )

        if self._resolved_backend is BeatThisBackend.ONNX:
            assert self._onnx_handle is not None
            return _run_onnx_beat_inference(self._onnx_handle.session, log_mel)

        if self._resolved_backend is BeatThisBackend.TORCH_GPU:
            assert self._model_path is not None
            assert self._torch_device is not None
            return _run_torch_gpu_checkpoint(
                self._model_path,
                log_mel,
                device_name=self._torch_device,
            )

        return estimate_dsp_beat_activations(log_mel, fps=BEAT_THIS_FPS)

    def analyze_beats(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        preset: BpmRangePreset = BpmRangePreset.BPM_70_140,
    ) -> BeatGrid:
        """Analyze audio into a variable-tempo BeatGrid with Bar-1 downbeats."""
        sr = _require_project_sample_rate(sample_rate_hz, as_contract_error=True)
        if not isinstance(preset, BpmRangePreset):
            raise ContractValidationError(f"preset must be a BpmRangePreset, got {preset!r}.")
        prepared = _validate_audio_array(audio)
        total_frames = int(prepared.shape[0])

        log_mel = extract_beat_this_log_mel(prepared, sr)
        activations = self._predict_activations(log_mel)
        events = decode_beat_activations(
            activations,
            logit_threshold=self._logit_threshold,
            peak_window_frames=self._peak_window_frames,
        )
        return build_beat_grid_from_events(
            events,
            sample_rate_hz=sr,
            total_frames=total_frames,
            preset=preset,
        )

    def analyze_file(
        self,
        path: Path | str,
        *,
        target_sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
        preset: BpmRangePreset = BpmRangePreset.BPM_70_140,
    ) -> tuple[DecodedAudio, BeatGrid]:
        """Decode an audio file sample-exactly and analyze its beatgrid."""
        decoded = decode_audio_file(path, target_sample_rate_hz=target_sample_rate_hz)
        grid = self.analyze_beats(decoded.audio, decoded.sample_rate_hz, preset=preset)
        return decoded, grid


__all__ = [
    "BEAT_THIS_CHECKPOINTS",
    "BEAT_THIS_FINAL0_CHECKPOINT",
    "BEAT_THIS_FPS",
    "BEAT_THIS_F_MAX_HZ",
    "BEAT_THIS_F_MIN_HZ",
    "BEAT_THIS_HOP_LENGTH",
    "BEAT_THIS_LOG_MULTIPLIER",
    "BEAT_THIS_MODEL_SPECS",
    "BEAT_THIS_N_FFT",
    "BEAT_THIS_N_MELS",
    "BEAT_THIS_PEAK_WINDOW_FRAMES",
    "BEAT_THIS_SAMPLE_RATE_HZ",
    "BEAT_THIS_SMALL0_CHECKPOINT",
    "BPM_RANGE_PRESET_BOUNDS",
    "BeatActivations",
    "BeatThisBackend",
    "BeatThisModelSpec",
    "BeatThisTracker",
    "BeatThisVariant",
    "DecodedAudio",
    "DecodedBeatEvents",
    "GridMultiplier",
    "OnnxSessionHandle",
    "apply_grid_multiplier",
    "build_beat_grid_from_events",
    "compute_file_sha256",
    "create_onnx_inference_session",
    "decode_audio_file",
    "decode_beat_activations",
    "estimate_dsp_beat_activations",
    "extract_beat_this_log_mel",
    "fold_beat_grid_to_preset",
    "fold_bpm_to_preset",
    "resample_audio",
    "select_onnx_providers",
    "slaney_mel_filterbank",
]
