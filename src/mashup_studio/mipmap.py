"""10-level power-of-two Bessel RGB waveform mipmap pyramid backed by ``numpy.memmap``.

Implements Phase 5 Step 1 per ``docs/SPEC.md`` under Licensing Track B (NumPy, SciPy,
soundfile, stdlib, and internal ``mashup_studio`` modules only):

- **DSP & Multi-Resolution Pyramid** (:class:`BesselRgbMipmapBuilder`,
  :class:`StreamingBesselRgbAccumulator`): conforms to ``contracts.MipmapBuilder``,
  producing 10 power-of-two levels (64..32,768 frames/bucket) with 6 summary channels
  ``(min, max, rms, r, g, b)`` in either ``float32`` (8.23 MiB for 4 min @ 48 kHz) or
  ``float16`` (4.12 MiB). Preserves exact sample extremes across all levels, exact
  sample-count-weighted RMS on partial tail buckets, stereo anti-phase peaks and energy,
  and Mixxx 3-band RGB spectral coloring using 4th-order Bessel crossovers
  (``norm="mag"`` at 600 Hz / 4 kHz) with continuous chunked SOS state carryover (``zi``)
  and pre-normalization multi-level band-energy aggregation.
- **Zero-Copy ``.msmp`` Container & Reader** (:class:`MemoryMappedMipmap`,
  :class:`MipmapCacheStore`, :class:`MipmapSlice`): explicit little-endian ``<f4`` /
  ``<f2`` payload aligned to 256 bytes (satisfying 64-byte CPU cache lines and WebGPU
  storage-buffer alignment), SHA-256 authenticated header + padding, optional streaming
  payload SHA-256 verification, atomic temp-file writes, Windows-safe ``mmap`` closing,
  and O(1) bucket/frame-range slicing for ``wgpu-py`` WGSL shaders.
- **Cancellable OS Subprocess Worker** (:class:`MipmapWorkerPool`,
  :class:`BackgroundMipmapWorker`, :class:`MipmapJob`): ``multiprocessing`` ``spawn``
  workers reading ``.wav``/``.flac`` (via ``soundfile``) or ``.f32`` stems (via
  ``mixer.open_stem_memmap``), streaming directly into ``.msmp`` files in
  ``AppDirectoryLayout.mipmaps_cache_dir`` with zero audio/mipmap IPC copies and clean
  mid-flight cancellation leaving zero zombie processes.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import importlib
import json
import math
import mmap
import multiprocessing
import os
import re
import signal
import struct
import threading
import time
import uuid
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, Self, cast

import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal

from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.contracts import (
    MIPMAP_BAND_HIGH_CROSSOVER_HZ,
    MIPMAP_BAND_LOW_CROSSOVER_HZ,
    MIPMAP_DEFAULT_BASE_BUCKET_FRAMES,
    MIPMAP_DEFAULT_LEVELS,
    MIPMAP_FORMAT_VERSION,
    MIPMAP_HEADER_MAGIC,
    MIPMAP_SUMMARY_CHANNELS,
    SUPPORTED_PROJECT_SAMPLE_RATES,
    AppDirectoryLayout,
    AudioProcessingError,
    CacheIntegrityError,
    ContractValidationError,
    MipmapDType,
    MipmapLevelHeader,
    MipmapPyramidHeader,
    StemKind,
    validate_sha256,
)
from mashup_studio.mir_rhythm import decode_audio_file
from mashup_studio.mixer import open_stem_memmap
from mashup_studio.model_manager import compute_streaming_sha256

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence
    from multiprocessing.connection import Connection
    from multiprocessing.context import SpawnProcess
    from types import FrameType

    from numpy.typing import NDArray

    from mashup_studio.contracts import DirectoryProvider

# ---------------------------------------------------------------------------
# Specification Constants & Channel Indices
# ---------------------------------------------------------------------------

MIPMAP_FILE_EXTENSION: Final[str] = ".msmp"
MIPMAP_PAYLOAD_ALIGNMENT: Final[int] = 256  # Multiple of 64 B cache line & 256 B wgpu alignment
MIPMAP_CHANNEL_MIN: Final[int] = 0
MIPMAP_CHANNEL_MAX: Final[int] = 1
MIPMAP_CHANNEL_RMS: Final[int] = 2
MIPMAP_CHANNEL_R: Final[int] = 3
MIPMAP_CHANNEL_G: Final[int] = 4
MIPMAP_CHANNEL_B: Final[int] = 5

DEFAULT_MIPMAP_CHUNK_FRAMES: Final[int] = 65_536
DEFAULT_MIPMAP_POOL_WORKERS: Final[int] = 2
MAX_MIPMAP_POOL_WORKERS: Final[int] = 3
DEFAULT_MIPMAP_CANCEL_GRACE_SECONDS: Final[float] = 1.0

_PREAMBLE_STRUCT: Final[struct.Struct] = struct.Struct("<4sHHQQII")
_PREAMBLE_PREFIX_SIZE: Final[int] = _PREAMBLE_STRUCT.size  # 32 bytes
_HEADER_DIGEST_SIZE: Final[int] = 32  # Raw SHA-256 bytes
_PREAMBLE_TOTAL_SIZE: Final[int] = _PREAMBLE_PREFIX_SIZE + _HEADER_DIGEST_SIZE  # 64 bytes
_MAX_HEADER_BYTES: Final[int] = 1_048_576  # 1 MiB ceiling on header + alignment padding
_MAX_MIPMAP_LEVELS: Final[int] = 64
_MAX_TOTAL_FRAMES: Final[int] = 1 << 50
_MAX_BASE_BUCKET_FRAMES: Final[int] = 1 << 30
_MAGIC_BYTES: Final[bytes] = MIPMAP_HEADER_MAGIC.encode("ascii")
_PLACEHOLDER_SHA256: Final[str] = "0" * 64
_RGB_SILENCE_EPS: Final[float] = 1e-12
_FLOAT32_MAX: Final[float] = float(np.finfo(np.float32).max)
_FLOAT16_MAX: Final[float] = float(np.finfo(np.float16).max)
_VERIFY_STREAM_BYTES: Final[int] = 1_048_576
_BESSEL_ORDER: Final[int] = 4
_CACHE_EXT_RE: Final[re.Pattern[str]] = re.compile(r"^\.[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*$")

type MipmapArray = NDArray[np.float32] | NDArray[np.float16]
type MipmapMemmap = (
    np.memmap[tuple[int, ...], np.dtype[np.float32]]
    | np.memmap[tuple[int, ...], np.dtype[np.float16]]
)


class MipmapCancelledError(AudioProcessingError):
    """Raised when awaiting a background mipmap job that was cancelled."""


class MipmapSourceFormat(StrEnum):
    """Audio container strategy for background subprocess mipmap generation."""

    AUTO = "auto"
    SOUNDFILE = "soundfile"
    RAW_F32_MEMMAP = "raw_f32_memmap"


class MipmapJobState(StrEnum):
    """Lifecycle state of an asynchronous subprocess mipmap generation job."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


# ---------------------------------------------------------------------------
# Internal Validation Helpers
# ---------------------------------------------------------------------------


def _require_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(
            f"{field_name} must be an integer, got {type(value).__name__}."
        )
    return value


def _require_positive_int(value: object, field_name: str) -> int:
    val = _require_int(value, field_name)
    if val <= 0:
        raise ContractValidationError(f"{field_name} must be > 0, got {val}.")
    return val


def _require_power_of_two(value: object, field_name: str) -> int:
    val = _require_positive_int(value, field_name)
    if (val & (val - 1)) != 0:
        raise ContractValidationError(f"{field_name} must be a positive power of two, got {val}.")
    return val


def _require_finite_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(
            f"{field_name} must be a finite number, got {type(value).__name__}."
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ContractValidationError(f"{field_name} must be finite, got {value!r}.")
    return fval


def _require_sample_rate(sample_rate_hz: object) -> int:
    sr = _require_int(sample_rate_hz, "sample_rate_hz")
    if sr not in SUPPORTED_PROJECT_SAMPLE_RATES:
        raise ContractValidationError(
            f"sample_rate_hz must be one of {SUPPORTED_PROJECT_SAMPLE_RATES}, got {sr}."
        )
    return sr


def _require_mipmap_dtype(dtype: object) -> MipmapDType:
    if not isinstance(dtype, MipmapDType):
        raise ContractValidationError(f"dtype must be a MipmapDType, got {dtype!r}.")
    return dtype


def _require_stem_kind(stem_kind: object) -> StemKind:
    if not isinstance(stem_kind, StemKind):
        raise ContractValidationError(f"stem_kind must be a StemKind, got {stem_kind!r}.")
    return stem_kind


def _require_crossovers(
    low_crossover_hz: object,
    high_crossover_hz: object,
    *,
    sample_rate_hz: int | None = None,
) -> tuple[float, float]:
    low = _require_finite_float(low_crossover_hz, "low_crossover_hz")
    high = _require_finite_float(high_crossover_hz, "high_crossover_hz")
    if not (0.0 < low < high):
        raise ContractValidationError(
            f"Crossover frequencies must satisfy 0 < low ({low}) < high ({high})."
        )
    if sample_rate_hz is not None:
        nyquist = sample_rate_hz / 2.0
        if high >= nyquist:
            raise ContractValidationError(
                f"high_crossover_hz ({high}) must be strictly below Nyquist ({nyquist})."
            )
    return (low, high)


def _numpy_le_dtype(dtype: MipmapDType) -> np.dtype[np.float32] | np.dtype[np.float16]:
    if dtype is MipmapDType.FLOAT32:
        return np.dtype("<f4")
    return np.dtype("<f2")


def _dtype_max_finite(dtype: MipmapDType) -> float:
    return _FLOAT32_MAX if dtype is MipmapDType.FLOAT32 else _FLOAT16_MAX


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _canonical_float(value: float, digits: int = 6) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


# ---------------------------------------------------------------------------
# 1. 4th-Order Bessel 3-Band Crossover Filter Bank
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BesselCrossoverBank:
    """Immutable 4th-order Bessel 3-band SOS filter bank (``norm='mag'``).

    - ``low_sos``: 4th-order Bessel lowpass (2 SOS sections, -3.01 dB @ ``low_crossover_hz``)
    - ``mid_sos``: 4th-order Bessel bandpass (4 SOS sections: 4th-order slopes at both
      ``low_crossover_hz`` and ``high_crossover_hz``, 0 dB passband peak, -3.01 dB edges)
    - ``high_sos``: 4th-order Bessel highpass (2 SOS sections, -3.01 dB @ ``high_crossover_hz``)
    """

    sample_rate_hz: int
    low_crossover_hz: float
    high_crossover_hz: float
    low_sos: NDArray[np.float64]
    mid_sos: NDArray[np.float64]
    high_sos: NDArray[np.float64]


def design_bessel_rgb_crossovers(
    sample_rate_hz: int,
    *,
    low_crossover_hz: float = MIPMAP_BAND_LOW_CROSSOVER_HZ,
    high_crossover_hz: float = MIPMAP_BAND_HIGH_CROSSOVER_HZ,
) -> BesselCrossoverBank:
    """Design a stable 4th-order Bessel 3-band RGB SOS crossover bank.

    Uses ``norm='mag'`` so all three bands cross at exact -3.01 dB (half-power),
    eliminating the -7.6 dB dip produced by SciPy's default ``norm='phase'``.
    """
    sr = _require_sample_rate(sample_rate_hz)
    low_hz, high_hz = _require_crossovers(
        low_crossover_hz,
        high_crossover_hz,
        sample_rate_hz=sr,
    )
    low_sos = np.ascontiguousarray(
        scipy_signal.bessel(
            _BESSEL_ORDER,
            low_hz,
            btype="lowpass",
            norm="mag",
            output="sos",
            fs=sr,
        ),
        dtype=np.float64,
    )
    mid_sos = np.ascontiguousarray(
        scipy_signal.bessel(
            _BESSEL_ORDER,
            [low_hz, high_hz],
            btype="bandpass",
            norm="mag",
            output="sos",
            fs=sr,
        ),
        dtype=np.float64,
    )
    high_sos = np.ascontiguousarray(
        scipy_signal.bessel(
            _BESSEL_ORDER,
            high_hz,
            btype="highpass",
            norm="mag",
            output="sos",
            fs=sr,
        ),
        dtype=np.float64,
    )
    return BesselCrossoverBank(
        sample_rate_hz=sr,
        low_crossover_hz=low_hz,
        high_crossover_hz=high_hz,
        low_sos=low_sos,
        mid_sos=mid_sos,
        high_sos=high_sos,
    )


# ---------------------------------------------------------------------------
# 2. Streaming Bessel RGB Mipmap Accumulator & Builder
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _LevelStats:
    """Internal float64 per-level statistics before RGB normalization and dtype cast."""

    min_vals: NDArray[np.float64]
    max_vals: NDArray[np.float64]
    sum_sq: NDArray[np.float64]
    counts: NDArray[np.int64]
    low_e: NDArray[np.float64]
    mid_e: NDArray[np.float64]
    high_e: NDArray[np.float64]


def _reduce_level_stats(prev: _LevelStats) -> _LevelStats:
    """Reduce adjacent bucket pairs exactly; preserve an unpaired odd tail verbatim."""
    n = int(prev.counts.shape[0])
    pairs = n // 2
    has_tail = (n % 2) == 1

    if pairs == 0:
        return _LevelStats(
            min_vals=prev.min_vals.copy(),
            max_vals=prev.max_vals.copy(),
            sum_sq=prev.sum_sq.copy(),
            counts=prev.counts.copy(),
            low_e=prev.low_e.copy(),
            mid_e=prev.mid_e.copy(),
            high_e=prev.high_e.copy(),
        )

    even_end = pairs * 2
    out_len = pairs + (1 if has_tail else 0)

    min_out = np.empty(out_len, dtype=np.float64)
    max_out = np.empty(out_len, dtype=np.float64)
    sum_sq_out = np.empty(out_len, dtype=np.float64)
    counts_out = np.empty(out_len, dtype=np.int64)
    low_out = np.empty(out_len, dtype=np.float64)
    mid_out = np.empty(out_len, dtype=np.float64)
    high_out = np.empty(out_len, dtype=np.float64)

    np.minimum(prev.min_vals[0:even_end:2], prev.min_vals[1:even_end:2], out=min_out[:pairs])
    np.maximum(prev.max_vals[0:even_end:2], prev.max_vals[1:even_end:2], out=max_out[:pairs])
    np.add(prev.sum_sq[0:even_end:2], prev.sum_sq[1:even_end:2], out=sum_sq_out[:pairs])
    np.add(prev.counts[0:even_end:2], prev.counts[1:even_end:2], out=counts_out[:pairs])
    np.add(prev.low_e[0:even_end:2], prev.low_e[1:even_end:2], out=low_out[:pairs])
    np.add(prev.mid_e[0:even_end:2], prev.mid_e[1:even_end:2], out=mid_out[:pairs])
    np.add(prev.high_e[0:even_end:2], prev.high_e[1:even_end:2], out=high_out[:pairs])

    if has_tail:
        min_out[pairs] = prev.min_vals[even_end]
        max_out[pairs] = prev.max_vals[even_end]
        sum_sq_out[pairs] = prev.sum_sq[even_end]
        counts_out[pairs] = prev.counts[even_end]
        low_out[pairs] = prev.low_e[even_end]
        mid_out[pairs] = prev.mid_e[even_end]
        high_out[pairs] = prev.high_e[even_end]

    return _LevelStats(
        min_vals=min_out,
        max_vals=max_out,
        sum_sq=sum_sq_out,
        counts=counts_out,
        low_e=low_out,
        mid_e=mid_out,
        high_e=high_out,
    )


def _materialize_level_array(stats: _LevelStats, dtype: MipmapDType) -> MipmapArray:
    """Convert exact float64 level stats into packed little-endian ``(B, 6)`` buckets."""
    bucket_count = int(stats.counts.shape[0])
    counts_f = stats.counts.astype(np.float64)
    peak_abs = np.maximum(np.abs(stats.min_vals), np.abs(stats.max_vals))
    rms = np.minimum(np.sqrt(np.maximum(stats.sum_sq / counts_f, 0.0)), peak_abs)

    rms_low = np.sqrt(np.maximum(stats.low_e / counts_f, 0.0))
    rms_mid = np.sqrt(np.maximum(stats.mid_e / counts_f, 0.0))
    rms_high = np.sqrt(np.maximum(stats.high_e / counts_f, 0.0))
    max_band = np.maximum(np.maximum(rms_low, rms_mid), rms_high)

    active = (rms > _RGB_SILENCE_EPS) & (max_band > _RGB_SILENCE_EPS)
    safe_denom = np.where(active, max_band, 1.0)
    r = np.where(active, np.clip(rms_low / safe_denom, 0.0, 1.0), 0.0)
    g = np.where(active, np.clip(rms_mid / safe_denom, 0.0, 1.0), 0.0)
    b = np.where(active, np.clip(rms_high / safe_denom, 0.0, 1.0), 0.0)

    fmax = _dtype_max_finite(dtype)
    np_dtype = _numpy_le_dtype(dtype)
    out = np.empty((bucket_count, MIPMAP_SUMMARY_CHANNELS), dtype=np_dtype)
    out[:, MIPMAP_CHANNEL_MIN] = np.clip(stats.min_vals, -fmax, fmax).astype(np_dtype)
    out[:, MIPMAP_CHANNEL_MAX] = np.clip(stats.max_vals, -fmax, fmax).astype(np_dtype)
    out[:, MIPMAP_CHANNEL_RMS] = np.clip(rms, 0.0, fmax).astype(np_dtype)
    out[:, MIPMAP_CHANNEL_R] = r.astype(np_dtype)
    out[:, MIPMAP_CHANNEL_G] = g.astype(np_dtype)
    out[:, MIPMAP_CHANNEL_B] = b.astype(np_dtype)
    return cast("MipmapArray", out)


def _iter_level_arrays(
    level0: _LevelStats,
    *,
    num_levels: int,
    dtype: MipmapDType,
) -> Iterator[MipmapArray]:
    stats = level0
    for level_idx in range(num_levels):
        yield _materialize_level_array(stats, dtype)
        if level_idx + 1 < num_levels:
            stats = _reduce_level_stats(stats)


def _validate_chunk_shape_and_dtype(chunk: object) -> tuple[NDArray[np.floating], int]:
    arr = chunk if isinstance(chunk, np.ndarray) else np.asanyarray(chunk)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(f"Expected floating-point audio array, got dtype {arr.dtype!r}.")
    if arr.ndim == 1:
        channels = 1
    elif arr.ndim == 2:
        if arr.shape[1] not in (1, 2):
            raise AudioProcessingError(
                f"Mipmap builder supports mono or stereo audio (1 or 2 channels), "
                f"got {arr.shape[1]}."
            )
        channels = int(arr.shape[1])
    else:
        raise AudioProcessingError(
            f"Expected 1D (frames,) or 2D (frames, channels) audio array, got {arr.ndim}D."
        )
    return (cast("NDArray[np.floating]", arr), channels)


def _validate_chunk_values(chunk: NDArray[np.floating]) -> None:
    if chunk.size == 0:
        return
    if not np.all(np.isfinite(chunk)):
        raise AudioProcessingError("Audio buffer contains NaN or Inf samples.")
    # Guard float64 inputs against magnitudes > float32 max that could overflow x^2 in float64.
    if chunk.dtype.itemsize > 4:
        max_abs = float(np.max(np.abs(chunk)))
        if max_abs > _FLOAT32_MAX:
            raise AudioProcessingError(
                f"Audio sample magnitude {max_abs:.3e} exceeds finite float32 dynamic range."
            )


class StreamingBesselRgbAccumulator:
    """Streaming chunk-by-chunk Level-0 accumulator with carried Bessel SOS filter state.

    Accepts arbitrary chunk sizes (including non-multiples of ``base_bucket_frames``)
    without copying whole chunks on partial-bucket remainders, keeping working memory
    bounded to a single chunk while maintaining exact parity with single-pass filtering.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int,
        num_levels: int = MIPMAP_DEFAULT_LEVELS,
        base_bucket_frames: int = MIPMAP_DEFAULT_BASE_BUCKET_FRAMES,
        low_crossover_hz: float = MIPMAP_BAND_LOW_CROSSOVER_HZ,
        high_crossover_hz: float = MIPMAP_BAND_HIGH_CROSSOVER_HZ,
    ) -> None:
        self._sample_rate_hz = _require_sample_rate(sample_rate_hz)
        self._num_levels = _require_positive_int(num_levels, "num_levels")
        self._base_bucket_frames = _require_power_of_two(base_bucket_frames, "base_bucket_frames")
        self._bank = design_bessel_rgb_crossovers(
            self._sample_rate_hz,
            low_crossover_hz=low_crossover_hz,
            high_crossover_hz=high_crossover_hz,
        )

        self._channels: int | None = None
        self._total_frames: int = 0
        self._finalized: bool = False

        # Per-channel SOS filter states initialized lazily once channel count is known
        self._zi_low: NDArray[np.float64] | None = None
        self._zi_mid: NDArray[np.float64] | None = None
        self._zi_high: NDArray[np.float64] | None = None

        # Scalar partial-bucket accumulators (< base_bucket_frames)
        self._pending_count: int = 0
        self._pending_min: float = math.inf
        self._pending_max: float = -math.inf
        self._pending_sum_sq: float = 0.0
        self._pending_low_e: float = 0.0
        self._pending_mid_e: float = 0.0
        self._pending_high_e: float = 0.0

        # Completed Level-0 block arrays
        self._min_chunks: list[NDArray[np.float64]] = []
        self._max_chunks: list[NDArray[np.float64]] = []
        self._sum_sq_chunks: list[NDArray[np.float64]] = []
        self._count_chunks: list[NDArray[np.int64]] = []
        self._low_e_chunks: list[NDArray[np.float64]] = []
        self._mid_e_chunks: list[NDArray[np.float64]] = []
        self._high_e_chunks: list[NDArray[np.float64]] = []

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def num_levels(self) -> int:
        return self._num_levels

    @property
    def base_bucket_frames(self) -> int:
        return self._base_bucket_frames

    @property
    def crossover_bank(self) -> BesselCrossoverBank:
        return self._bank

    @property
    def channels(self) -> int | None:
        return self._channels

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def is_finalized(self) -> bool:
        return self._finalized

    def _init_states(self, channels: int) -> None:
        self._channels = channels
        self._zi_low = np.zeros((self._bank.low_sos.shape[0], 2, channels), dtype=np.float64)
        self._zi_mid = np.zeros((self._bank.mid_sos.shape[0], 2, channels), dtype=np.float64)
        self._zi_high = np.zeros((self._bank.high_sos.shape[0], 2, channels), dtype=np.float64)

    def _flush_pending_bucket(self) -> None:
        if self._pending_count == 0:
            return
        self._min_chunks.append(np.array([self._pending_min], dtype=np.float64))
        self._max_chunks.append(np.array([self._pending_max], dtype=np.float64))
        self._sum_sq_chunks.append(np.array([self._pending_sum_sq], dtype=np.float64))
        self._count_chunks.append(np.array([self._pending_count], dtype=np.int64))
        self._low_e_chunks.append(np.array([self._pending_low_e], dtype=np.float64))
        self._mid_e_chunks.append(np.array([self._pending_mid_e], dtype=np.float64))
        self._high_e_chunks.append(np.array([self._pending_high_e], dtype=np.float64))

        self._pending_count = 0
        self._pending_min = math.inf
        self._pending_max = -math.inf
        self._pending_sum_sq = 0.0
        self._pending_low_e = 0.0
        self._pending_mid_e = 0.0
        self._pending_high_e = 0.0

    def _accumulate_partial(
        self,
        raw_slice: NDArray[np.float64],
        low_slice: NDArray[np.float64],
        mid_slice: NDArray[np.float64],
        high_slice: NDArray[np.float64],
        channels: int,
    ) -> None:
        n_frames = int(raw_slice.shape[0])
        if n_frames == 0:
            return
        inv_c = 1.0 / float(channels)
        s_min = float(np.min(raw_slice))
        s_max = float(np.max(raw_slice))
        if self._pending_count == 0:
            self._pending_min = s_min
            self._pending_max = s_max
        else:
            if s_min < self._pending_min:
                self._pending_min = s_min
            if s_max > self._pending_max:
                self._pending_max = s_max
        self._pending_sum_sq += float(np.sum(raw_slice * raw_slice)) * inv_c
        self._pending_low_e += float(np.sum(low_slice * low_slice)) * inv_c
        self._pending_mid_e += float(np.sum(mid_slice * mid_slice)) * inv_c
        self._pending_high_e += float(np.sum(high_slice * high_slice)) * inv_c
        self._pending_count += n_frames

    def feed(self, chunk: NDArray[np.floating]) -> None:
        """Filter and accumulate one streaming chunk of mono or stereo floating-point audio."""
        if self._finalized:
            raise AudioProcessingError(
                "Cannot feed audio into a finalized StreamingBesselRgbAccumulator."
            )

        arr, channels = _validate_chunk_shape_and_dtype(chunk)
        if self._channels is not None and channels != self._channels:
            raise AudioProcessingError(
                f"Inconsistent channel count across chunks: expected {self._channels}, "
                f"got {channels}."
            )

        n_frames = int(arr.shape[0])
        if n_frames == 0:
            return

        _validate_chunk_values(arr)

        if self._channels is None:
            self._init_states(channels)

        if arr.ndim == 1:
            raw_f64 = np.ascontiguousarray(arr, dtype=np.float64).reshape(n_frames, 1)
        else:
            raw_f64 = np.ascontiguousarray(arr, dtype=np.float64)

        assert self._zi_low is not None
        assert self._zi_mid is not None
        assert self._zi_high is not None

        low_f64, self._zi_low = cast(
            "tuple[NDArray[np.float64], NDArray[np.float64]]",
            scipy_signal.sosfilt(self._bank.low_sos, raw_f64, axis=0, zi=self._zi_low),
        )
        mid_f64, self._zi_mid = cast(
            "tuple[NDArray[np.float64], NDArray[np.float64]]",
            scipy_signal.sosfilt(self._bank.mid_sos, raw_f64, axis=0, zi=self._zi_mid),
        )
        high_f64, self._zi_high = cast(
            "tuple[NDArray[np.float64], NDArray[np.float64]]",
            scipy_signal.sosfilt(self._bank.high_sos, raw_f64, axis=0, zi=self._zi_high),
        )

        # Ensure contiguous views for zero-copy reshape below
        low_f64 = np.ascontiguousarray(low_f64, dtype=np.float64)
        mid_f64 = np.ascontiguousarray(mid_f64, dtype=np.float64)
        high_f64 = np.ascontiguousarray(high_f64, dtype=np.float64)

        bucket_frames = self._base_bucket_frames
        offset = 0

        # 1. Close any in-progress partial bucket using only the needed prefix slice
        if self._pending_count > 0:
            need = bucket_frames - self._pending_count
            take = min(need, n_frames)
            self._accumulate_partial(
                raw_f64[:take],
                low_f64[:take],
                mid_f64[:take],
                high_f64[:take],
                channels,
            )
            offset = take
            if self._pending_count == bucket_frames:
                self._flush_pending_bucket()

        # 2. Vectorized reduction over all remaining full base-bucket blocks (zero chunk copy)
        remaining = n_frames - offset
        n_full = remaining // bucket_frames
        if n_full > 0:
            end = offset + n_full * bucket_frames
            width = bucket_frames * channels
            inv_c = 1.0 / float(channels)

            raw_blk = raw_f64[offset:end].reshape(n_full, width)
            low_blk = low_f64[offset:end].reshape(n_full, width)
            mid_blk = mid_f64[offset:end].reshape(n_full, width)
            high_blk = high_f64[offset:end].reshape(n_full, width)

            self._min_chunks.append(np.min(raw_blk, axis=1))
            self._max_chunks.append(np.max(raw_blk, axis=1))
            self._sum_sq_chunks.append(np.sum(raw_blk * raw_blk, axis=1) * inv_c)
            self._count_chunks.append(np.full(n_full, bucket_frames, dtype=np.int64))
            self._low_e_chunks.append(np.sum(low_blk * low_blk, axis=1) * inv_c)
            self._mid_e_chunks.append(np.sum(mid_blk * mid_blk, axis=1) * inv_c)
            self._high_e_chunks.append(np.sum(high_blk * high_blk, axis=1) * inv_c)
            offset = end

        # 3. Stash trailing < base_bucket_frames remainder into scalar accumulators
        if offset < n_frames:
            self._accumulate_partial(
                raw_f64[offset:],
                low_f64[offset:],
                mid_f64[offset:],
                high_f64[offset:],
                channels,
            )

        self._total_frames += n_frames

    def _finalize_level0(
        self,
        *,
        source_digest: str,
        stem_kind: StemKind,
        dtype: MipmapDType,
    ) -> tuple[MipmapPyramidHeader, _LevelStats]:
        if self._finalized:
            raise AudioProcessingError("StreamingBesselRgbAccumulator has already been finalized.")
        validate_sha256(source_digest, field_name="source_digest")
        _require_stem_kind(stem_kind)
        _require_mipmap_dtype(dtype)
        if self._total_frames <= 0:
            raise AudioProcessingError(
                "Cannot build a waveform mipmap from an empty (0-frame) audio stream."
            )

        self._finalized = True
        self._flush_pending_bucket()

        if len(self._min_chunks) == 1:
            level0 = _LevelStats(
                min_vals=self._min_chunks[0],
                max_vals=self._max_chunks[0],
                sum_sq=self._sum_sq_chunks[0],
                counts=self._count_chunks[0],
                low_e=self._low_e_chunks[0],
                mid_e=self._mid_e_chunks[0],
                high_e=self._high_e_chunks[0],
            )
        else:
            level0 = _LevelStats(
                min_vals=np.concatenate(self._min_chunks),
                max_vals=np.concatenate(self._max_chunks),
                sum_sq=np.concatenate(self._sum_sq_chunks),
                counts=np.concatenate(self._count_chunks),
                low_e=np.concatenate(self._low_e_chunks),
                mid_e=np.concatenate(self._mid_e_chunks),
                high_e=np.concatenate(self._high_e_chunks),
            )

        # Drop chunk lists promptly so peak RAM stays minimal during reduction
        self._min_chunks.clear()
        self._max_chunks.clear()
        self._sum_sq_chunks.clear()
        self._count_chunks.clear()
        self._low_e_chunks.clear()
        self._mid_e_chunks.clear()
        self._high_e_chunks.clear()

        header = MipmapPyramidHeader.for_audio(
            source_digest=source_digest,
            stem_kind=stem_kind,
            sample_rate_hz=self._sample_rate_hz,
            total_frames=self._total_frames,
            num_levels=self._num_levels,
            base_bucket_frames=self._base_bucket_frames,
            dtype=dtype,
            low_crossover_hz=self._bank.low_crossover_hz,
            high_crossover_hz=self._bank.high_crossover_hz,
        )
        return (header, level0)

    def finalize(
        self,
        *,
        source_digest: str,
        stem_kind: StemKind,
        dtype: MipmapDType = MipmapDType.FLOAT32,
    ) -> tuple[MipmapPyramidHeader, bytes]:
        """Finalize the pyramid into an immutable header and contiguous little-endian bytes."""
        header, level0 = self._finalize_level0(
            source_digest=source_digest,
            stem_kind=stem_kind,
            dtype=dtype,
        )
        buf = bytearray(header.total_payload_bytes)
        offset = 0
        for level_arr in _iter_level_arrays(level0, num_levels=self._num_levels, dtype=dtype):
            with memoryview(level_arr) as raw_mv, raw_mv.cast("B") as mv:
                end = offset + len(mv)
                buf[offset:end] = mv
                offset = end
        return (header, bytes(buf))

    def finalize_to_file(
        self,
        path: Path,
        *,
        source_digest: str,
        stem_kind: StemKind,
        dtype: MipmapDType = MipmapDType.FLOAT32,
    ) -> MipmapPyramidHeader:
        """Stream all pyramid levels directly into an atomic ``.msmp`` file on disk.

        Computes the streaming payload SHA-256 while writing each level without keeping
        a redundant full-payload ``bytes`` buffer in memory.
        """
        if not isinstance(path, Path) or not str(path).strip():
            raise ContractValidationError("path must be a non-empty Path.")
        header, level0 = self._finalize_level0(
            source_digest=source_digest,
            stem_kind=stem_kind,
            dtype=dtype,
        )
        _write_mipmap_streaming(
            path,
            header,
            _iter_level_arrays(level0, num_levels=self._num_levels, dtype=dtype),
        )
        return header


class BesselRgbMipmapBuilder:
    """10-level power-of-two Bessel 3-band RGB mipmap generator conforming to ``MipmapBuilder``."""

    def __init__(
        self,
        *,
        num_levels: int = MIPMAP_DEFAULT_LEVELS,
        base_bucket_frames: int = MIPMAP_DEFAULT_BASE_BUCKET_FRAMES,
        low_crossover_hz: float = MIPMAP_BAND_LOW_CROSSOVER_HZ,
        high_crossover_hz: float = MIPMAP_BAND_HIGH_CROSSOVER_HZ,
        chunk_frames: int = DEFAULT_MIPMAP_CHUNK_FRAMES,
    ) -> None:
        self._num_levels = _require_positive_int(num_levels, "num_levels")
        self._base_bucket_frames = _require_power_of_two(base_bucket_frames, "base_bucket_frames")
        self._low_crossover_hz, self._high_crossover_hz = _require_crossovers(
            low_crossover_hz,
            high_crossover_hz,
        )
        self._chunk_frames = _require_positive_int(chunk_frames, "chunk_frames")

    @property
    def num_levels(self) -> int:
        return self._num_levels

    @property
    def base_bucket_frames(self) -> int:
        return self._base_bucket_frames

    @property
    def low_crossover_hz(self) -> float:
        return self._low_crossover_hz

    @property
    def high_crossover_hz(self) -> float:
        return self._high_crossover_hz

    @property
    def chunk_frames(self) -> int:
        return self._chunk_frames

    def create_accumulator(self, *, sample_rate_hz: int) -> StreamingBesselRgbAccumulator:
        """Create a streaming accumulator bound to this builder's pyramid configuration."""
        return StreamingBesselRgbAccumulator(
            sample_rate_hz=sample_rate_hz,
            num_levels=self._num_levels,
            base_bucket_frames=self._base_bucket_frames,
            low_crossover_hz=self._low_crossover_hz,
            high_crossover_hz=self._high_crossover_hz,
        )

    def _feed_array(
        self,
        audio: NDArray[np.float32],
        *,
        sample_rate_hz: int,
    ) -> StreamingBesselRgbAccumulator:
        arr, _channels = _validate_chunk_shape_and_dtype(audio)
        total_frames = int(arr.shape[0])
        if total_frames <= 0:
            raise AudioProcessingError(
                "Cannot build a waveform mipmap from an empty (0-frame) audio array."
            )
        acc = self.create_accumulator(sample_rate_hz=sample_rate_hz)
        # Slice chunks directly (never materializing a full memmap copy upfront)
        for start in range(0, total_frames, self._chunk_frames):
            acc.feed(arr[start : start + self._chunk_frames])
        return acc

    def build_pyramid(
        self,
        audio: NDArray[np.float32],
        *,
        source_digest: str,
        stem_kind: StemKind,
        sample_rate_hz: int,
        dtype: MipmapDType = MipmapDType.FLOAT32,
    ) -> tuple[MipmapPyramidHeader, bytes]:
        """Build a contiguous 10-level RGB mipmap pyramid matching ``contracts.MipmapBuilder``."""
        validate_sha256(source_digest, field_name="source_digest")
        _require_stem_kind(stem_kind)
        _require_sample_rate(sample_rate_hz)
        _require_mipmap_dtype(dtype)
        acc = self._feed_array(audio, sample_rate_hz=sample_rate_hz)
        return acc.finalize(
            source_digest=source_digest,
            stem_kind=stem_kind,
            dtype=dtype,
        )

    def build_to_file(
        self,
        audio: NDArray[np.float32],
        path: Path,
        *,
        source_digest: str,
        stem_kind: StemKind,
        sample_rate_hz: int,
        dtype: MipmapDType = MipmapDType.FLOAT32,
    ) -> MipmapPyramidHeader:
        """Build and atomically write a ``.msmp`` file directly without full-payload RAM copy."""
        if not isinstance(path, Path) or not str(path).strip():
            raise ContractValidationError("path must be a non-empty Path.")
        validate_sha256(source_digest, field_name="source_digest")
        _require_stem_kind(stem_kind)
        _require_sample_rate(sample_rate_hz)
        _require_mipmap_dtype(dtype)
        acc = self._feed_array(audio, sample_rate_hz=sample_rate_hz)
        return acc.finalize_to_file(
            path,
            source_digest=source_digest,
            stem_kind=stem_kind,
            dtype=dtype,
        )


# ---------------------------------------------------------------------------
# 3. Binary `.msmp` Container Format Serialization & Validation
# ---------------------------------------------------------------------------


def _serialize_header_json(header: MipmapPyramidHeader, payload_sha256: str) -> bytes:
    payload: dict[str, object] = {
        "base_bucket_frames": header.base_bucket_frames,
        "dtype": header.dtype.value,
        "format_version": header.format_version,
        "high_crossover_hz": header.high_crossover_hz,
        "levels": [
            {
                "bucket_count": lvl.bucket_count,
                "byte_length": lvl.byte_length,
                "byte_offset": lvl.byte_offset,
                "frames_per_bucket": lvl.frames_per_bucket,
                "level_index": lvl.level_index,
            }
            for lvl in header.levels
        ],
        "low_crossover_hz": header.low_crossover_hz,
        "magic": header.magic,
        "payload_sha256": payload_sha256,
        "sample_rate_hz": header.sample_rate_hz,
        "source_digest": header.source_digest,
        "stem_kind": header.stem_kind.value,
        "summary_channels": header.summary_channels,
        "total_frames": header.total_frames,
    }
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _build_header_block(
    header: MipmapPyramidHeader,
    *,
    payload_sha256: str,
) -> tuple[bytes, int]:
    header_json = _serialize_header_json(header, payload_sha256)
    json_len = len(header_json)
    payload_offset = _align_up(_PREAMBLE_TOTAL_SIZE + json_len, MIPMAP_PAYLOAD_ALIGNMENT)
    if payload_offset > _MAX_HEADER_BYTES:
        raise CacheIntegrityError(
            f"Serialized mipmap header ({payload_offset} bytes) exceeds limit "
            f"({_MAX_HEADER_BYTES} bytes)."
        )
    pad_len = payload_offset - (_PREAMBLE_TOTAL_SIZE + json_len)
    padding = b"\x00" * pad_len

    preamble_prefix = _PREAMBLE_STRUCT.pack(
        _MAGIC_BYTES,
        header.format_version,
        0,  # flags
        payload_offset,
        header.total_payload_bytes,
        json_len,
        0,  # reserved
    )
    header_digest = hashlib.sha256(preamble_prefix + header_json + padding).digest()
    return (preamble_prefix + header_digest + header_json + padding, payload_offset)


def _make_temp_path(target: Path) -> Path:
    return target.with_name(
        f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    )


def _write_mipmap_streaming(
    path: Path,
    header: MipmapPyramidHeader,
    level_arrays: Iterator[MipmapArray],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    placeholder_block, payload_offset = _build_header_block(
        header,
        payload_sha256=_PLACEHOLDER_SHA256,
    )
    tmp_path = _make_temp_path(path)
    try:
        with tmp_path.open("wb") as fh:
            fh.write(placeholder_block)
            payload_hasher = hashlib.sha256()
            written_payload = 0
            for level_arr in level_arrays:
                with memoryview(level_arr) as raw_mv, raw_mv.cast("B") as mv:
                    payload_hasher.update(mv)
                    fh.write(mv)
                    written_payload += len(mv)
            if written_payload != header.total_payload_bytes:
                raise AudioProcessingError(
                    f"Mipmap payload byte count mismatch: expected {header.total_payload_bytes}, "
                    f"wrote {written_payload}."
                )
            final_block, final_offset = _build_header_block(
                header,
                payload_sha256=payload_hasher.hexdigest(),
            )
            if final_offset != payload_offset or len(final_block) != len(placeholder_block):
                raise AudioProcessingError(
                    "Internal error: finalized mipmap header size changed during streaming write."
                )
            fh.seek(0)
            fh.write(final_block)
            fh.flush()
        os.replace(tmp_path, path)
    except OSError as err:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise AudioProcessingError(f"Failed to write mipmap file {path}: {err}") from err
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def write_mipmap_file(
    path: Path,
    header: MipmapPyramidHeader,
    payload: bytes | bytearray | memoryview,
) -> Path:
    """Atomically write a validated ``MipmapPyramidHeader`` and raw payload to a ``.msmp`` file."""
    if not isinstance(path, Path) or not str(path).strip():
        raise ContractValidationError("path must be a non-empty Path.")
    if not isinstance(header, MipmapPyramidHeader):
        raise ContractValidationError(
            f"header must be a MipmapPyramidHeader, got {type(header).__name__}."
        )
    try:
        raw_mv = memoryview(payload)
    except TypeError as err:
        raise ContractValidationError(
            f"payload must support the buffer protocol, got {type(payload).__name__}."
        ) from err

    try:
        if not raw_mv.c_contiguous:
            raise ContractValidationError("payload buffer must be C-contiguous.")
        with raw_mv.cast("B") as mv:
            if len(mv) != header.total_payload_bytes:
                raise ContractValidationError(
                    f"payload length ({len(mv)} bytes) does not match header.total_payload_bytes "
                    f"({header.total_payload_bytes} bytes)."
                )
            payload_sha256 = hashlib.sha256(mv).hexdigest()
            header_block, _payload_offset = _build_header_block(
                header,
                payload_sha256=payload_sha256,
            )

            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = _make_temp_path(path)
            try:
                with tmp_path.open("wb") as fh:
                    fh.write(header_block)
                    fh.write(mv)
                    fh.flush()
                os.replace(tmp_path, path)
            except OSError as err:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                raise AudioProcessingError(f"Failed to write mipmap file {path}: {err}") from err
            except Exception:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                raise
    finally:
        raw_mv.release()
    return path


def _reject_json_constant(token: str) -> object:
    raise CacheIntegrityError(f"Non-standard JSON constant {token!r} in mipmap header.")


def _json_str(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise CacheIntegrityError(f"Header field {field_name!r} must be str.")
    return value


def _json_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CacheIntegrityError(f"Header field {field_name!r} must be int.")
    return value


def _json_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CacheIntegrityError(f"Header field {field_name!r} must be float.")
    fval = float(value)
    if not math.isfinite(fval):
        raise CacheIntegrityError(f"Header field {field_name!r} must be finite.")
    return fval


def _parse_header_from_file(path: Path) -> tuple[MipmapPyramidHeader, int, str]:
    """Validate `.msmp` binary preamble, alignment, padding, digest, JSON, and file size."""
    if not isinstance(path, Path) or not str(path).strip():
        raise ContractValidationError("path must be a non-empty Path.")
    if not path.is_file():
        raise CacheIntegrityError(f"Mipmap file does not exist: {path}")

    try:
        with path.open("rb") as fh:
            file_size = os.fstat(fh.fileno()).st_size
            if file_size < _PREAMBLE_TOTAL_SIZE:
                raise CacheIntegrityError(
                    f"Truncated mipmap file {path}: size {file_size} bytes < "
                    f"{_PREAMBLE_TOTAL_SIZE} bytes."
                )

            preamble = fh.read(_PREAMBLE_TOTAL_SIZE)
            if len(preamble) != _PREAMBLE_TOTAL_SIZE:
                raise CacheIntegrityError(f"Failed to read mipmap preamble from {path}.")

            preamble_prefix = preamble[:_PREAMBLE_PREFIX_SIZE]
            stored_header_digest = preamble[_PREAMBLE_PREFIX_SIZE:_PREAMBLE_TOTAL_SIZE]
            (
                magic,
                format_version,
                flags,
                payload_offset,
                payload_byte_length,
                header_json_length,
                reserved,
            ) = _PREAMBLE_STRUCT.unpack(preamble_prefix)

            if magic != _MAGIC_BYTES:
                raise CacheIntegrityError(
                    f"Invalid mipmap magic in {path}: expected {_MAGIC_BYTES!r}, got {magic!r}."
                )
            if format_version != MIPMAP_FORMAT_VERSION:
                raise CacheIntegrityError(
                    f"Unsupported mipmap format version in {path}: expected "
                    f"{MIPMAP_FORMAT_VERSION}, got {format_version}."
                )
            if flags != 0 or reserved != 0:
                raise CacheIntegrityError(
                    f"Non-zero reserved header flags in {path}: flags={flags}, reserved={reserved}."
                )
            if header_json_length <= 0:
                raise CacheIntegrityError(
                    f"Invalid header_json_length ({header_json_length}) in {path}."
                )
            expected_offset = _align_up(
                _PREAMBLE_TOTAL_SIZE + header_json_length,
                MIPMAP_PAYLOAD_ALIGNMENT,
            )
            if payload_offset != expected_offset or payload_offset > _MAX_HEADER_BYTES:
                raise CacheIntegrityError(
                    f"Invalid or misaligned payload_offset ({payload_offset}) in {path}: "
                    f"expected canonical {MIPMAP_PAYLOAD_ALIGNMENT}-byte aligned offset "
                    f"{expected_offset}."
                )
            if payload_offset > file_size:
                raise CacheIntegrityError(
                    f"Truncated mipmap header in {path}: payload_offset ({payload_offset}) "
                    f"exceeds file size ({file_size})."
                )

            header_and_pad_len = payload_offset - _PREAMBLE_TOTAL_SIZE
            header_and_pad = fh.read(header_and_pad_len)
            if len(header_and_pad) != header_and_pad_len:
                raise CacheIntegrityError(f"Truncated mipmap metadata block in {path}.")
    except CacheIntegrityError:
        raise
    except OSError as err:
        raise CacheIntegrityError(f"Failed to read mipmap file {path}: {err}") from err

    header_json_bytes = header_and_pad[:header_json_length]
    padding_bytes = header_and_pad[header_json_length:]
    if any(padding_bytes):
        raise CacheIntegrityError(f"Non-zero header alignment padding detected in {path}.")

    computed_header_digest = hashlib.sha256(preamble_prefix + header_and_pad).digest()
    if not hmac.compare_digest(computed_header_digest, stored_header_digest):
        raise CacheIntegrityError(f"Mipmap header SHA-256 verification failed for {path}.")

    try:
        raw_obj = json.loads(
            header_json_bytes.decode("utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as err:
        raise CacheIntegrityError(f"Corrupted mipmap JSON metadata in {path}: {err}") from err

    if not isinstance(raw_obj, Mapping):
        raise CacheIntegrityError(f"Mipmap JSON header root must be an object in {path}.")

    try:
        raw_levels = raw_obj["levels"]
        if not isinstance(raw_levels, list) or not (1 <= len(raw_levels) <= _MAX_MIPMAP_LEVELS):
            raise CacheIntegrityError(
                f"Header 'levels' must be a list of 1..{_MAX_MIPMAP_LEVELS} items in {path}."
            )

        total_frames = _json_int(raw_obj["total_frames"], "total_frames")
        if not (1 <= total_frames <= _MAX_TOTAL_FRAMES):
            raise CacheIntegrityError(
                f"Header 'total_frames' ({total_frames}) out of allowed bounds in {path}."
            )
        base_bucket_frames = _json_int(raw_obj["base_bucket_frames"], "base_bucket_frames")
        if not (1 <= base_bucket_frames <= _MAX_BASE_BUCKET_FRAMES):
            raise CacheIntegrityError(
                f"Header 'base_bucket_frames' ({base_bucket_frames}) out of allowed bounds "
                f"in {path}."
            )

        levels: list[MipmapLevelHeader] = []
        for idx, item in enumerate(raw_levels):
            if not isinstance(item, Mapping):
                raise CacheIntegrityError(f"Header levels[{idx}] must be an object in {path}.")
            levels.append(
                MipmapLevelHeader(
                    level_index=_json_int(item["level_index"], f"levels[{idx}].level_index"),
                    frames_per_bucket=_json_int(
                        item["frames_per_bucket"],
                        f"levels[{idx}].frames_per_bucket",
                    ),
                    bucket_count=_json_int(item["bucket_count"], f"levels[{idx}].bucket_count"),
                    byte_offset=_json_int(item["byte_offset"], f"levels[{idx}].byte_offset"),
                    byte_length=_json_int(item["byte_length"], f"levels[{idx}].byte_length"),
                )
            )

        payload_sha256 = validate_sha256(
            _json_str(raw_obj["payload_sha256"], "payload_sha256"),
            field_name="payload_sha256",
        )
        header = MipmapPyramidHeader(
            source_digest=_json_str(raw_obj["source_digest"], "source_digest"),
            stem_kind=StemKind(_json_str(raw_obj["stem_kind"], "stem_kind")),
            sample_rate_hz=_json_int(raw_obj["sample_rate_hz"], "sample_rate_hz"),
            total_frames=total_frames,
            levels=tuple(levels),
            dtype=MipmapDType(_json_str(raw_obj["dtype"], "dtype")),
            summary_channels=_json_int(raw_obj["summary_channels"], "summary_channels"),
            base_bucket_frames=base_bucket_frames,
            low_crossover_hz=_json_float(raw_obj["low_crossover_hz"], "low_crossover_hz"),
            high_crossover_hz=_json_float(raw_obj["high_crossover_hz"], "high_crossover_hz"),
            magic=_json_str(raw_obj["magic"], "magic"),
            format_version=_json_int(raw_obj["format_version"], "format_version"),
        )
    except CacheIntegrityError:
        raise
    except (KeyError, ValueError, TypeError, OverflowError, ContractValidationError) as err:
        raise CacheIntegrityError(f"Invalid mipmap header fields in {path}: {err}") from err

    if header.format_version != format_version:
        raise CacheIntegrityError(
            f"Preamble format_version ({format_version}) mismatches JSON format_version "
            f"({header.format_version}) in {path}."
        )
    if payload_byte_length != header.total_payload_bytes:
        raise CacheIntegrityError(
            f"Preamble payload_byte_length ({payload_byte_length}) mismatches header "
            f"total_payload_bytes ({header.total_payload_bytes}) in {path}."
        )
    expected_file_size = payload_offset + payload_byte_length
    if file_size != expected_file_size:
        raise CacheIntegrityError(
            f"Mipmap file size mismatch in {path}: expected {expected_file_size} bytes "
            f"(header {payload_offset} + payload {payload_byte_length}), got {file_size} bytes."
        )

    return (header, payload_offset, payload_sha256)


def read_mipmap_header(path: Path) -> MipmapPyramidHeader:
    """Read and strictly validate the ``MipmapPyramidHeader`` of a ``.msmp`` file in O(1)."""
    header, _payload_offset, _payload_sha256 = _parse_header_from_file(path)
    return header


# ---------------------------------------------------------------------------
# 4. Zero-Copy `MemoryMappedMipmap` Reader & GPU Viewport Slicing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MipmapSlice:
    """O(1) level/bucket slice result tailored for zero-copy ``wgpu-py`` buffer uploads.

    Explicitly separates the caller's requested frame window from the bucket-aligned
    sample boundaries (``first_bucket_frame`` .. ``covered_end_frame``) so WGSL shaders
    align waveform columns to the sample grid with zero horizontal drift during panning.
    """

    level: MipmapLevelHeader
    requested_start_frame: int
    requested_end_frame: int
    clamped_start_frame: int
    clamped_end_frame: int
    start_bucket: int
    end_bucket: int
    first_bucket_frame: int
    covered_end_frame: int
    buckets: MipmapArray
    dtype: MipmapDType
    byte_offset_in_payload: int
    byte_length: int
    _mmap_ref: mmap.mmap | None = field(default=None, repr=False, compare=False)
    _mmap_byte_offset: int = field(default=0, repr=False, compare=False)

    @property
    def bucket_count(self) -> int:
        return self.end_bucket - self.start_bucket

    @property
    def is_empty(self) -> bool:
        return self.bucket_count == 0

    def as_bytes_view(self) -> memoryview:
        """Return a read-only 1D unsigned-byte ``memoryview`` for zero-copy ``wgpu`` uploads.

        For zero-copy slices (``copy=False``), the returned ``memoryview`` borrows directly
        from the backing ``mmap.mmap`` so :meth:`MemoryMappedMipmap.close` cannot unmap live
        pages until the caller releases the view (``mv.release()`` or ``with`` block).
        """
        if self.buckets.size == 0:
            return memoryview(b"")
        if self._mmap_ref is not None:
            if self._mmap_ref.closed:
                raise AudioProcessingError(
                    "Backing MemoryMappedMipmap has been closed; use copy=True to detach slices."
                )
            with memoryview(self._mmap_ref) as full_mv:
                start = self._mmap_byte_offset
                return full_mv[start : start + self.byte_length].toreadonly()
        arr = (
            self.buckets if self.buckets.flags.c_contiguous else np.ascontiguousarray(self.buckets)
        )
        with memoryview(arr) as raw_mv:
            return raw_mv.cast("B").toreadonly()


class MemoryMappedMipmap:
    """Zero-copy read-only ``numpy.memmap`` view over a validated ``.msmp`` pyramid file."""

    def __init__(
        self,
        *,
        path: Path,
        header: MipmapPyramidHeader,
        payload_offset: int,
        payload_sha256: str,
        memmap: MipmapMemmap,
    ) -> None:
        self._path = path
        self._header = header
        self._payload_offset = payload_offset
        self._in_mmap_offset = payload_offset % mmap.ALLOCATIONGRANULARITY
        self._payload_sha256 = payload_sha256
        self._memmap: MipmapMemmap | None = memmap
        self._closed = False

        # Precompute integer (start_bucket, end_bucket) bounds per level (zero retained views)
        ranges: list[tuple[int, int]] = []
        cursor = 0
        for lvl in header.levels:
            end = cursor + lvl.bucket_count
            ranges.append((cursor, end))
            cursor = end
        self._level_bucket_ranges: tuple[tuple[int, int], ...] = tuple(ranges)

    @classmethod
    def open(
        cls,
        path: Path,
        *,
        expected_source_digest: str | None = None,
        verify_payload: bool = False,
    ) -> MemoryMappedMipmap:
        """Open a ``.msmp`` file via zero-copy read-only ``numpy.memmap`` with strict validation."""
        if expected_source_digest is not None:
            validate_sha256(expected_source_digest, field_name="expected_source_digest")

        header, payload_offset, payload_sha256 = _parse_header_from_file(path)
        if expected_source_digest is not None and header.source_digest != expected_source_digest:
            raise CacheIntegrityError(
                f"Mipmap source_digest mismatch in {path}: expected {expected_source_digest}, "
                f"got {header.source_digest}."
            )

        np_dtype = _numpy_le_dtype(header.dtype)
        try:
            mm = cast(
                "MipmapMemmap",
                np.memmap(
                    path,
                    dtype=np_dtype,
                    mode="r",
                    offset=payload_offset,
                    shape=(header.total_buckets, MIPMAP_SUMMARY_CHANNELS),
                ),
            )
        except (OSError, ValueError) as err:
            raise CacheIntegrityError(f"Failed to memory-map mipmap file {path}: {err}") from err

        instance = cls(
            path=path,
            header=header,
            payload_offset=payload_offset,
            payload_sha256=payload_sha256,
            memmap=mm,
        )
        if verify_payload:
            try:
                instance.verify_payload_integrity()
            except Exception:
                instance.close()
                raise
        return instance

    @property
    def path(self) -> Path:
        return self._path

    @property
    def header(self) -> MipmapPyramidHeader:
        return self._header

    @property
    def payload_offset(self) -> int:
        return self._payload_offset

    @property
    def payload_sha256(self) -> str:
        return self._payload_sha256

    @property
    def dtype(self) -> MipmapDType:
        return self._header.dtype

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _require_open(self) -> MipmapMemmap:
        if self._closed or self._memmap is None:
            raise AudioProcessingError(f"MemoryMappedMipmap for {self._path} is closed.")
        return self._memmap

    @property
    def raw_memmap(self) -> MipmapMemmap:
        """Expose the underlying read-only ``numpy.memmap`` of shape ``(total_buckets, 6)``."""
        return self._require_open()

    def close(self) -> None:
        """Explicitly unmap and release the OS file handle (Windows-safe, idempotent).

        Raises :class:`AudioProcessingError` without leaking the handle if any zero-copy
        ``memoryview`` from :meth:`payload_bytes_view` or :meth:`MipmapSlice.as_bytes_view`
        is still active; releasing those views and retrying :meth:`close` succeeds cleanly.
        """
        if self._closed:
            return
        mm = self._memmap
        if mm is None:
            self._closed = True
            return
        raw_mmap = cast("mmap.mmap | None", getattr(mm, "_mmap", None))
        if raw_mmap is not None:
            try:
                raw_mmap.close()
            except BufferError as err:
                raise AudioProcessingError(
                    "Cannot close MemoryMappedMipmap while exported buffer views are still "
                    "alive; release zero-copy memoryviews or request copy=True."
                ) from err
        self._closed = True
        self._memmap = None

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def verify_payload_integrity(self) -> None:
        """Stream-verify the entire mapped payload against the header's ``payload_sha256``."""
        hasher = hashlib.sha256()
        with self.payload_bytes_view() as mv:
            total = len(mv)
            for pos in range(0, total, _VERIFY_STREAM_BYTES):
                hasher.update(mv[pos : pos + _VERIFY_STREAM_BYTES])
        actual = hasher.hexdigest()
        if not hmac.compare_digest(actual, self._payload_sha256):
            raise CacheIntegrityError(
                f"Mipmap payload SHA-256 mismatch in {self._path}: expected "
                f"{self._payload_sha256}, got {actual}."
            )

    def select_level(self, frames_per_pixel: float) -> MipmapLevelHeader:
        """Select the coarsest level whose bucket size does not exceed ``frames_per_pixel``."""
        return self._header.select_level(frames_per_pixel)

    def _validate_level_index(self, level_index: int) -> int:
        idx = _require_int(level_index, "level_index")
        if not (0 <= idx < len(self._header.levels)):
            raise ContractValidationError(
                f"level_index must be in [0, {len(self._header.levels)}), got {idx}."
            )
        return idx

    def level_view(self, level_index: int, *, copy: bool = False) -> MipmapArray:
        """Return an O(1) zero-copy view (or independent copy) of a full pyramid level."""
        mm = self._require_open()
        idx = self._validate_level_index(level_index)
        start, end = self._level_bucket_ranges[idx]
        view: MipmapArray = mm[start:end]
        return view.copy() if copy else view

    def slice_buckets(
        self,
        level_index: int,
        start_bucket: int,
        end_bucket: int,
        *,
        copy: bool = False,
    ) -> MipmapArray:
        """Return an O(1) zero-copy view (or copy) of buckets ``[start_bucket, end_bucket)``."""
        mm = self._require_open()
        idx = self._validate_level_index(level_index)
        s = _require_int(start_bucket, "start_bucket")
        e = _require_int(end_bucket, "end_bucket")
        level = self._header.levels[idx]
        if s < 0 or e < s or e > level.bucket_count:
            raise ContractValidationError(
                f"Bucket range [{s}, {e}) out of bounds for level {idx} "
                f"(bucket_count={level.bucket_count})."
            )
        base_start, _base_end = self._level_bucket_ranges[idx]
        view: MipmapArray = mm[base_start + s : base_start + e]
        return view.copy() if copy else view

    def query_frame_range(
        self,
        start_frame: int,
        end_frame: int,
        *,
        frames_per_pixel: float | None = None,
        level_index: int | None = None,
        viewport_width_px: float | None = None,
        copy: bool = False,
    ) -> MipmapSlice:
        """Extract an O(1) viewport-aligned bucket slice covering ``[start_frame, end_frame)``.

        Out-of-bounds viewports (``start_frame < 0`` or ``end_frame > total_frames``)
        are clamped gracefully; non-overlapping windows return an empty ``(0, 6)`` slice.
        At most one of ``frames_per_pixel``, ``level_index``, or ``viewport_width_px``
        may be supplied (defaults to level 0 if none are given).
        """
        mm = self._require_open()
        req_start = _require_int(start_frame, "start_frame")
        req_end = _require_int(end_frame, "end_frame")
        if req_end < req_start:
            raise ContractValidationError(
                f"end_frame ({req_end}) must be >= start_frame ({req_start})."
            )

        selectors = sum(
            opt is not None for opt in (frames_per_pixel, level_index, viewport_width_px)
        )
        if selectors > 1:
            raise ContractValidationError(
                "Specify at most one of frames_per_pixel, level_index, or viewport_width_px."
            )

        if level_index is not None:
            level = self._header.levels[self._validate_level_index(level_index)]
        elif frames_per_pixel is not None:
            level = self._header.select_level(frames_per_pixel)
        elif viewport_width_px is not None:
            width_px = _require_finite_float(viewport_width_px, "viewport_width_px")
            if width_px <= 0.0:
                raise ContractValidationError(
                    f"viewport_width_px must be > 0, got {viewport_width_px}."
                )
            span = req_end - req_start
            if span == 0:
                level = self._header.levels[0]
            else:
                level = self._header.select_level(span / width_px)
        else:
            level = self._header.levels[0]

        total_frames = self._header.total_frames
        clamped_start = max(0, min(req_start, total_frames))
        clamped_end = max(clamped_start, min(req_end, total_frames))
        bytes_per_bucket = MIPMAP_SUMMARY_CHANNELS * self._header.dtype.byte_width
        base_start, _base_end = self._level_bucket_ranges[level.level_index]

        if clamped_start == clamped_end:
            empty_view: MipmapArray = mm[base_start:base_start]
            buckets: MipmapArray = empty_view.copy() if copy else empty_view
            return MipmapSlice(
                level=level,
                requested_start_frame=req_start,
                requested_end_frame=req_end,
                clamped_start_frame=clamped_start,
                clamped_end_frame=clamped_end,
                start_bucket=0,
                end_bucket=0,
                first_bucket_frame=0,
                covered_end_frame=0,
                buckets=buckets,
                dtype=self._header.dtype,
                byte_offset_in_payload=level.byte_offset,
                byte_length=0,
            )

        fpb = level.frames_per_bucket
        start_bucket = clamped_start // fpb
        end_bucket = min(level.bucket_count, (clamped_end + fpb - 1) // fpb)
        first_bucket_frame = start_bucket * fpb
        covered_end_frame = min(total_frames, end_bucket * fpb)
        view: MipmapArray = mm[base_start + start_bucket : base_start + end_bucket]
        buckets = view.copy() if copy else view
        byte_offset_in_payload = level.byte_offset + start_bucket * bytes_per_bucket
        byte_length = (end_bucket - start_bucket) * bytes_per_bucket
        raw_mmap = None if copy else cast("mmap.mmap | None", getattr(mm, "_mmap", None))
        return MipmapSlice(
            level=level,
            requested_start_frame=req_start,
            requested_end_frame=req_end,
            clamped_start_frame=clamped_start,
            clamped_end_frame=clamped_end,
            start_bucket=start_bucket,
            end_bucket=end_bucket,
            first_bucket_frame=first_bucket_frame,
            covered_end_frame=covered_end_frame,
            buckets=buckets,
            dtype=self._header.dtype,
            byte_offset_in_payload=byte_offset_in_payload,
            byte_length=byte_length,
            _mmap_ref=raw_mmap,
            _mmap_byte_offset=self._in_mmap_offset + byte_offset_in_payload,
        )

    def payload_bytes_view(self) -> memoryview:
        """Return a zero-copy 1D byte ``memoryview`` backed directly by the OS ``mmap``."""
        mm = self._require_open()
        raw_mmap = cast("mmap.mmap | None", getattr(mm, "_mmap", None))
        if raw_mmap is not None:
            with memoryview(raw_mmap) as full_mv:
                start = self._in_mmap_offset
                return full_mv[start : start + self._header.total_payload_bytes].toreadonly()
        with memoryview(mm) as raw_mv:
            return raw_mv.cast("B").toreadonly()


# ---------------------------------------------------------------------------
# 5. Content-Addressed `MipmapCacheKey` & `MipmapCacheStore`
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MipmapCacheKey:
    """Content-addressed SHA-256 cache key for a persisted ``.msmp`` mipmap pyramid."""

    source_digest: str
    stem_kind: StemKind
    sample_rate_hz: int
    dtype: MipmapDType = MipmapDType.FLOAT32
    num_levels: int = MIPMAP_DEFAULT_LEVELS
    base_bucket_frames: int = MIPMAP_DEFAULT_BASE_BUCKET_FRAMES
    low_crossover_hz: float = MIPMAP_BAND_LOW_CROSSOVER_HZ
    high_crossover_hz: float = MIPMAP_BAND_HIGH_CROSSOVER_HZ
    format_version: int = MIPMAP_FORMAT_VERSION

    def __post_init__(self) -> None:
        validate_sha256(self.source_digest, field_name="source_digest")
        _require_stem_kind(self.stem_kind)
        sr = _require_sample_rate(self.sample_rate_hz)
        _require_mipmap_dtype(self.dtype)
        _require_positive_int(self.num_levels, "num_levels")
        _require_power_of_two(self.base_bucket_frames, "base_bucket_frames")
        _require_crossovers(self.low_crossover_hz, self.high_crossover_hz, sample_rate_hz=sr)
        fv = _require_positive_int(self.format_version, "format_version")
        if fv != MIPMAP_FORMAT_VERSION:
            raise ContractValidationError(
                f"format_version must be {MIPMAP_FORMAT_VERSION}, got {fv}."
            )

    @classmethod
    def from_header(cls, header: MipmapPyramidHeader) -> MipmapCacheKey:
        """Construct the matching cache key directly from a ``MipmapPyramidHeader``."""
        if not isinstance(header, MipmapPyramidHeader):
            raise ContractValidationError(
                f"header must be a MipmapPyramidHeader, got {type(header).__name__}."
            )
        return cls(
            source_digest=header.source_digest,
            stem_kind=header.stem_kind,
            sample_rate_hz=header.sample_rate_hz,
            dtype=header.dtype,
            num_levels=len(header.levels),
            base_bucket_frames=header.base_bucket_frames,
            low_crossover_hz=header.low_crossover_hz,
            high_crossover_hz=header.high_crossover_hz,
            format_version=header.format_version,
        )

    def digest(self) -> str:
        """Compute deterministic SHA-256 hex digest from all pyramid parameters."""
        canonical = json.dumps(
            {
                "base_bucket_frames": self.base_bucket_frames,
                "dtype": self.dtype.value,
                "format_version": self.format_version,
                "high_crossover_hz": _canonical_float(self.high_crossover_hz),
                "low_crossover_hz": _canonical_float(self.low_crossover_hz),
                "num_levels": self.num_levels,
                "sample_rate_hz": self.sample_rate_hz,
                "source_digest": self.source_digest,
                "stem_kind": self.stem_kind.value,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def relative_cache_path(self, extension: str = MIPMAP_FILE_EXTENSION) -> str:
        """Return deterministic sharded relative path under ``cache_dir``."""
        if not isinstance(extension, str) or not _CACHE_EXT_RE.fullmatch(extension):
            raise ContractValidationError(
                "extension must match '.[alnum]+' with no path separators or traversal, "
                f"got {extension!r}."
            )
        return f"mipmaps/{self.source_digest[:2]}/{self.digest()}{extension}"


def _header_matches_key(header: MipmapPyramidHeader, key: MipmapCacheKey) -> bool:
    return (
        header.source_digest == key.source_digest
        and header.stem_kind is key.stem_kind
        and header.sample_rate_hz == key.sample_rate_hz
        and header.dtype is key.dtype
        and len(header.levels) == key.num_levels
        and header.base_bucket_frames == key.base_bucket_frames
        and math.isclose(header.low_crossover_hz, key.low_crossover_hz, rel_tol=0.0, abs_tol=1e-9)
        and math.isclose(header.high_crossover_hz, key.high_crossover_hz, rel_tol=0.0, abs_tol=1e-9)
        and header.format_version == key.format_version
    )


_INPROC_QUOTA_LOCKS_GUARD: Final[threading.Lock] = threading.Lock()
_INPROC_QUOTA_LOCKS: dict[Path, threading.Lock] = {}


def _get_inproc_quota_lock(root: Path) -> threading.Lock:
    resolved = root.resolve()
    with _INPROC_QUOTA_LOCKS_GUARD:
        lock = _INPROC_QUOTA_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _INPROC_QUOTA_LOCKS[resolved] = lock
        return lock


class _FcntlModuleProtocol(Protocol):
    LOCK_EX: int
    LOCK_UN: int

    def flock(self, fd: int, operation: int) -> None: ...


class _MsvcrtModuleProtocol(Protocol):
    LK_NBLCK: int
    LK_UNLCK: int

    def locking(self, fd: int, mode: int, nbytes: int) -> None: ...


@contextlib.contextmanager
def _cross_process_quota_lock(mipmaps_root: Path) -> Generator[None]:
    """Serialize mipmap cache quota enforcement across threads and spawned subprocesses."""
    mipmaps_root.mkdir(parents=True, exist_ok=True)
    lock_path = mipmaps_root / ".quota.lock"
    thread_lock = _get_inproc_quota_lock(mipmaps_root)

    with thread_lock:
        fcntl_mod: _FcntlModuleProtocol | None = None
        try:
            fcntl_mod = cast("_FcntlModuleProtocol", importlib.import_module("fcntl"))
        except ImportError:
            fcntl_mod = None

        if fcntl_mod is not None:
            with lock_path.open("a+b") as lock_fh:
                fcntl_mod.flock(lock_fh.fileno(), fcntl_mod.LOCK_EX)
                try:
                    yield
                finally:
                    with contextlib.suppress(OSError):
                        fcntl_mod.flock(lock_fh.fileno(), fcntl_mod.LOCK_UN)
            return

        msvcrt_mod = cast("_MsvcrtModuleProtocol", importlib.import_module("msvcrt"))
        with lock_path.open("a+b") as lock_fh:
            if os.fstat(lock_fh.fileno()).st_size == 0:
                lock_fh.write(b"\x00")
                lock_fh.flush()
            lock_fh.seek(0)
            deadline = time.monotonic() + 30.0
            locked = False
            while True:
                try:
                    msvcrt_mod.locking(lock_fh.fileno(), msvcrt_mod.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)
            try:
                yield
            finally:
                if locked:
                    with contextlib.suppress(OSError):
                        lock_fh.seek(0)
                        msvcrt_mod.locking(lock_fh.fileno(), msvcrt_mod.LK_UNLCK, 1)


class MipmapCacheStore:
    """Content-addressed ``.msmp`` disk cache under ``AppDirectoryLayout.mipmaps_cache_dir``."""

    def __init__(
        self,
        *,
        mipmaps_dir: Path | None = None,
        layout: AppDirectoryLayout | None = None,
        directory_provider: DirectoryProvider | None = None,
        cache_quota_bytes: int | None = None,
    ) -> None:
        if cache_quota_bytes is not None:
            _require_positive_int(cache_quota_bytes, "cache_quota_bytes")

        if mipmaps_dir is not None:
            if not isinstance(mipmaps_dir, Path) or not str(mipmaps_dir).strip():
                raise ContractValidationError("mipmaps_dir must be a non-empty Path.")
            self._mipmaps_dir = mipmaps_dir
            self._quota_bytes = cache_quota_bytes
        elif layout is not None:
            if not isinstance(layout, AppDirectoryLayout):
                raise ContractValidationError("layout must be an AppDirectoryLayout.")
            self._mipmaps_dir = layout.mipmaps_cache_dir
            self._quota_bytes = (
                cache_quota_bytes if cache_quota_bytes is not None else layout.cache_quota_bytes
            )
        else:
            provider: DirectoryProvider = (
                PlatformDirectoryProvider(cache_quota_bytes=cache_quota_bytes)
                if directory_provider is None
                else directory_provider
            )
            resolved = provider.resolve()
            self._mipmaps_dir = resolved.mipmaps_cache_dir
            self._quota_bytes = (
                cache_quota_bytes if cache_quota_bytes is not None else resolved.cache_quota_bytes
            )

    @property
    def mipmaps_dir(self) -> Path:
        return self._mipmaps_dir

    @property
    def cache_quota_bytes(self) -> int | None:
        return self._quota_bytes

    def resolve_path(self, key: MipmapCacheKey) -> Path:
        """Resolve the sharded ``.msmp`` path inside ``mipmaps_dir`` for ``key``."""
        if not isinstance(key, MipmapCacheKey):
            raise ContractValidationError(
                f"key must be a MipmapCacheKey, got {type(key).__name__}."
            )
        return self._mipmaps_dir / key.source_digest[:2] / f"{key.digest()}{MIPMAP_FILE_EXTENSION}"

    def contains(self, key: MipmapCacheKey) -> bool:
        """Return True iff a structurally valid, key-matching ``.msmp`` exists for ``key``."""
        path = self.resolve_path(key)
        if not path.is_file():
            return False
        try:
            header = read_mipmap_header(path)
        except CacheIntegrityError:
            return False
        return _header_matches_key(header, key)

    def total_cache_bytes(self) -> int:
        """Return total disk footprint in bytes of all cached ``.msmp`` files."""
        root = self._mipmaps_dir
        if not root.exists():
            return 0
        total = 0
        for path in root.rglob(f"*{MIPMAP_FILE_EXTENSION}"):
            if path.is_file():
                with contextlib.suppress(OSError):
                    total += path.stat().st_size
        return total

    def _evict_to_quota_locked(
        self,
        *,
        protected_paths: frozenset[Path] = frozenset(),
    ) -> tuple[Path, ...]:
        if self._quota_bytes is None:
            return ()
        root = self._mipmaps_dir
        if not root.exists():
            return ()

        entries: list[tuple[int, int, Path]] = []
        total = 0
        protected_resolved = {p.resolve() for p in protected_paths}
        for path in root.rglob(f"*{MIPMAP_FILE_EXTENSION}"):
            try:
                if not path.is_file():
                    continue
                st = path.stat()
            except OSError:
                continue
            total += st.st_size
            entries.append((st.st_mtime_ns, st.st_size, path))

        if total <= self._quota_bytes:
            return ()

        entries.sort(key=lambda item: (item[0], str(item[2])))
        evicted: list[Path] = []
        for _mtime, size, path in entries:
            if total <= self._quota_bytes:
                break
            if path.resolve() in protected_resolved:
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                total -= size
                continue
            except OSError:
                continue
            total -= size
            evicted.append(path)
            with contextlib.suppress(OSError):
                if path.parent != root and not any(path.parent.iterdir()):
                    path.parent.rmdir()
        return tuple(evicted)

    def evict_to_quota(
        self,
        *,
        protected_paths: frozenset[Path] = frozenset(),
    ) -> tuple[Path, ...]:
        """Evict oldest ``.msmp`` entries until total cache size fits within quota."""
        if self._quota_bytes is None or not self._mipmaps_dir.exists():
            return ()
        with _cross_process_quota_lock(self._mipmaps_dir):
            return self._evict_to_quota_locked(protected_paths=protected_paths)

    def _finalize_quota_for_written_file(self, written: Path) -> Path:
        if self._quota_bytes is None:
            return written
        file_size = written.stat().st_size
        if file_size > self._quota_bytes:
            with contextlib.suppress(OSError):
                written.unlink(missing_ok=True)
            raise AudioProcessingError(
                f"Mipmap artifact {written.name} ({file_size} bytes) exceeds configured "
                f"cache_quota_bytes ({self._quota_bytes} bytes)."
            )
        self._evict_to_quota_locked(protected_paths=frozenset({written}))
        return written

    def _assert_header_fits_quota(self, path: Path, header: MipmapPyramidHeader) -> None:
        if self._quota_bytes is None:
            return
        header_block, _payload_offset = _build_header_block(
            header,
            payload_sha256=_PLACEHOLDER_SHA256,
        )
        expected_size = len(header_block) + header.total_payload_bytes
        if expected_size > self._quota_bytes:
            raise AudioProcessingError(
                f"Mipmap artifact {path.name} ({expected_size} bytes) exceeds configured "
                f"cache_quota_bytes ({self._quota_bytes} bytes)."
            )

    def put(
        self,
        key: MipmapCacheKey,
        header: MipmapPyramidHeader,
        payload: bytes | bytearray | memoryview,
    ) -> Path:
        """Atomically persist a validated pyramid under ``key`` and enforce optional quota."""
        path = self.resolve_path(key)
        if not isinstance(header, MipmapPyramidHeader):
            raise ContractValidationError(
                f"header must be a MipmapPyramidHeader, got {type(header).__name__}."
            )
        if not _header_matches_key(header, key):
            raise ContractValidationError(
                "MipmapPyramidHeader parameters do not match the supplied MipmapCacheKey."
            )

        if self._quota_bytes is None:
            return write_mipmap_file(path, header, payload)

        with _cross_process_quota_lock(self._mipmaps_dir):
            self._assert_header_fits_quota(path, header)
            written = write_mipmap_file(path, header, payload)
            return self._finalize_quota_for_written_file(written)

    def put_from_accumulator(
        self,
        key: MipmapCacheKey,
        accumulator: StreamingBesselRgbAccumulator,
    ) -> tuple[MipmapPyramidHeader, Path]:
        """Stream-finalize an accumulator directly into ``key``'s cache path without RAM copy."""
        path = self.resolve_path(key)
        if (
            accumulator.sample_rate_hz != key.sample_rate_hz
            or accumulator.num_levels != key.num_levels
            or accumulator.base_bucket_frames != key.base_bucket_frames
            or not math.isclose(
                accumulator.crossover_bank.low_crossover_hz,
                key.low_crossover_hz,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or not math.isclose(
                accumulator.crossover_bank.high_crossover_hz,
                key.high_crossover_hz,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        ):
            raise ContractValidationError(
                "StreamingBesselRgbAccumulator configuration does not match MipmapCacheKey."
            )

        if self._quota_bytes is None:
            header = accumulator.finalize_to_file(
                path,
                source_digest=key.source_digest,
                stem_kind=key.stem_kind,
                dtype=key.dtype,
            )
            return (header, path)

        with _cross_process_quota_lock(self._mipmaps_dir):
            if not accumulator.is_finalized and accumulator.total_frames > 0:
                preview_hdr = MipmapPyramidHeader.for_audio(
                    source_digest=key.source_digest,
                    stem_kind=key.stem_kind,
                    sample_rate_hz=key.sample_rate_hz,
                    total_frames=accumulator.total_frames,
                    num_levels=key.num_levels,
                    base_bucket_frames=key.base_bucket_frames,
                    dtype=key.dtype,
                    low_crossover_hz=key.low_crossover_hz,
                    high_crossover_hz=key.high_crossover_hz,
                )
                self._assert_header_fits_quota(path, preview_hdr)
            header = accumulator.finalize_to_file(
                path,
                source_digest=key.source_digest,
                stem_kind=key.stem_kind,
                dtype=key.dtype,
            )
            self._finalize_quota_for_written_file(path)
            return (header, path)

    def open(
        self,
        key: MipmapCacheKey,
        *,
        verify_payload: bool = False,
    ) -> MemoryMappedMipmap:
        """Open a cached ``.msmp`` via zero-copy ``numpy.memmap`` and verify key match."""
        path = self.resolve_path(key)
        mm = MemoryMappedMipmap.open(
            path,
            expected_source_digest=key.source_digest,
            verify_payload=verify_payload,
        )
        if not _header_matches_key(mm.header, key):
            mm.close()
            raise CacheIntegrityError(
                f"Cached mipmap header in {path} does not match requested MipmapCacheKey."
            )
        with contextlib.suppress(OSError):
            os.utime(path, None)
        return mm


# ---------------------------------------------------------------------------
# 6. Cancellable Background OS Subprocess Worker (`spawn` context)
# ---------------------------------------------------------------------------


class _MipmapSubprocessCancelled(BaseException):
    """Internal control-flow signal raised on SIGTERM inside a spawned mipmap worker."""


@dataclass(frozen=True, slots=True)
class _MipmapWorkerPayload:
    """Lightweight pickleable job descriptor (zero audio or mipmap arrays over IPC)."""

    job_id: str
    source_path: str
    source_format: MipmapSourceFormat
    source_digest: str | None
    verify_source_digest: bool
    stem_kind: StemKind
    sample_rate_hz: int
    raw_channels: int
    dtype: MipmapDType
    num_levels: int
    base_bucket_frames: int
    low_crossover_hz: float
    high_crossover_hz: float
    chunk_frames: int
    mipmaps_dir: str
    cache_quota_bytes: int | None
    output_path: str | None
    use_cache: bool = False
    force_rebuild: bool = False


@dataclass(frozen=True, slots=True)
class MipmapJobResult:
    """Lightweight metadata returned from a spawned mipmap worker (zero payload IPC copy)."""

    job_id: str
    worker_pid: int
    cache_key: MipmapCacheKey
    output_path: Path
    header: MipmapPyramidHeader

    def open_memmap(self, *, verify_payload: bool = False) -> MemoryMappedMipmap:
        """Open the generated ``.msmp`` artifact via zero-copy ``numpy.memmap``."""
        return MemoryMappedMipmap.open(
            self.output_path,
            expected_source_digest=self.header.source_digest,
            verify_payload=verify_payload,
        )


def _cleanup_pid_temp_files(search_dirs: Sequence[Path], pid: int) -> None:
    pattern = f".*.{pid}.*.tmp"
    seen: set[Path] = set()
    for root in search_dirs:
        if not root.exists():
            continue
        resolved = root.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        for tmp_file in root.rglob(pattern):
            with contextlib.suppress(OSError):
                tmp_file.unlink(missing_ok=True)


def _resolve_source_format(source_path: Path, requested: MipmapSourceFormat) -> MipmapSourceFormat:
    if requested is not MipmapSourceFormat.AUTO:
        return requested
    if source_path.suffix.lower() == ".f32":
        return MipmapSourceFormat.RAW_F32_MEMMAP
    return MipmapSourceFormat.SOUNDFILE


def _stream_source_into_accumulator(
    source_path: Path,
    *,
    source_format: MipmapSourceFormat,
    sample_rate_hz: int,
    raw_channels: int,
    chunk_frames: int,
    accumulator: StreamingBesselRgbAccumulator,
    progress_callback: Callable[[int, int], None],
) -> None:
    resolved_fmt = _resolve_source_format(source_path, source_format)

    if resolved_fmt is MipmapSourceFormat.RAW_F32_MEMMAP:
        mm = open_stem_memmap(source_path, channels=raw_channels)
        try:
            total_frames = int(mm.shape[0])
            processed = 0
            for start in range(0, total_frames, chunk_frames):
                chunk = mm[start : start + chunk_frames]
                accumulator.feed(chunk)
                processed += int(chunk.shape[0])
                progress_callback(processed, total_frames)
        finally:
            raw_mm = getattr(mm, "_mmap", None)
            del mm
            if raw_mm is not None:
                with contextlib.suppress(OSError, BufferError):
                    raw_mm.close()
        return

    # SoundFile path (.wav, .flac, .ogg, .aiff, .mp3, ...)
    if not source_path.is_file():
        raise AudioProcessingError(f"Source audio file does not exist: {source_path}")

    processed = 0
    try:
        with sf.SoundFile(source_path, mode="r") as sound_fh:
            native_sr = int(sound_fh.samplerate)
            native_channels = int(sound_fh.channels)
            total_frames_est = max(0, int(sound_fh.frames))
            if native_channels in (1, 2) and native_sr == sample_rate_hz:
                for block in sound_fh.blocks(
                    blocksize=chunk_frames,
                    dtype="float32",
                    always_2d=True,
                ):
                    if block.shape[0] == 0:
                        continue
                    f32_block = cast("NDArray[np.float32]", block)
                    accumulator.feed(f32_block)
                    processed += int(f32_block.shape[0])
                    progress_callback(processed, max(total_frames_est, processed))
                return
    except (AudioProcessingError, ContractValidationError, CacheIntegrityError):
        raise
    except (OSError, RuntimeError, ValueError) as err:
        if processed > 0:
            raise AudioProcessingError(
                f"Mid-stream audio decode failure in {source_path} after {processed} frames: {err}"
            ) from err
        # Fall through to decode_audio_file only when zero frames were fed (e.g. M4A/AAC/.stem.m4a)

    # Fallback path: >2ch surround downmix, resampling, or ffmpeg container decode (.m4a/.aac)
    decoded = decode_audio_file(source_path, target_sample_rate_hz=sample_rate_hz)
    total_frames = int(decoded.audio.shape[0])
    processed = 0
    for start in range(0, total_frames, chunk_frames):
        chunk = decoded.audio[start : start + chunk_frames]
        accumulator.feed(chunk)
        processed += int(chunk.shape[0])
        progress_callback(processed, total_frames)


def _mipmap_child_entrypoint(payload: _MipmapWorkerPayload, conn: Connection) -> None:
    """Spawned OS child process generating and atomically persisting a ``.msmp`` file."""
    pid = os.getpid()
    source_path = Path(payload.source_path)
    mipmaps_dir = Path(payload.mipmaps_dir)
    explicit_output = Path(payload.output_path) if payload.output_path is not None else None
    cleanup_dirs: list[Path] = [mipmaps_dir]
    if explicit_output is not None:
        cleanup_dirs.append(explicit_output.parent)

    def _on_sigterm(_signum: int, _frame: object) -> None:
        raise _MipmapSubprocessCancelled("Mipmap subprocess received SIGTERM.")

    prev_sigterm: Callable[[int, FrameType | None], object] | int | signal.Handlers | None = None
    sigterm_installed = False
    with contextlib.suppress(ValueError, OSError):
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        sigterm_installed = True

    try:
        conn.send(("started", pid))

        if not source_path.is_file():
            raise AudioProcessingError(f"Source audio file does not exist: {source_path}")

        if payload.source_digest is None:
            resolved_digest = compute_streaming_sha256(source_path)
        else:
            resolved_digest = validate_sha256(payload.source_digest, field_name="source_digest")
            if payload.verify_source_digest:
                actual_sha = compute_streaming_sha256(source_path)
                if not hmac.compare_digest(actual_sha, resolved_digest):
                    raise CacheIntegrityError(
                        f"Source file SHA-256 mismatch for {source_path}: expected "
                        f"{resolved_digest}, got {actual_sha}."
                    )

        cache_key = MipmapCacheKey(
            source_digest=resolved_digest,
            stem_kind=payload.stem_kind,
            sample_rate_hz=payload.sample_rate_hz,
            dtype=payload.dtype,
            num_levels=payload.num_levels,
            base_bucket_frames=payload.base_bucket_frames,
            low_crossover_hz=payload.low_crossover_hz,
            high_crossover_hz=payload.high_crossover_hz,
        )

        # Reuse valid on-disk cache immediately after hashing when source_digest was auto-computed
        if payload.use_cache and not payload.force_rebuild and explicit_output is None:
            cache_store = MipmapCacheStore(
                mipmaps_dir=mipmaps_dir,
                cache_quota_bytes=payload.cache_quota_bytes,
            )
            cached_path = cache_store.resolve_path(cache_key)
            if cached_path.is_file():
                try:
                    cached_header = read_mipmap_header(cached_path)
                    if _header_matches_key(cached_header, cache_key):
                        with contextlib.suppress(OSError):
                            os.utime(cached_path, None)
                        conn.send(
                            (
                                "done",
                                MipmapJobResult(
                                    job_id=payload.job_id,
                                    worker_pid=pid,
                                    cache_key=cache_key,
                                    output_path=cached_path,
                                    header=cached_header,
                                ),
                            )
                        )
                        return
                except CacheIntegrityError:
                    pass

        accumulator = StreamingBesselRgbAccumulator(
            sample_rate_hz=payload.sample_rate_hz,
            num_levels=payload.num_levels,
            base_bucket_frames=payload.base_bucket_frames,
            low_crossover_hz=payload.low_crossover_hz,
            high_crossover_hz=payload.high_crossover_hz,
        )

        def _report_progress(processed: int, total: int) -> None:
            with contextlib.suppress(BrokenPipeError, EOFError, OSError):
                conn.send(("progress", processed, total))

        _stream_source_into_accumulator(
            source_path,
            source_format=payload.source_format,
            sample_rate_hz=payload.sample_rate_hz,
            raw_channels=payload.raw_channels,
            chunk_frames=payload.chunk_frames,
            accumulator=accumulator,
            progress_callback=_report_progress,
        )

        if explicit_output is not None:
            header = accumulator.finalize_to_file(
                explicit_output,
                source_digest=resolved_digest,
                stem_kind=payload.stem_kind,
                dtype=payload.dtype,
            )
            written_path = explicit_output
        else:
            store = MipmapCacheStore(
                mipmaps_dir=mipmaps_dir,
                cache_quota_bytes=payload.cache_quota_bytes,
            )
            header, written_path = store.put_from_accumulator(cache_key, accumulator)

        result = MipmapJobResult(
            job_id=payload.job_id,
            worker_pid=pid,
            cache_key=cache_key,
            output_path=written_path,
            header=header,
        )
        conn.send(("done", result))
    except _MipmapSubprocessCancelled:
        _cleanup_pid_temp_files(cleanup_dirs, pid)
    except Exception as err:
        _cleanup_pid_temp_files(cleanup_dirs, pid)
        with contextlib.suppress(BrokenPipeError, EOFError, OSError):
            conn.send(("error", type(err).__name__, str(err)))
    finally:
        if sigterm_installed:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(
                    signal.SIGTERM,
                    signal.SIG_DFL if prev_sigterm is None else prev_sigterm,
                )
        with contextlib.suppress(OSError):
            conn.close()


_ERROR_CLASS_MAP: Final[Mapping[str, type[Exception]]] = {
    "CacheIntegrityError": CacheIntegrityError,
    "ContractValidationError": ContractValidationError,
    "AudioProcessingError": AudioProcessingError,
}


def _reconstruct_worker_error(error_type: str, message: str) -> Exception:
    exc_cls = _ERROR_CLASS_MAP.get(error_type, AudioProcessingError)
    return exc_cls(message)


@dataclass
class MipmapJob:
    """Handle for tracking, awaiting, and cancelling a background mipmap subprocess job."""

    job_id: str
    _payload: _MipmapWorkerPayload | None
    _pool: MipmapWorkerPool | None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _done_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _running_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _state: MipmapJobState = MipmapJobState.QUEUED
    _worker_pid: int | None = None
    _processed_frames: int = 0
    _total_frames: int = 0
    _result: MipmapJobResult | None = None
    _error: Exception | None = None
    _cancel_requested: bool = False
    _cancel_grace_seconds: float = DEFAULT_MIPMAP_CANCEL_GRACE_SECONDS
    _process: SpawnProcess | None = field(default=None, repr=False)
    _parent_conn: Connection | None = field(default=None, repr=False)
    _watcher_thread: threading.Thread | None = field(default=None, repr=False)

    @classmethod
    def _completed_from_cache(cls, result: MipmapJobResult) -> MipmapJob:
        job = cls(
            job_id=result.job_id,
            _payload=None,
            _pool=None,
            _state=MipmapJobState.SUCCEEDED,
            _worker_pid=result.worker_pid,
            _processed_frames=result.header.total_frames,
            _total_frames=result.header.total_frames,
            _result=result,
        )
        job._running_event.set()
        job._done_event.set()
        return job

    @property
    def state(self) -> MipmapJobState:
        with self._lock:
            return self._state

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            return self._worker_pid

    @property
    def progress(self) -> tuple[int, int]:
        with self._lock:
            return (self._processed_frames, self._total_frames)

    @property
    def is_done(self) -> bool:
        return self._done_event.is_set()

    def wait_until_running(self, timeout: float | None = None) -> bool:
        """Wait until the spawned child subprocess starts (or the job finishes)."""
        return self._running_event.wait(timeout=timeout) and self.state is MipmapJobState.RUNNING

    def cancel(self, *, grace_seconds: float = DEFAULT_MIPMAP_CANCEL_GRACE_SECONDS) -> bool:
        """Immediately cancel this job, cleanly reaping any spawned OS subprocess."""
        if self._pool is None:
            return False
        return self._pool._cancel_job(self, grace_seconds=grace_seconds)

    def result(self, timeout: float | None = None) -> MipmapJobResult:
        """Block until the mipmap job completes and return its lightweight result descriptor."""
        if not self._done_event.wait(timeout=timeout):
            raise TimeoutError(f"Mipmap job {self.job_id!r} did not complete within timeout.")
        with self._lock:
            if self._state is MipmapJobState.CANCELLED:
                raise MipmapCancelledError(f"Mipmap job {self.job_id!r} was cancelled.")
            if self._error is not None:
                raise self._error
            if self._result is None:
                raise AudioProcessingError(f"Mipmap job {self.job_id!r} finished without a result.")
            return self._result


def _validate_and_build_worker_payload(
    *,
    source_path: Path | str,
    stem_kind: StemKind,
    sample_rate_hz: int,
    mipmaps_dir: Path | str,
    source_digest: str | None,
    verify_source_digest: bool,
    source_format: MipmapSourceFormat,
    raw_channels: int,
    dtype: MipmapDType,
    num_levels: int,
    base_bucket_frames: int,
    low_crossover_hz: float,
    high_crossover_hz: float,
    chunk_frames: int,
    cache_quota_bytes: int | None,
    output_path: Path | str | None,
    use_cache: bool,
    force_rebuild: bool,
) -> _MipmapWorkerPayload:
    if not isinstance(source_path, (Path, str)) or not str(source_path).strip():
        raise ContractValidationError("source_path must be non-empty.")
    if not isinstance(mipmaps_dir, (Path, str)) or not str(mipmaps_dir).strip():
        raise ContractValidationError("mipmaps_dir must be non-empty.")
    if not isinstance(source_format, MipmapSourceFormat):
        raise ContractValidationError(
            f"source_format must be a MipmapSourceFormat, got {source_format!r}."
        )
    if source_digest is not None:
        validate_sha256(source_digest, field_name="source_digest")
    elif verify_source_digest:
        raise ContractValidationError(
            "verify_source_digest=True requires an explicit source_digest."
        )

    _require_stem_kind(stem_kind)
    sr = _require_sample_rate(sample_rate_hz)
    ch = _require_int(raw_channels, "raw_channels")
    if ch not in (1, 2):
        raise ContractValidationError(f"raw_channels must be 1 or 2, got {ch}.")
    _require_mipmap_dtype(dtype)
    n_lvl = _require_positive_int(num_levels, "num_levels")
    base_b = _require_power_of_two(base_bucket_frames, "base_bucket_frames")
    lo_hz, hi_hz = _require_crossovers(low_crossover_hz, high_crossover_hz, sample_rate_hz=sr)
    chk = _require_positive_int(chunk_frames, "chunk_frames")
    if cache_quota_bytes is not None:
        _require_positive_int(cache_quota_bytes, "cache_quota_bytes")
    out_str: str | None = None
    if output_path is not None:
        if not isinstance(output_path, (Path, str)) or not str(output_path).strip():
            raise ContractValidationError("output_path must be non-empty when provided.")
        out_str = str(Path(output_path))

    return _MipmapWorkerPayload(
        job_id=uuid.uuid4().hex,
        source_path=str(Path(source_path)),
        source_format=source_format,
        source_digest=source_digest,
        verify_source_digest=bool(verify_source_digest),
        stem_kind=stem_kind,
        sample_rate_hz=sr,
        raw_channels=ch,
        dtype=dtype,
        num_levels=n_lvl,
        base_bucket_frames=base_b,
        low_crossover_hz=lo_hz,
        high_crossover_hz=hi_hz,
        chunk_frames=chk,
        mipmaps_dir=str(Path(mipmaps_dir)),
        cache_quota_bytes=cache_quota_bytes,
        output_path=out_str,
        use_cache=bool(use_cache),
        force_rebuild=bool(force_rebuild),
    )


class MipmapWorkerPool:
    """Bounded ``spawn`` OS subprocess pool (1..3 workers) for background mipmap generation."""

    def __init__(self, *, max_workers: int = DEFAULT_MIPMAP_POOL_WORKERS) -> None:
        workers = _require_positive_int(max_workers, "max_workers")
        if workers > MAX_MIPMAP_POOL_WORKERS:
            raise ContractValidationError(
                f"max_workers must be in [1, {MAX_MIPMAP_POOL_WORKERS}], got {workers}."
            )
        self._max_workers = workers
        self._mp_ctx = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        self._queued: deque[MipmapJob] = deque()
        self._active: dict[str, MipmapJob] = {}
        self._closed = False

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    @property
    def queued_count(self) -> int:
        with self._lock:
            return len(self._queued)

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.shutdown(cancel_active=True)

    def submit(
        self,
        *,
        source_path: Path | str,
        stem_kind: StemKind,
        sample_rate_hz: int,
        mipmaps_dir: Path | str,
        source_digest: str | None = None,
        verify_source_digest: bool = False,
        source_format: MipmapSourceFormat = MipmapSourceFormat.AUTO,
        raw_channels: int = 2,
        dtype: MipmapDType = MipmapDType.FLOAT32,
        num_levels: int = MIPMAP_DEFAULT_LEVELS,
        base_bucket_frames: int = MIPMAP_DEFAULT_BASE_BUCKET_FRAMES,
        low_crossover_hz: float = MIPMAP_BAND_LOW_CROSSOVER_HZ,
        high_crossover_hz: float = MIPMAP_BAND_HIGH_CROSSOVER_HZ,
        chunk_frames: int = DEFAULT_MIPMAP_CHUNK_FRAMES,
        cache_quota_bytes: int | None = None,
        output_path: Path | str | None = None,
        use_cache: bool = False,
        force_rebuild: bool = False,
    ) -> MipmapJob:
        """Enqueue a background subprocess mipmap build and return its ``MipmapJob`` handle."""
        payload = _validate_and_build_worker_payload(
            source_path=source_path,
            stem_kind=stem_kind,
            sample_rate_hz=sample_rate_hz,
            mipmaps_dir=mipmaps_dir,
            source_digest=source_digest,
            verify_source_digest=verify_source_digest,
            source_format=source_format,
            raw_channels=raw_channels,
            dtype=dtype,
            num_levels=num_levels,
            base_bucket_frames=base_bucket_frames,
            low_crossover_hz=low_crossover_hz,
            high_crossover_hz=high_crossover_hz,
            chunk_frames=chunk_frames,
            cache_quota_bytes=cache_quota_bytes,
            output_path=output_path,
            use_cache=use_cache,
            force_rebuild=force_rebuild,
        )
        job = MipmapJob(job_id=payload.job_id, _payload=payload, _pool=self)

        with self._lock:
            if self._closed:
                raise AudioProcessingError("MipmapWorkerPool is already shut down.")
            self._queued.append(job)
            self._dispatch_locked()
        return job

    def _dispatch_locked(self) -> None:
        while not self._closed and len(self._active) < self._max_workers and self._queued:
            job = self._queued.popleft()
            payload = job._payload
            if payload is None:
                continue
            with job._lock:
                if job._cancel_requested or job._state is MipmapJobState.CANCELLED:
                    continue
                parent_conn, child_conn = self._mp_ctx.Pipe(duplex=False)
                proc = self._mp_ctx.Process(
                    target=_mipmap_child_entrypoint,
                    args=(payload, child_conn),
                    name=f"mashup-mipmap-{job.job_id[:8]}",
                    daemon=False,
                )
                job._process = proc
                job._parent_conn = parent_conn
                job._state = MipmapJobState.RUNNING

            try:
                proc.start()
            except Exception as err:
                with contextlib.suppress(OSError):
                    child_conn.close()
                with contextlib.suppress(OSError):
                    parent_conn.close()
                with contextlib.suppress(OSError, ValueError):
                    proc.close()
                with job._lock:
                    job._process = None
                    job._parent_conn = None
                    job._error = AudioProcessingError(
                        f"Failed to spawn mipmap worker subprocess: {err}"
                    )
                    job._state = MipmapJobState.FAILED
                job._running_event.set()
                job._done_event.set()
                continue

            child_conn.close()
            with job._lock:
                job._worker_pid = proc.pid

            self._active[job.job_id] = job
            watcher = threading.Thread(
                target=self._watch_job,
                args=(job, proc, parent_conn),
                name=f"mashup-mipmap-watch-{job.job_id[:8]}",
                daemon=True,
            )
            with job._lock:
                job._watcher_thread = watcher
            watcher.start()

    @staticmethod
    def _cleanup_dirs_for_payload(payload: _MipmapWorkerPayload | None) -> list[Path]:
        if payload is None:
            return []
        dirs = [Path(payload.mipmaps_dir)]
        if payload.output_path is not None:
            dirs.append(Path(payload.output_path).parent)
        return dirs

    def _watch_job(
        self,
        job: MipmapJob,
        proc: SpawnProcess,
        parent_conn: Connection,
    ) -> None:
        final_result: MipmapJobResult | None = None
        final_error: Exception | None = None
        child_pid = proc.pid

        try:
            while True:
                with job._lock:
                    if job._cancel_requested:
                        break
                try:
                    ready = parent_conn.poll(0.05)
                except (OSError, ValueError):
                    break

                if ready:
                    try:
                        msg = parent_conn.recv()
                    except (EOFError, OSError, ValueError):
                        break
                    if not isinstance(msg, tuple) or not msg:
                        continue
                    kind = msg[0]
                    if kind == "started":
                        child_pid = int(msg[1])
                        with job._lock:
                            job._worker_pid = child_pid
                        job._running_event.set()
                    elif kind == "progress":
                        with job._lock:
                            job._processed_frames = int(msg[1])
                            job._total_frames = int(msg[2])
                        job._running_event.set()
                    elif kind == "done":
                        final_result = cast("MipmapJobResult", msg[1])
                        break
                    elif kind == "error":
                        final_error = _reconstruct_worker_error(str(msg[1]), str(msg[2]))
                        break
                elif not proc.is_alive():
                    # Drain any remaining buffered pipe messages flushed before child exit
                    try:
                        while parent_conn.poll(0.0):
                            msg = parent_conn.recv()
                            if not isinstance(msg, tuple) or not msg:
                                continue
                            if msg[0] == "started":
                                child_pid = int(msg[1])
                                with job._lock:
                                    job._worker_pid = child_pid
                                job._running_event.set()
                            elif msg[0] == "progress":
                                with job._lock:
                                    job._processed_frames = int(msg[1])
                                    job._total_frames = int(msg[2])
                                job._running_event.set()
                            elif msg[0] == "done":
                                final_result = cast("MipmapJobResult", msg[1])
                                break
                            elif msg[0] == "error":
                                final_error = _reconstruct_worker_error(str(msg[1]), str(msg[2]))
                                break
                    except (EOFError, OSError, ValueError):
                        pass
                    break
        finally:
            with contextlib.suppress(OSError):
                parent_conn.close()

            with job._lock:
                cancelled = job._cancel_requested
                grace = job._cancel_grace_seconds

            if cancelled:
                self._terminate_process(proc, grace_seconds=grace)
            else:
                proc.join()

            exit_code: int | None = None
            with contextlib.suppress(OSError, ValueError):
                exit_code = proc.exitcode
            with contextlib.suppress(OSError, ValueError):
                proc.close()

            if child_pid is not None and (
                cancelled or final_error is not None or final_result is None
            ):
                _cleanup_pid_temp_files(self._cleanup_dirs_for_payload(job._payload), child_pid)

            with job._lock:
                if job._cancel_requested or job._state is MipmapJobState.CANCELLED:
                    job._state = MipmapJobState.CANCELLED
                elif final_result is not None:
                    job._result = final_result
                    job._state = MipmapJobState.SUCCEEDED
                elif final_error is not None:
                    job._error = final_error
                    job._state = MipmapJobState.FAILED
                else:
                    job._error = AudioProcessingError(
                        f"Mipmap worker subprocess exited unexpectedly (exitcode={exit_code})."
                    )
                    job._state = MipmapJobState.FAILED
                job._process = None
                job._parent_conn = None
                job._watcher_thread = None

            with self._lock:
                self._active.pop(job.job_id, None)
                self._dispatch_locked()

            job._running_event.set()
            job._done_event.set()

    @staticmethod
    def _terminate_process(proc: SpawnProcess, *, grace_seconds: float) -> None:
        with contextlib.suppress(OSError, ValueError):
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=max(0.05, grace_seconds))
        with contextlib.suppress(OSError, ValueError):
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=2.0)
        with contextlib.suppress(OSError, ValueError):
            if not proc.is_alive():
                proc.join(timeout=0.0)

    def _cancel_job(self, job: MipmapJob, *, grace_seconds: float) -> bool:
        with self._lock:
            if job in self._queued:
                self._queued.remove(job)
                with job._lock:
                    job._cancel_requested = True
                    job._state = MipmapJobState.CANCELLED
                    job._running_event.set()
                    job._done_event.set()
                return True

            with job._lock:
                if job._state in (MipmapJobState.SUCCEEDED, MipmapJobState.FAILED):
                    return False
                if job._state is MipmapJobState.CANCELLED and job._done_event.is_set():
                    return True
                job._cancel_requested = True
                job._cancel_grace_seconds = max(0.05, grace_seconds)
                proc = job._process
                watcher = job._watcher_thread
                child_pid = job._worker_pid

        if proc is not None:
            with contextlib.suppress(OSError, ValueError):
                if proc.is_alive():
                    proc.terminate()
        if watcher is not None and watcher is not threading.current_thread():
            watcher.join(timeout=max(2.0, grace_seconds + 2.5))
            if proc is not None:
                with contextlib.suppress(OSError, ValueError):
                    if proc.is_alive():
                        proc.kill()
                watcher.join(timeout=2.0)
        if child_pid is not None:
            _cleanup_pid_temp_files(self._cleanup_dirs_for_payload(job._payload), child_pid)
        return job.state is MipmapJobState.CANCELLED

    def cancel_all(self, *, grace_seconds: float = DEFAULT_MIPMAP_CANCEL_GRACE_SECONDS) -> None:
        """Cancel all currently queued and active mipmap jobs while keeping the pool open."""
        with self._lock:
            queued_jobs = list(self._queued)
            self._queued.clear()
            active_jobs = list(self._active.values())

        for job in queued_jobs:
            with job._lock:
                job._cancel_requested = True
                job._state = MipmapJobState.CANCELLED
                job._running_event.set()
                job._done_event.set()

        for job in active_jobs:
            self._cancel_job(job, grace_seconds=grace_seconds)

    def shutdown(
        self,
        *,
        cancel_active: bool = True,
        grace_seconds: float = DEFAULT_MIPMAP_CANCEL_GRACE_SECONDS,
    ) -> None:
        """Stop accepting new jobs and cancel or drain all active/queued subprocess workers."""
        with self._lock:
            self._closed = True
            queued_jobs = list(self._queued)
            self._queued.clear()
            active_jobs = list(self._active.values())

        for job in queued_jobs:
            with job._lock:
                job._cancel_requested = True
                job._state = MipmapJobState.CANCELLED
                job._running_event.set()
                job._done_event.set()

        if cancel_active:
            for job in active_jobs:
                self._cancel_job(job, grace_seconds=grace_seconds)
        else:
            for job in active_jobs:
                job._done_event.wait()


class BackgroundMipmapWorker:
    """High-level facade pairing :class:`MipmapCacheStore` with :class:`MipmapWorkerPool`."""

    def __init__(
        self,
        *,
        cache_store: MipmapCacheStore | None = None,
        layout: AppDirectoryLayout | None = None,
        directory_provider: DirectoryProvider | None = None,
        pool: MipmapWorkerPool | None = None,
        max_workers: int = DEFAULT_MIPMAP_POOL_WORKERS,
        use_cache: bool = True,
        num_levels: int = MIPMAP_DEFAULT_LEVELS,
        base_bucket_frames: int = MIPMAP_DEFAULT_BASE_BUCKET_FRAMES,
        low_crossover_hz: float = MIPMAP_BAND_LOW_CROSSOVER_HZ,
        high_crossover_hz: float = MIPMAP_BAND_HIGH_CROSSOVER_HZ,
        chunk_frames: int = DEFAULT_MIPMAP_CHUNK_FRAMES,
    ) -> None:
        if cache_store is not None:
            if not isinstance(cache_store, MipmapCacheStore):
                raise ContractValidationError("cache_store must be a MipmapCacheStore.")
            self._cache_store = cache_store
        else:
            self._cache_store = MipmapCacheStore(
                layout=layout,
                directory_provider=directory_provider,
            )

        if pool is not None:
            if not isinstance(pool, MipmapWorkerPool):
                raise ContractValidationError("pool must be a MipmapWorkerPool.")
            self._pool = pool
            self._owns_pool = False
        else:
            self._pool = MipmapWorkerPool(max_workers=max_workers)
            self._owns_pool = True

        self._use_cache = bool(use_cache)
        self._num_levels = _require_positive_int(num_levels, "num_levels")
        self._base_bucket_frames = _require_power_of_two(base_bucket_frames, "base_bucket_frames")
        self._low_crossover_hz, self._high_crossover_hz = _require_crossovers(
            low_crossover_hz,
            high_crossover_hz,
        )
        self._chunk_frames = _require_positive_int(chunk_frames, "chunk_frames")

    @property
    def cache_store(self) -> MipmapCacheStore:
        return self._cache_store

    @property
    def pool(self) -> MipmapWorkerPool:
        return self._pool

    def submit(
        self,
        *,
        source_path: Path | str,
        stem_kind: StemKind,
        sample_rate_hz: int,
        source_digest: str | None = None,
        verify_source_digest: bool = False,
        source_format: MipmapSourceFormat = MipmapSourceFormat.AUTO,
        raw_channels: int = 2,
        dtype: MipmapDType = MipmapDType.FLOAT32,
        chunk_frames: int | None = None,
        output_path: Path | str | None = None,
        force_rebuild: bool = False,
    ) -> MipmapJob:
        """Submit a background mipmap build, short-circuiting on valid cache hits when enabled."""
        effective_chunk = self._chunk_frames if chunk_frames is None else chunk_frames
        # Always validate all arguments and pool liveness before consulting disk cache
        _validate_and_build_worker_payload(
            source_path=source_path,
            stem_kind=stem_kind,
            sample_rate_hz=sample_rate_hz,
            mipmaps_dir=self._cache_store.mipmaps_dir,
            source_digest=source_digest,
            verify_source_digest=verify_source_digest,
            source_format=source_format,
            raw_channels=raw_channels,
            dtype=dtype,
            num_levels=self._num_levels,
            base_bucket_frames=self._base_bucket_frames,
            low_crossover_hz=self._low_crossover_hz,
            high_crossover_hz=self._high_crossover_hz,
            chunk_frames=effective_chunk,
            cache_quota_bytes=self._cache_store.cache_quota_bytes,
            output_path=output_path,
            use_cache=self._use_cache,
            force_rebuild=force_rebuild,
        )
        if self._pool.is_closed:
            raise AudioProcessingError("MipmapWorkerPool is already shut down.")

        if (
            self._use_cache
            and not force_rebuild
            and not verify_source_digest
            and output_path is None
            and source_digest is not None
        ):
            cache_key = MipmapCacheKey(
                source_digest=source_digest,
                stem_kind=stem_kind,
                sample_rate_hz=sample_rate_hz,
                dtype=dtype,
                num_levels=self._num_levels,
                base_bucket_frames=self._base_bucket_frames,
                low_crossover_hz=self._low_crossover_hz,
                high_crossover_hz=self._high_crossover_hz,
            )
            cached_path = self._cache_store.resolve_path(cache_key)
            if cached_path.is_file():
                try:
                    header = read_mipmap_header(cached_path)
                    if _header_matches_key(header, cache_key):
                        with contextlib.suppress(OSError):
                            os.utime(cached_path, None)
                        return MipmapJob._completed_from_cache(
                            MipmapJobResult(
                                job_id=uuid.uuid4().hex,
                                worker_pid=os.getpid(),
                                cache_key=cache_key,
                                output_path=cached_path,
                                header=header,
                            )
                        )
                except CacheIntegrityError:
                    pass

        return self._pool.submit(
            source_path=source_path,
            stem_kind=stem_kind,
            sample_rate_hz=sample_rate_hz,
            mipmaps_dir=self._cache_store.mipmaps_dir,
            source_digest=source_digest,
            verify_source_digest=verify_source_digest,
            source_format=source_format,
            raw_channels=raw_channels,
            dtype=dtype,
            num_levels=self._num_levels,
            base_bucket_frames=self._base_bucket_frames,
            low_crossover_hz=self._low_crossover_hz,
            high_crossover_hz=self._high_crossover_hz,
            chunk_frames=effective_chunk,
            cache_quota_bytes=self._cache_store.cache_quota_bytes,
            output_path=output_path,
            use_cache=self._use_cache,
            force_rebuild=force_rebuild,
        )

    def build_or_load(
        self,
        *,
        source_path: Path | str,
        stem_kind: StemKind,
        sample_rate_hz: int,
        source_digest: str | None = None,
        verify_source_digest: bool = False,
        source_format: MipmapSourceFormat = MipmapSourceFormat.AUTO,
        raw_channels: int = 2,
        dtype: MipmapDType = MipmapDType.FLOAT32,
        force_rebuild: bool = False,
        verify_payload: bool = False,
        timeout: float | None = None,
    ) -> MemoryMappedMipmap:
        """Build (or reuse cached) ``.msmp`` in a subprocess and return an open memmap."""
        job = self.submit(
            source_path=source_path,
            stem_kind=stem_kind,
            sample_rate_hz=sample_rate_hz,
            source_digest=source_digest,
            verify_source_digest=verify_source_digest,
            source_format=source_format,
            raw_channels=raw_channels,
            dtype=dtype,
            force_rebuild=force_rebuild,
        )
        res = job.result(timeout=timeout)
        return res.open_memmap(verify_payload=verify_payload)

    def cancel_all(self, *, grace_seconds: float = DEFAULT_MIPMAP_CANCEL_GRACE_SECONDS) -> None:
        """Cancel all queued and running jobs on the worker pool."""
        self._pool.cancel_all(grace_seconds=grace_seconds)

    def close(self, *, cancel_active: bool = True) -> None:
        """Shut down the owned worker pool cleanly."""
        if self._owns_pool:
            self._pool.shutdown(cancel_active=cancel_active)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close(cancel_active=True)


__all__ = [
    "DEFAULT_MIPMAP_CANCEL_GRACE_SECONDS",
    "DEFAULT_MIPMAP_CHUNK_FRAMES",
    "DEFAULT_MIPMAP_POOL_WORKERS",
    "MAX_MIPMAP_POOL_WORKERS",
    "MIPMAP_CHANNEL_B",
    "MIPMAP_CHANNEL_G",
    "MIPMAP_CHANNEL_MAX",
    "MIPMAP_CHANNEL_MIN",
    "MIPMAP_CHANNEL_R",
    "MIPMAP_CHANNEL_RMS",
    "MIPMAP_FILE_EXTENSION",
    "MIPMAP_PAYLOAD_ALIGNMENT",
    "BackgroundMipmapWorker",
    "BesselCrossoverBank",
    "BesselRgbMipmapBuilder",
    "MemoryMappedMipmap",
    "MipmapArray",
    "MipmapCacheKey",
    "MipmapCacheStore",
    "MipmapCancelledError",
    "MipmapJob",
    "MipmapJobResult",
    "MipmapJobState",
    "MipmapMemmap",
    "MipmapSlice",
    "MipmapSourceFormat",
    "MipmapWorkerPool",
    "StreamingBesselRgbAccumulator",
    "design_bessel_rgb_crossovers",
    "read_mipmap_header",
    "write_mipmap_file",
]
