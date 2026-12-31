"""Cancellable OS subprocess stem separation pool, ONNX engine, and disk memmap cache.

Implements Licensing Track B multi-process source separation per ``docs/SPEC.md``:

- ``DiskStemCacheStore`` conforming to ``contracts.StemCacheStore`` using
  ``StemCacheKey.relative_cache_path(".f32")``, zero-copy ``numpy.memmap`` I/O via
  ``write_stem_memmap`` / ``open_stem_memmap``, and optional LRU disk-quota eviction.
- Vendor-neutral ``onnxruntime`` session loader enforcing OS execution-provider
  priorities (Windows DirectML with ``enable_mem_pattern=False`` and
  ``ORT_SEQUENTIAL``, macOS CoreML, Linux CUDA, CPU fallback) while strictly
  discriminating ``InvalidProtobuf`` / ``InvalidGraph`` corruption (raising
  ``CacheIntegrityError`` with zero silent CPU fallback) from hardware EP failures.
- Overlap vs. speed selector (``OverlapMode``: draft ``2`` vs. high-quality ``4..8``)
  driving partition-of-unity Hann sliding-window overlap-add framing.
- Raised-cosine unity-sum ``stitch_crossfaded_chunks`` for seamless long-file memory
  chunk stitching without boundary step discontinuities.
- Pure-NumPy STFT/iSTFT framing outside the ONNX graph supporting both time-domain
  and STFT-domain checkpoints.
- Spawned OS subprocess worker pool (``SeparationWorkerPool``, ``SeparationJob``,
  ``SubprocessStemSeparator`` conforming to ``contracts.StemSeparator``) writing
  32-bit float stems directly to disk cache (zero large audio copies over IPC) with
  clean immediate subprocess cancellation and zero zombie processes.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import math
import multiprocessing
import os
import re
import signal
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast

import numpy as np

from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.contracts import (
    DEFAULT_SAMPLE_RATE_HZ,
    AppDirectoryLayout,
    AudioProcessingError,
    CacheIntegrityError,
    ContractValidationError,
    LicenseComplianceError,
    ModelCheckpointRef,
    StemCacheKey,
    StemKind,
    StemSeparationParams,
    validate_sha256,
)
from mashup_studio.mir_rhythm import decode_audio_file, resample_audio
from mashup_studio.mixer import open_stem_memmap, write_stem_memmap
from mashup_studio.model_manager import (
    ModelInferenceProfile,
    ModelManager,
    ModelTask,
    compute_streaming_sha256,
    validate_track_b_model,
)
from mashup_studio.stem_post import (
    apply_wiener_bleed_gate,
    extract_dry_lead_vocal,
    validate_track_b_model_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence
    from multiprocessing.connection import Connection
    from multiprocessing.context import SpawnProcess
    from types import FrameType
    from typing import Self

    from numpy.typing import NDArray

    from mashup_studio.contracts import DirectoryProvider
    from mashup_studio.model_manager import InstalledModel

# ---------------------------------------------------------------------------
# Constants & Enumerations
# ---------------------------------------------------------------------------

MIN_OVERLAP: Final[int] = 2
MAX_OVERLAP: Final[int] = 8
DEFAULT_SEGMENT_FRAMES: Final[int] = 65_536
DEFAULT_CHUNK_FRAMES: Final[int] = 480_000  # 10 s at 48 kHz
DEFAULT_CROSSFADE_FRAMES: Final[int] = 4_800  # 100 ms at 48 kHz
DEFAULT_STFT_N_FFT: Final[int] = 2_048
DEFAULT_STFT_HOP_LENGTH: Final[int] = 512
DEFAULT_POOL_WORKERS: Final[int] = 2
DEFAULT_CANCEL_GRACE_SECONDS: Final[float] = 1.0
DEFAULT_TEARDOWN_JOIN_SECONDS: Final[float] = 5.0
_FINITE_CHECK_CHUNK_FRAMES: Final[int] = 262_144
# Checkpoints >= 256 MiB (e.g., 953 MB Mel-Band RoFormer) allocate >15 GB on CPU if
# ORT's CPU arena, memory pattern, and high-memory graph fusion remain enabled, causing
# Linux OOM kills (SIGKILL / exitcode -9). Switching CPU sessions to low-memory mode
# keeps peak RSS around ~4.0 GB while leaving smaller models (<256 MiB) at full speed.
LARGE_MODEL_LOW_MEM_BYTES: Final[int] = 256 * 1024 * 1024


class OverlapMode(IntEnum):
    """Sliding-window overlap-add quality vs. speed presets."""

    DRAFT = 2
    BALANCED = 4
    HIGH = 6
    ULTRA = 8


class ModelInputDomain(StrEnum):
    """Input/output signal representation expected by an ONNX separation model."""

    AUTO = "auto"
    TIME = "time"
    STFT = "stft"


class JobState(StrEnum):
    """Lifecycle state of an asynchronous subprocess separation job."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SeparationCancelledError(AudioProcessingError):
    """Raised when awaiting a separation job that was explicitly cancelled."""


# ---------------------------------------------------------------------------
# Typed ONNX Runtime Protocols & Telemetry Payloads
# ---------------------------------------------------------------------------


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


class _OnnxLowMemSessionOptionsProtocol(_OnnxSessionOptionsProtocol, Protocol):
    enable_cpu_mem_arena: bool
    graph_optimization_level: object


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
class SeparationSessionTelemetry:
    """Structured telemetry describing ONNX execution provider selection and fallback."""

    requested_providers: tuple[str, ...]
    active_providers: tuple[str, ...]
    fell_back_to_cpu: bool
    fallback_reason: str | None
    directml_configured: bool
    enable_mem_pattern: bool
    execution_mode: str


@dataclass(frozen=True, slots=True)
class OnnxSeparationSession:
    """Initialized ONNX Runtime session bundled with its execution-provider telemetry."""

    session: _OnnxInferenceSessionProtocol
    telemetry: SeparationSessionTelemetry


@dataclass(frozen=True, slots=True)
class SeparationEngineConfig:
    """Deterministic framing, chunking, STFT, and execution-provider configuration."""

    segment_frames: int = DEFAULT_SEGMENT_FRAMES
    chunk_frames: int = DEFAULT_CHUNK_FRAMES
    crossfade_frames: int = DEFAULT_CROSSFADE_FRAMES
    input_domain: ModelInputDomain = ModelInputDomain.AUTO
    n_fft: int = DEFAULT_STFT_N_FFT
    hop_length: int = DEFAULT_STFT_HOP_LENGTH
    preferred_providers: tuple[str, ...] | None = None
    prefer_gpu: bool = True
    allow_cpu_fallback: bool = True
    platform_name: str | None = None
    available_providers: tuple[str, ...] | None = None
    output_stem_order: tuple[StemKind, ...] | None = None
    compensate: float = 1.0
    model_sample_rate_hz: int | None = None
    stft_window: str = "hann"
    stft_normalized: bool = False
    stft_standardize: bool = False
    invert_primary_output: bool = False
    karaoke_model_path: str | None = None
    karaoke_n_fft: int | None = None
    karaoke_hop_length: int | None = None
    karaoke_compensate: float = 1.0
    karaoke_invert_primary_output: bool = False
    karaoke_model_sample_rate_hz: int | None = None
    dereverb_model_path: str | None = None
    dereverb_n_fft: int | None = None
    dereverb_hop_length: int | None = None
    dereverb_compensate: float = 1.0
    dereverb_invert_primary_output: bool = False
    dereverb_model_sample_rate_hz: int | None = None

    def __post_init__(self) -> None:
        _require_positive_int(self.segment_frames, "segment_frames")
        _require_positive_int(self.chunk_frames, "chunk_frames")
        if isinstance(self.crossfade_frames, bool) or not isinstance(self.crossfade_frames, int):
            raise ContractValidationError("crossfade_frames must be an integer.")
        if self.crossfade_frames < 0:
            raise ContractValidationError(
                f"crossfade_frames must be >= 0, got {self.crossfade_frames}."
            )
        if self.crossfade_frames > 0 and self.chunk_frames < (2 * self.crossfade_frames):
            raise ContractValidationError(
                f"chunk_frames ({self.chunk_frames}) must be >= 2 * crossfade_frames "
                f"({2 * self.crossfade_frames})."
            )
        if not isinstance(self.input_domain, ModelInputDomain):
            raise ContractValidationError(
                f"input_domain must be a ModelInputDomain, got {self.input_domain!r}."
            )
        _require_positive_int(self.n_fft, "n_fft")
        if self.n_fft % 2 != 0:
            raise ContractValidationError(f"n_fft must be even, got {self.n_fft}.")
        _require_positive_int(self.hop_length, "hop_length")
        if self.hop_length > self.n_fft // 2:
            raise ContractValidationError(
                f"hop_length ({self.hop_length}) must be <= n_fft // 2 ({self.n_fft // 2}) "
                "for Hann COLA overlap-add."
            )
        if (
            isinstance(self.compensate, bool)
            or not isinstance(self.compensate, (int, float))
            or not math.isfinite(self.compensate)
            or self.compensate <= 0.0
        ):
            raise ContractValidationError(
                f"compensate must be a positive finite float, got {self.compensate!r}."
            )
        if self.model_sample_rate_hz is not None:
            _require_positive_int(self.model_sample_rate_hz, "model_sample_rate_hz")
        if self.stft_window not in ("hann", "rect"):
            raise ContractValidationError(
                f"stft_window must be 'hann' or 'rect', got {self.stft_window!r}."
            )
        if self.karaoke_model_path is not None:
            validate_track_b_model_path(self.karaoke_model_path)
        if self.dereverb_model_path is not None:
            validate_track_b_model_path(self.dereverb_model_path)
        for stage_prefix, stage_n_fft, stage_hop, stage_comp, stage_sr in (
            (
                "karaoke",
                self.karaoke_n_fft,
                self.karaoke_hop_length,
                self.karaoke_compensate,
                self.karaoke_model_sample_rate_hz,
            ),
            (
                "dereverb",
                self.dereverb_n_fft,
                self.dereverb_hop_length,
                self.dereverb_compensate,
                self.dereverb_model_sample_rate_hz,
            ),
        ):
            if stage_n_fft is not None:
                _require_positive_int(stage_n_fft, f"{stage_prefix}_n_fft")
                if stage_n_fft < 16 or stage_n_fft % 2 != 0:
                    raise ContractValidationError(
                        f"{stage_prefix}_n_fft must be an even integer >= 16, got {stage_n_fft}."
                    )
            if stage_hop is not None:
                _require_positive_int(stage_hop, f"{stage_prefix}_hop_length")
                effective_n_fft = stage_n_fft if stage_n_fft is not None else DEFAULT_STFT_N_FFT
                if stage_hop > effective_n_fft // 2:
                    raise ContractValidationError(
                        f"{stage_prefix}_hop_length ({stage_hop}) must be <= "
                        f"{stage_prefix}_n_fft // 2 ({effective_n_fft // 2}) "
                        "for Hann COLA overlap-add."
                    )
            if (
                isinstance(stage_comp, bool)
                or not isinstance(stage_comp, (int, float))
                or not math.isfinite(stage_comp)
                or stage_comp <= 0.0
            ):
                raise ContractValidationError(
                    f"{stage_prefix}_compensate must be a positive finite float, "
                    f"got {stage_comp!r}."
                )
            if stage_sr is not None:
                _require_positive_int(stage_sr, f"{stage_prefix}_model_sample_rate_hz")


@dataclass(frozen=True, slots=True)
class SeparationInferenceTelemetry:
    """Telemetry returned after running chunked ONNX stem separation."""

    forward_passes: int
    chunk_count: int
    overlap: int
    segment_frames: int
    hop_frames: int
    input_domain: ModelInputDomain
    session_telemetry: SeparationSessionTelemetry
    two_stage_dry_vocal: bool = False
    bleed_gate_enabled: bool = False


@dataclass(frozen=True, slots=True)
class SeparationOutput:
    """In-memory stem buffers and inference telemetry from ``OnnxStemEngine``."""

    stems: Mapping[StemKind, NDArray[np.float32]]
    telemetry: SeparationInferenceTelemetry


@dataclass(frozen=True, slots=True)
class SeparationJobResult:
    """Lightweight IPC-safe result returned from a spawned separation worker."""

    job_id: str
    worker_pid: int
    stem_keys: Mapping[StemKind, StemCacheKey]
    cache_paths: Mapping[StemKind, Path]
    telemetry: SeparationInferenceTelemetry


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """Single overlapping memory chunk sliced from a longer stereo audio buffer."""

    chunk_index: int
    start_frame: int
    end_frame: int
    audio: NDArray[np.float32]


# ---------------------------------------------------------------------------
# Internal Validation & Signal Helpers
# ---------------------------------------------------------------------------


def _require_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractValidationError(f"{field_name} must be a positive integer, got {value!r}.")
    return value


def validate_overlap(overlap: int | OverlapMode) -> int:
    """Validate sliding-window overlap factor (draft 2 vs. high-quality 4..8)."""
    if isinstance(overlap, OverlapMode):
        return int(overlap.value)
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise ContractValidationError(
            f"overlap must be an integer or OverlapMode, got {type(overlap).__name__}."
        )
    if not (MIN_OVERLAP <= overlap <= MAX_OVERLAP):
        raise ContractValidationError(
            f"overlap must be between {MIN_OVERLAP} (draft) and {MAX_OVERLAP} (ultra), "
            f"got {overlap}."
        )
    return overlap


def _ensure_stereo_f32(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(audio)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(f"Expected floating-point audio array, got dtype {arr.dtype!r}.")
    if arr.ndim == 1:
        if arr.shape[0] <= 0:
            raise AudioProcessingError("Audio array must contain at least one frame.")
        if not np.all(np.isfinite(arr)):
            raise AudioProcessingError("Audio array contains NaN or Inf samples.")
        mono = np.ascontiguousarray(arr, dtype=np.float32)
        return np.ascontiguousarray(np.stack([mono, mono], axis=1), dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] <= 0:
            raise AudioProcessingError("Audio array must contain at least one frame.")
        if arr.shape[1] not in (1, 2):
            raise AudioProcessingError(
                f"Expected mono or stereo audio (1 or 2 channels), got {arr.shape[1]}."
            )
        if not np.all(np.isfinite(arr)):
            raise AudioProcessingError("Audio array contains NaN or Inf samples.")
        if arr.shape[1] == 1:
            mono = np.ascontiguousarray(arr[:, 0], dtype=np.float32)
            return np.ascontiguousarray(np.stack([mono, mono], axis=1), dtype=np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)
    raise AudioProcessingError(
        f"Expected 1D (frames,) or 2D (frames, channels) audio array, got {arr.ndim}D."
    )


# ---------------------------------------------------------------------------
# 1. DiskStemCacheStore (Conforming to contracts.StemCacheStore Protocol)
# ---------------------------------------------------------------------------

_INPROC_QUOTA_LOCKS_GUARD = threading.Lock()
_INPROC_QUOTA_LOCKS: dict[Path, threading.Lock] = {}


def _get_inproc_quota_lock(stems_root: Path) -> threading.Lock:
    resolved = stems_root.resolve()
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
def _cross_process_quota_lock(stems_root: Path) -> Generator[None]:
    """Serialize cache quota enforcement across threads and spawned OS worker processes."""
    stems_root.mkdir(parents=True, exist_ok=True)
    lock_path = stems_root / ".quota.lock"
    thread_lock = _get_inproc_quota_lock(stems_root)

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
            if lock_fh.tell() == 0:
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


class DiskStemCacheStore:
    """Content-addressed disk stem cache with zero-copy ``numpy.memmap`` access."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        layout: AppDirectoryLayout | None = None,
        directory_provider: DirectoryProvider | None = None,
        cache_quota_bytes: int | None = None,
        channels: int = 2,
    ) -> None:
        if isinstance(channels, bool) or channels not in (1, 2):
            raise ContractValidationError(f"channels must be 1 or 2, got {channels!r}.")
        if cache_quota_bytes is not None:
            _require_positive_int(cache_quota_bytes, "cache_quota_bytes")

        if cache_dir is not None:
            if not isinstance(cache_dir, Path) or not str(cache_dir).strip():
                raise ContractValidationError("cache_dir must be a non-empty Path.")
            self._cache_dir = cache_dir
            self._quota_bytes = cache_quota_bytes
        elif layout is not None:
            if not isinstance(layout, AppDirectoryLayout):
                raise ContractValidationError("layout must be an AppDirectoryLayout.")
            self._cache_dir = layout.cache_dir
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
            self._cache_dir = resolved.cache_dir
            self._quota_bytes = (
                cache_quota_bytes if cache_quota_bytes is not None else resolved.cache_quota_bytes
            )

        self._channels = channels

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    @property
    def stems_dir(self) -> Path:
        return self._cache_dir / "stems"

    @property
    def cache_quota_bytes(self) -> int | None:
        return self._quota_bytes

    @property
    def channels(self) -> int:
        return self._channels

    def resolve_path(self, key: StemCacheKey) -> Path:
        """Resolve the content-addressed ``.f32`` cache path for ``key``."""
        if not isinstance(key, StemCacheKey):
            raise ContractValidationError(f"key must be a StemCacheKey, got {type(key).__name__}.")
        return self._cache_dir / key.relative_cache_path(".f32")

    @staticmethod
    def _is_finite_memmap(
        mm: np.memmap[tuple[int, ...], np.dtype[np.float32]],
    ) -> bool:
        """Verify all float32 samples are finite via bounded-memory chunk scans."""
        total_frames = int(mm.shape[0])
        for pos in range(0, total_frames, _FINITE_CHECK_CHUNK_FRAMES):
            if not bool(np.all(np.isfinite(mm[pos : pos + _FINITE_CHECK_CHUNK_FRAMES]))):
                return False
        return True

    @staticmethod
    def _close_memmap(mm: np.memmap[tuple[int, ...], np.dtype[np.float32]]) -> None:
        mm_handle = getattr(mm, "_mmap", None)
        close_fn = getattr(mm_handle, "close", None)
        if callable(close_fn):
            with contextlib.suppress(OSError, BufferError, ValueError):
                close_fn()

    def contains(self, key: StemCacheKey) -> bool:
        """Return True if a structurally valid, finite cached stem file exists for ``key``."""
        path = self.resolve_path(key)
        if not path.is_file():
            return False
        try:
            size = path.stat().st_size
        except OSError:
            return False
        frame_bytes = self._channels * 4
        if size <= 0 or (size % frame_bytes) != 0:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            return False
        try:
            mm = open_stem_memmap(path, channels=self._channels)
        except CacheIntegrityError:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            return False
        try:
            is_finite = self._is_finite_memmap(mm)
        finally:
            self._close_memmap(mm)
            del mm
        if not is_finite:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            return False
        return True

    def total_cache_bytes(self) -> int:
        """Return total disk footprint in bytes of all cached ``.f32`` stems."""
        root = self.stems_dir
        if not root.exists():
            return 0
        total = 0
        for path in root.rglob("*.f32"):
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
        root = self.stems_dir
        if not root.exists():
            return ()

        entries: list[tuple[int, int, Path]] = []
        total = 0
        protected_resolved = {p.resolve() for p in protected_paths}
        for path in root.rglob("*.f32"):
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

        # Oldest mtime first (deterministic tie-break by path string)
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
            # Remove empty shard directory cleanly if possible
            with contextlib.suppress(OSError):
                if path.parent != root and not any(path.parent.iterdir()):
                    path.parent.rmdir()
        return tuple(evicted)

    def evict_to_quota(
        self,
        *,
        protected_paths: frozenset[Path] = frozenset(),
    ) -> tuple[Path, ...]:
        """Evict oldest cached ``.f32`` stems until footprint fits within ``cache_quota_bytes``."""
        if self._quota_bytes is None:
            return ()
        if not self.stems_dir.exists():
            return ()
        with _cross_process_quota_lock(self.stems_dir):
            return self._evict_to_quota_locked(protected_paths=protected_paths)

    def _validate_stem_audio_for_store(self, audio: NDArray[np.float32]) -> int:
        """Validate audio array compatibility with store channel layout; return expected bytes."""
        arr = np.asarray(audio)
        if not np.issubdtype(arr.dtype, np.floating):
            raise AudioProcessingError(
                f"Expected floating-point audio array, got dtype {arr.dtype!r}."
            )
        if arr.ndim == 1:
            frames = int(arr.shape[0])
        elif arr.ndim == 2:
            frames = int(arr.shape[0])
            if self._channels == 1 and arr.shape[1] != 1:
                raise AudioProcessingError(
                    f"Mono DiskStemCacheStore cannot store {arr.shape[1]}-channel audio."
                )
            if arr.shape[1] not in (1, 2):
                raise AudioProcessingError(
                    f"Expected mono or stereo audio (1 or 2 channels), got {arr.shape[1]}."
                )
        else:
            raise AudioProcessingError(f"Expected 1D or 2D audio array, got {arr.ndim}D.")
        if frames <= 0:
            raise AudioProcessingError("Cannot write an empty audio buffer to a memmap stem file.")
        return frames * self._channels * 4

    def put_stem(
        self,
        key: StemCacheKey,
        audio: NDArray[np.float32],
        *,
        protected_paths: frozenset[Path] = frozenset(),
    ) -> Path:
        """Atomically write a 32-bit float stem file and enforce optional cache quota."""
        expected_size = self._validate_stem_audio_for_store(audio)
        path = self.resolve_path(key)
        if self._quota_bytes is None:
            return write_stem_memmap(path, audio, ensure_stereo=(self._channels == 2))

        if expected_size > self._quota_bytes:
            raise AudioProcessingError(
                f"Stem artifact {path.name} ({expected_size} bytes) exceeds configured "
                f"cache_quota_bytes ({self._quota_bytes} bytes)."
            )

        with _cross_process_quota_lock(self.stems_dir):
            written = write_stem_memmap(path, audio, ensure_stereo=(self._channels == 2))
            file_size = written.stat().st_size
            if file_size > self._quota_bytes:
                written.unlink(missing_ok=True)
                raise AudioProcessingError(
                    f"Stem artifact {written.name} ({file_size} bytes) exceeds configured "
                    f"cache_quota_bytes ({self._quota_bytes} bytes)."
                )
            self._evict_to_quota_locked(protected_paths=protected_paths | frozenset({written}))
            return written

    def put_stems(
        self,
        items: Mapping[StemCacheKey, NDArray[np.float32]],
    ) -> dict[StemCacheKey, Path]:
        """Atomically persist a multi-stem batch without evicting sibling stems in the job."""
        if not items:
            return {}

        planned: list[tuple[StemCacheKey, Path, NDArray[np.float32], int]] = []
        bytes_by_resolved: dict[Path, int] = {}
        for key, audio in items.items():
            path = self.resolve_path(key)
            expected_size = self._validate_stem_audio_for_store(audio)
            planned.append((key, path, audio, expected_size))
            bytes_by_resolved[path.resolve()] = expected_size

        if self._quota_bytes is None:
            written_no_quota: dict[StemCacheKey, Path] = {}
            newly_created_no_quota: list[Path] = []
            try:
                for key, path, audio, _size in planned:
                    existed = path.is_file()
                    written = write_stem_memmap(path, audio, ensure_stereo=(self._channels == 2))
                    written_no_quota[key] = written
                    if not existed:
                        newly_created_no_quota.append(written)
                return written_no_quota
            except BaseException:
                for created_path in newly_created_no_quota:
                    with contextlib.suppress(OSError):
                        created_path.unlink(missing_ok=True)
                raise

        batch_total_bytes = sum(bytes_by_resolved.values())
        if batch_total_bytes > self._quota_bytes:
            raise AudioProcessingError(
                f"Multi-stem batch ({len(bytes_by_resolved)} stems, {batch_total_bytes} bytes) "
                f"exceeds configured cache_quota_bytes ({self._quota_bytes} bytes)."
            )

        with _cross_process_quota_lock(self.stems_dir):
            written_by_key: dict[StemCacheKey, Path] = {}
            newly_created: list[Path] = []
            try:
                for key, path, audio, _size in planned:
                    existed = path.is_file()
                    written = write_stem_memmap(path, audio, ensure_stereo=(self._channels == 2))
                    written_by_key[key] = written
                    if not existed:
                        newly_created.append(written)

                unique_paths = {p.resolve(): p for p in written_by_key.values()}
                actual_total = sum(p.stat().st_size for p in unique_paths.values())
                if actual_total > self._quota_bytes:
                    raise AudioProcessingError(
                        f"Multi-stem batch ({len(unique_paths)} stems, {actual_total} bytes) "
                        f"exceeds configured cache_quota_bytes ({self._quota_bytes} bytes)."
                    )

                self._evict_to_quota_locked(protected_paths=frozenset(unique_paths.values()))
                return written_by_key
            except BaseException:
                for created_path in newly_created:
                    with contextlib.suppress(OSError):
                        created_path.unlink(missing_ok=True)
                raise

    def open_memmap(self, key: StemCacheKey) -> np.memmap[tuple[int, ...], np.dtype[np.float32]]:
        """Open a cached stem file via zero-copy read-only ``numpy.memmap``."""
        path = self.resolve_path(key)
        mm = open_stem_memmap(path, channels=self._channels)
        if not self._is_finite_memmap(mm):
            self._close_memmap(mm)
            del mm
            raise CacheIntegrityError(
                f"Corrupted stem memmap {path}: file contains NaN or infinite sample values."
            )
        with contextlib.suppress(OSError):
            os.utime(path, None)
        return mm


# ---------------------------------------------------------------------------
# 2. Vendor-Neutral ONNX Runtime Loader (Strict Error Discrimination)
# ---------------------------------------------------------------------------


def _import_onnxruntime() -> _OnnxRuntimeModuleProtocol:
    try:
        return cast("_OnnxRuntimeModuleProtocol", importlib.import_module("onnxruntime"))
    except ImportError as err:
        raise AudioProcessingError(
            "onnxruntime is required for stem separation inference. "
            "Install it via `pixi add 'onnxruntime=*=*_cpu'`."
        ) from err


def is_corrupted_onnx_error(err: BaseException) -> bool:
    """Return True if ``err`` signals ``InvalidProtobuf``, ``InvalidGraph``, or model damage."""
    cls_name = type(err).__name__
    if cls_name in {"InvalidProtobuf", "InvalidGraph"}:
        return True

    try:
        capi = importlib.import_module("onnxruntime.capi.onnxruntime_pybind11_state")
        invalid_proto = getattr(capi, "InvalidProtobuf", None)
        invalid_graph = getattr(capi, "InvalidGraph", None)
        corrupt_types = tuple(t for t in (invalid_proto, invalid_graph) if isinstance(t, type))
        if corrupt_types and isinstance(err, corrupt_types):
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
        "ModelProto",
        "Unsupported model IR version",
        "bad wire type",
    )
    return any(marker in msg for marker in markers)


def select_separation_onnx_providers(
    *,
    prefer_gpu: bool = True,
    platform_name: str | None = None,
    available_providers: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Select OS-native vendor-neutral ONNX execution providers with CPU fallback.

    - Windows: ``DmlExecutionProvider`` -> ``CUDAExecutionProvider`` -> ``CPUExecutionProvider``
    - macOS: ``CoreMLExecutionProvider`` -> ``CPUExecutionProvider``
    - Linux: ``CUDAExecutionProvider`` -> ``CPUExecutionProvider``
    """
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
        priority = ("CUDAExecutionProvider", "CPUExecutionProvider")

    selected = [provider for provider in priority if provider in avail]
    if "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    return tuple(selected)


def _configure_session_options(
    ort_mod: _OnnxRuntimeModuleProtocol,
    providers: Sequence[str],
    *,
    model_size_bytes: int = 0,
) -> tuple[_OnnxSessionOptionsProtocol, bool, bool, str]:
    options = ort_mod.SessionOptions()
    directml = "DmlExecutionProvider" in providers
    cpu_only = not any(p != "CPUExecutionProvider" for p in providers)
    low_mem_large_cpu = cpu_only and model_size_bytes >= LARGE_MODEL_LOW_MEM_BYTES
    if directml or low_mem_large_cpu:
        # Per docs/SPEC.md: DirectML requires memory pattern disabled and sequential execution.
        # Large CPU transformer checkpoints (>=256 MiB, e.g. 953 MB Mel-Band RoFormer) also
        # disable memory pattern + CPU arena + high-memory graph passes to avoid >15 GB OOM
        # kills (SIGKILL / exitcode -9) across repeated chunk forward passes.
        options.enable_mem_pattern = False
        exec_mode = getattr(ort_mod, "ExecutionMode", None)
        if exec_mode is not None and hasattr(exec_mode, "ORT_SEQUENTIAL"):
            options.execution_mode = exec_mode.ORT_SEQUENTIAL
    if low_mem_large_cpu:
        low_mem_opts = cast("_OnnxLowMemSessionOptionsProtocol", options)
        if hasattr(options, "enable_cpu_mem_arena"):
            low_mem_opts.enable_cpu_mem_arena = False
        opt_enum = getattr(ort_mod, "GraphOptimizationLevel", None)
        if (
            opt_enum is not None
            and hasattr(opt_enum, "ORT_DISABLE_ALL")
            and hasattr(options, "graph_optimization_level")
        ):
            low_mem_opts.graph_optimization_level = opt_enum.ORT_DISABLE_ALL
        add_cfg = getattr(options, "add_session_config_entry", None)
        if callable(add_cfg):
            with contextlib.suppress(Exception):
                add_cfg("session.disable_prepacking", "1")
    mode_name = str(getattr(options, "execution_mode", "ORT_SEQUENTIAL"))
    return options, directml, bool(options.enable_mem_pattern), mode_name


def create_separation_onnx_session(
    model_path: Path | str,
    *,
    preferred_providers: Sequence[str] | None = None,
    prefer_gpu: bool = True,
    allow_cpu_fallback: bool = True,
    platform_name: str | None = None,
    available_providers: Sequence[str] | None = None,
    expected_sha256: str | None = None,
    checkpoint: ModelCheckpointRef | None = None,
    allow_gpl_external_data: bool = False,
    allow_unstated_verify: bool = False,
    session_factory: Callable[..., object] | None = None,
) -> OnnxSeparationSession:
    """Create a vendor-neutral ONNX Runtime session with strict corrupt-model discrimination.

    ``InvalidProtobuf``, ``InvalidGraph``, empty files, and SHA-256 mismatches always
    raise ``CacheIntegrityError`` immediately and NEVER fall back to CPU. Hardware
    execution-provider initialization failures fall back cleanly to ``CPUExecutionProvider``
    with structured fallback telemetry when ``allow_cpu_fallback=True``.
    """
    if checkpoint is not None:
        validate_track_b_model(
            checkpoint,
            allow_gpl_external_data=allow_gpl_external_data,
            allow_unstated_verify=allow_unstated_verify,
        )
    validate_track_b_model_path(model_path)

    path_obj = Path(model_path)
    if not path_obj.is_file():
        raise CacheIntegrityError(f"ONNX model checkpoint does not exist: {path_obj}")
    model_size_bytes = int(path_obj.stat().st_size)
    if model_size_bytes == 0:
        raise CacheIntegrityError(
            f"ONNX model checkpoint {path_obj} is empty (0 bytes); re-download required."
        )

    if expected_sha256 is not None:
        target_digest = validate_sha256(expected_sha256, field_name="expected_sha256")
        actual_digest = compute_streaming_sha256(path_obj)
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
            raise ContractValidationError("preferred_providers must not be empty.")
        requested = tuple(preferred_providers)
    else:
        requested = select_separation_onnx_providers(
            prefer_gpu=prefer_gpu,
            platform_name=platform_name,
            available_providers=available_providers,
        )

    sess_options, dml_configured, mem_pattern, exec_mode_str = _configure_session_options(
        ort_mod, requested, model_size_bytes=model_size_bytes
    )
    has_non_cpu = any(p != "CPUExecutionProvider" for p in requested)

    try:
        session = cast(
            "_OnnxInferenceSessionProtocol",
            factory(str(path_obj), sess_options=sess_options, providers=list(requested)),
        )
    except Exception as err:
        if is_corrupted_onnx_error(err):
            raise CacheIntegrityError(
                f"ONNX model {path_obj} has a corrupted protobuf or invalid graph "
                f"({type(err).__name__}: {err}). Re-download the checkpoint."
            ) from err

        if not (allow_cpu_fallback and has_non_cpu):
            raise AudioProcessingError(
                f"Failed to initialize ONNX session for {path_obj} with providers "
                f"{requested}: {err}"
            ) from err

        cpu_providers = ("CPUExecutionProvider",)
        cpu_options, _, cpu_mem_pattern, cpu_exec_mode = _configure_session_options(
            ort_mod, cpu_providers, model_size_bytes=model_size_bytes
        )
        try:
            cpu_session = cast(
                "_OnnxInferenceSessionProtocol",
                factory(str(path_obj), sess_options=cpu_options, providers=list(cpu_providers)),
            )
        except Exception as cpu_err:
            if is_corrupted_onnx_error(cpu_err):
                raise CacheIntegrityError(
                    f"ONNX model {path_obj} has a corrupted protobuf or invalid graph "
                    f"({type(cpu_err).__name__}: {cpu_err}). Re-download the checkpoint."
                ) from cpu_err
            raise AudioProcessingError(
                f"ONNX session failed on hardware providers {requested} ({err}) "
                f"and CPUExecutionProvider ({cpu_err})."
            ) from cpu_err

        active_cpu = tuple(cpu_session.get_providers())
        return OnnxSeparationSession(
            session=cpu_session,
            telemetry=SeparationSessionTelemetry(
                requested_providers=requested,
                active_providers=active_cpu,
                fell_back_to_cpu=True,
                fallback_reason=f"{type(err).__name__}: {err}",
                directml_configured=dml_configured,
                enable_mem_pattern=cpu_mem_pattern,
                execution_mode=cpu_exec_mode,
            ),
        )

    active = tuple(session.get_providers())
    active_non_cpu = tuple(p for p in active if p != "CPUExecutionProvider")
    if has_non_cpu and not active_non_cpu:
        if not allow_cpu_fallback:
            raise AudioProcessingError(
                f"Requested non-CPU providers {requested} for {path_obj}, but onnxruntime "
                f"activated only {active} and allow_cpu_fallback=False."
            )
        if model_size_bytes >= LARGE_MODEL_LOW_MEM_BYTES:
            # Silent drop to CPU for a large checkpoint: rebuild cleanly with low-memory
            # CPU options so the default arena/graph-fusion path cannot trigger OOM (-9).
            del session
            gc.collect()
            cpu_providers = ("CPUExecutionProvider",)
            cpu_options, _, mem_pattern, exec_mode_str = _configure_session_options(
                ort_mod, cpu_providers, model_size_bytes=model_size_bytes
            )
            try:
                session = cast(
                    "_OnnxInferenceSessionProtocol",
                    factory(
                        str(path_obj),
                        sess_options=cpu_options,
                        providers=list(cpu_providers),
                    ),
                )
            except Exception as cpu_err:
                if is_corrupted_onnx_error(cpu_err):
                    raise CacheIntegrityError(
                        f"ONNX model {path_obj} has a corrupted protobuf or invalid graph "
                        f"({type(cpu_err).__name__}: {cpu_err}). Re-download the checkpoint."
                    ) from cpu_err
                raise AudioProcessingError(
                    f"ONNX session failed rebuilding low-memory CPUExecutionProvider "
                    f"for {path_obj}: {cpu_err}"
                ) from cpu_err
            active = tuple(session.get_providers())
        return OnnxSeparationSession(
            session=session,
            telemetry=SeparationSessionTelemetry(
                requested_providers=requested,
                active_providers=active,
                fell_back_to_cpu=True,
                fallback_reason=(
                    f"Requested non-CPU providers {requested} were unavailable; "
                    f"onnxruntime activated {active}."
                ),
                directml_configured=dml_configured,
                enable_mem_pattern=mem_pattern,
                execution_mode=exec_mode_str,
            ),
        )

    return OnnxSeparationSession(
        session=session,
        telemetry=SeparationSessionTelemetry(
            requested_providers=requested,
            active_providers=active,
            fell_back_to_cpu=False,
            fallback_reason=None,
            directml_configured=dml_configured,
            enable_mem_pattern=mem_pattern,
            execution_mode=exec_mode_str,
        ),
    )


# ---------------------------------------------------------------------------
# 3. Raised-Cosine Crossfaded Chunk Stitching & Overlap-Add Windowing
# ---------------------------------------------------------------------------


def raised_cosine_crossfade_weights(
    crossfade_frames: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return complementary raised-cosine ``(fade_in, fade_out)`` weights summing to 1.0."""
    _require_positive_int(crossfade_frames, "crossfade_frames")
    idx = np.arange(crossfade_frames, dtype=np.float64)
    phase = math.pi * (idx + 0.5) / float(crossfade_frames)
    fade_in = 0.5 * (1.0 - np.cos(phase))
    fade_out = 0.5 * (1.0 + np.cos(phase))
    return fade_in, fade_out


def split_overlapping_chunks(
    audio: NDArray[np.float32],
    *,
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
    crossfade_frames: int = DEFAULT_CROSSFADE_FRAMES,
) -> tuple[AudioChunk, ...]:
    """Partition audio into overlapping memory chunks suitable for crossfaded stitching."""
    _require_positive_int(chunk_frames, "chunk_frames")
    if isinstance(crossfade_frames, bool) or not isinstance(crossfade_frames, int):
        raise ContractValidationError("crossfade_frames must be an integer.")
    if crossfade_frames < 0:
        raise ContractValidationError(f"crossfade_frames must be >= 0, got {crossfade_frames}.")
    if crossfade_frames > 0 and chunk_frames < (2 * crossfade_frames):
        raise ContractValidationError(
            f"chunk_frames ({chunk_frames}) must be >= 2 * crossfade_frames "
            f"({2 * crossfade_frames})."
        )

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim not in (1, 2) or arr.shape[0] <= 0:
        raise AudioProcessingError(f"Invalid audio shape {arr.shape} for chunk splitting.")
    if not np.all(np.isfinite(arr)):
        raise AudioProcessingError("Audio buffer contains non-finite values.")

    total_frames = int(arr.shape[0])
    if total_frames <= chunk_frames:
        return (
            AudioChunk(
                chunk_index=0,
                start_frame=0,
                end_frame=total_frames,
                audio=np.ascontiguousarray(arr, dtype=np.float32),
            ),
        )

    chunks: list[AudioChunk] = []
    start = 0
    step = chunk_frames - crossfade_frames
    chunk_idx = 0
    while start < total_frames:
        end = min(total_frames, start + chunk_frames)
        chunks.append(
            AudioChunk(
                chunk_index=chunk_idx,
                start_frame=start,
                end_frame=end,
                audio=np.ascontiguousarray(arr[start:end], dtype=np.float32),
            )
        )
        if end >= total_frames:
            break
        start += step
        chunk_idx += 1
    return tuple(chunks)


def stitch_crossfaded_chunks(
    chunks: Sequence[NDArray[np.float32]],
    *,
    crossfade_frames: int,
    total_frames: int | None = None,
) -> NDArray[np.float32]:
    """Stitch overlapping audio chunks using exact unity-sum raised-cosine crossfades.

    Eliminates step discontinuities across memory chunk boundaries while preserving
    exact amplitude unity (``fade_out + fade_in == 1.0`` at every overlap frame).
    """
    if not chunks:
        raise AudioProcessingError("chunks must contain at least one audio chunk.")
    if isinstance(crossfade_frames, bool) or not isinstance(crossfade_frames, int):
        raise ContractValidationError("crossfade_frames must be an integer.")
    if crossfade_frames < 0:
        raise ContractValidationError(f"crossfade_frames must be >= 0, got {crossfade_frames}.")

    prepared: list[NDArray[np.float64]] = []
    first_ndim: int | None = None
    first_channels: int | None = None
    for idx, chunk in enumerate(chunks):
        arr = np.asarray(chunk)
        if not np.issubdtype(arr.dtype, np.floating):
            raise AudioProcessingError(
                f"chunks[{idx}] must be floating-point, got dtype {arr.dtype!r}."
            )
        if arr.ndim not in (1, 2) or arr.shape[0] <= 0:
            raise AudioProcessingError(
                f"chunks[{idx}] must be non-empty 1D or 2D audio, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise AudioProcessingError(f"chunks[{idx}] contains NaN or Inf values.")
        if first_ndim is None:
            first_ndim = arr.ndim
            first_channels = 1 if arr.ndim == 1 else int(arr.shape[1])
        else:
            ch = 1 if arr.ndim == 1 else int(arr.shape[1])
            if arr.ndim != first_ndim or ch != first_channels:
                raise AudioProcessingError(
                    f"chunks[{idx}] shape {arr.shape} is incompatible with chunks[0] "
                    f"(ndim={first_ndim}, channels={first_channels})."
                )
        prepared.append(arr.astype(np.float64, copy=False))

    assert first_ndim is not None
    if len(prepared) == 1:
        single = prepared[0]
        if total_frames is not None:
            _require_positive_int(total_frames, "total_frames")
            if total_frames > single.shape[0]:
                raise AudioProcessingError(
                    f"total_frames ({total_frames}) exceeds chunk length ({single.shape[0]})."
                )
            single = single[:total_frames]
        return np.ascontiguousarray(single, dtype=np.float32)

    if crossfade_frames == 0:
        concat = np.concatenate(prepared, axis=0)
        if total_frames is not None:
            _require_positive_int(total_frames, "total_frames")
            if total_frames > concat.shape[0]:
                raise AudioProcessingError(
                    f"total_frames ({total_frames}) exceeds stitched length ({concat.shape[0]})."
                )
            concat = concat[:total_frames]
        return np.ascontiguousarray(concat, dtype=np.float32)

    num_chunks = len(prepared)
    for idx, chunk_arr in enumerate(prepared):
        length = int(chunk_arr.shape[0])
        is_interior = 0 < idx < (num_chunks - 1)
        min_required = (2 * crossfade_frames) if is_interior else crossfade_frames
        if length < min_required:
            raise AudioProcessingError(
                f"chunks[{idx}] length ({length}) is smaller than required minimum "
                f"({min_required}) for crossfade_frames={crossfade_frames}."
            )

    stitched_len = sum(int(c.shape[0]) for c in prepared) - (num_chunks - 1) * crossfade_frames
    fade_in_1d, fade_out_1d = raised_cosine_crossfade_weights(crossfade_frames)

    if first_ndim == 1:
        out = np.zeros(stitched_len, dtype=np.float64)
        fade_in = fade_in_1d
        fade_out = fade_out_1d
    else:
        assert first_channels is not None
        out = np.zeros((stitched_len, first_channels), dtype=np.float64)
        fade_in = fade_in_1d[:, np.newaxis]
        fade_out = fade_out_1d[:, np.newaxis]

    first_len = int(prepared[0].shape[0])
    out[:first_len] = prepared[0]
    cursor = first_len

    for chunk_arr in prepared[1:]:
        overlap_start = cursor - crossfade_frames
        out[overlap_start:cursor] = (
            out[overlap_start:cursor] * fade_out + chunk_arr[:crossfade_frames] * fade_in
        )
        tail_len = int(chunk_arr.shape[0]) - crossfade_frames
        if tail_len > 0:
            out[cursor : cursor + tail_len] = chunk_arr[crossfade_frames:]
        cursor += tail_len

    if total_frames is not None:
        _require_positive_int(total_frames, "total_frames")
        if total_frames > stitched_len:
            raise AudioProcessingError(
                f"total_frames ({total_frames}) exceeds stitched length ({stitched_len})."
            )
        out = out[:total_frames]

    return np.ascontiguousarray(out, dtype=np.float32)


def _overlap_add_window(segment_frames: int) -> NDArray[np.float64]:
    """Half-sample-shifted Hann window: strictly positive everywhere with exact interior unity."""
    idx = np.arange(segment_frames, dtype=np.float64)
    return np.asarray(
        0.5 * (1.0 - np.cos(2.0 * math.pi * (idx + 0.5) / float(segment_frames))),
        dtype=np.float64,
    )


def compute_sliding_window_starts(
    chunk_frames: int,
    *,
    segment_frames: int,
    overlap: int | OverlapMode,
) -> tuple[int, tuple[int, ...]]:
    """Compute hop size and segment start offsets for sliding-window overlap-add."""
    _require_positive_int(chunk_frames, "chunk_frames")
    _require_positive_int(segment_frames, "segment_frames")
    ov = validate_overlap(overlap)
    if segment_frames < ov:
        raise ContractValidationError(
            f"segment_frames ({segment_frames}) must be >= overlap ({ov})."
        )
    hop = segment_frames // ov
    if chunk_frames <= segment_frames:
        return hop, (0,)
    starts = list(range(0, chunk_frames - segment_frames + 1, hop))
    if starts[-1] + segment_frames < chunk_frames:
        starts.append(chunk_frames - segment_frames)
    return hop, tuple(starts)


# ---------------------------------------------------------------------------
# 4. Pure-NumPy STFT / iSTFT Framing Outside the ONNX Graph
# ---------------------------------------------------------------------------


def numpy_stft(
    audio: NDArray[np.float32],
    *,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
    center: bool = True,
    window_type: str = "hann",
    normalized: bool = False,
) -> NDArray[np.complex64]:
    """Compute multi-channel STFT purely in NumPy using a periodic Hann or rectangular window.

    Args:
        audio: Floating-point audio of shape ``(frames,)`` or ``(frames, channels)``.
        n_fft: Even FFT size.
        hop_length: Frame hop in samples (``<= n_fft // 2``).
        center: When True, pads ``n_fft // 2`` samples on both edges so frames align on sample 0.
        window_type: ``"hann"`` (periodic Hann, default) or ``"rect"`` (boxcar/SCNet).
        normalized: When True, applies ``1 / sqrt(n_fft)`` ortho scaling (matching ``torch.stft``).

    Returns:
        Complex64 STFT tensor of shape ``(channels, n_fft // 2 + 1, n_frames)``.
    """
    _require_positive_int(n_fft, "n_fft")
    if n_fft % 2 != 0:
        raise ContractValidationError(f"n_fft must be even, got {n_fft}.")
    _require_positive_int(hop_length, "hop_length")
    if hop_length > n_fft // 2:
        raise ContractValidationError(
            f"hop_length ({hop_length}) must be <= n_fft // 2 ({n_fft // 2}) "
            "for Hann COLA overlap-add."
        )
    if window_type not in ("hann", "rect"):
        raise ContractValidationError(f"window_type must be 'hann' or 'rect', got {window_type!r}.")

    arr = np.asarray(audio)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(f"Expected floating-point audio, got dtype {arr.dtype!r}.")
    if arr.ndim == 1:
        arr_2d = arr[:, np.newaxis]
    elif arr.ndim == 2:
        arr_2d = arr
    else:
        raise AudioProcessingError(f"Expected 1D or 2D audio for STFT, got {arr.ndim}D.")
    if arr_2d.shape[0] <= 0 or arr_2d.shape[1] <= 0:
        raise AudioProcessingError(f"Audio for STFT must be non-empty, got shape {arr_2d.shape}.")
    if not np.all(np.isfinite(arr_2d)):
        raise AudioProcessingError("Audio for STFT contains NaN or Inf values.")

    # Transpose to (channels, frames) in float64 for accurate framing
    sig = np.ascontiguousarray(arr_2d.T, dtype=np.float64)
    channels, num_samples = sig.shape

    if center:
        pad_left = n_fft // 2
        # Guarantee the final original sample sits under full Hann COLA overlap (>= 0.5),
        # preventing near-zero edge envelope explosion when num_samples is not a multiple of hop.
        num_frames = 1 + math.ceil(num_samples / hop_length)
        required_padded_len = (num_frames - 1) * hop_length + n_fft
        pad_right = required_padded_len - (pad_left + num_samples)
        if num_samples > max(pad_left, pad_right):
            padded = np.pad(sig, ((0, 0), (pad_left, pad_right)), mode="reflect")
        else:
            padded = np.pad(sig, ((0, 0), (pad_left, pad_right)), mode="constant")
    else:
        if num_samples <= n_fft:
            pad_right = n_fft - num_samples
        else:
            rem = (num_samples - n_fft) % hop_length
            pad_right = (hop_length - rem) % hop_length
        padded = np.pad(sig, ((0, 0), (0, pad_right)), mode="constant") if pad_right > 0 else sig
        padded_len = int(padded.shape[1])
        num_frames = 1 + ((padded_len - n_fft) // hop_length)

    if window_type == "rect":
        window = np.ones(n_fft, dtype=np.float64)
    else:
        window = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    fft_norm: Literal["backward", "ortho", "forward"] | None = "ortho" if normalized else None

    n_freqs = (n_fft // 2) + 1
    out = np.empty((channels, n_freqs, num_frames), dtype=np.complex64)
    stride_c, stride_t = padded.strides
    for ch in range(channels):
        frames = np.lib.stride_tricks.as_strided(
            padded[ch],
            shape=(num_frames, n_fft),
            strides=(hop_length * stride_t, stride_t),
            writeable=False,
        )
        _ = stride_c
        spec = np.fft.rfft(frames * window[np.newaxis, :], n=n_fft, axis=-1, norm=fft_norm)
        out[ch] = spec.T.astype(np.complex64)
    return np.ascontiguousarray(out, dtype=np.complex64)


def numpy_istft(
    stft_matrix: NDArray[np.complex64],
    *,
    n_fft: int = DEFAULT_STFT_N_FFT,
    hop_length: int = DEFAULT_STFT_HOP_LENGTH,
    length: int | None = None,
    center: bool = True,
    window_type: str = "hann",
    normalized: bool = False,
) -> NDArray[np.float32]:
    """Invert a multi-channel ``(channels, n_freqs, n_frames)`` STFT purely in NumPy.

    Uses squared window COLA normalization to achieve near-machine-precision
    reconstruction across arbitrary signal lengths.
    """
    _require_positive_int(n_fft, "n_fft")
    if n_fft % 2 != 0:
        raise ContractValidationError(f"n_fft must be even, got {n_fft}.")
    _require_positive_int(hop_length, "hop_length")
    if hop_length > n_fft // 2:
        raise ContractValidationError(
            f"hop_length ({hop_length}) must be <= n_fft // 2 ({n_fft // 2}) "
            "for Hann COLA overlap-add."
        )
    if window_type not in ("hann", "rect"):
        raise ContractValidationError(f"window_type must be 'hann' or 'rect', got {window_type!r}.")
    if length is not None:
        _require_positive_int(length, "length")

    spec = np.asarray(stft_matrix)
    if spec.ndim != 3:
        raise AudioProcessingError(
            f"Expected 3D STFT tensor (channels, n_freqs, n_frames), got {spec.ndim}D."
        )
    channels, n_freqs, num_frames = spec.shape
    expected_freqs = (n_fft // 2) + 1
    if n_freqs != expected_freqs:
        raise AudioProcessingError(
            f"STFT frequency bins ({n_freqs}) do not match n_fft={n_fft} "
            f"(expected {expected_freqs})."
        )
    if channels <= 0 or num_frames <= 0:
        raise AudioProcessingError(f"STFT tensor must be non-empty, got shape {spec.shape}.")
    if not np.all(np.isfinite(spec.real)) or not np.all(np.isfinite(spec.imag)):
        raise AudioProcessingError("STFT tensor contains NaN or Inf values.")

    if window_type == "rect":
        window = np.ones(n_fft, dtype=np.float64)
    else:
        window = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    window_sq = window * window
    out_len = n_fft + (num_frames - 1) * hop_length
    fft_norm: Literal["backward", "ortho", "forward"] | None = "ortho" if normalized else None

    recon = np.zeros((channels, out_len), dtype=np.float64)
    envelope = np.zeros(out_len, dtype=np.float64)

    # Vectorized per-channel inverse rFFT: (channels, n_frames, n_fft)
    spec_f64 = spec.astype(np.complex128, copy=False).transpose(0, 2, 1)
    time_frames = np.fft.irfft(spec_f64, n=n_fft, axis=-1, norm=fft_norm)
    time_frames *= window[np.newaxis, np.newaxis, :]

    for frame_idx in range(num_frames):
        pos = frame_idx * hop_length
        recon[:, pos : pos + n_fft] += time_frames[:, frame_idx, :]
        envelope[pos : pos + n_fft] += window_sq

    valid = envelope > 1e-12
    recon[:, valid] /= envelope[valid][np.newaxis, :]

    if center:
        pad = n_fft // 2
        if length is not None:
            end = pad + length
            if end <= recon.shape[1]:
                trimmed = recon[:, pad:end]
            else:
                trimmed = np.zeros((channels, length), dtype=np.float64)
                avail = max(0, recon.shape[1] - pad)
                if avail > 0:
                    trimmed[:, :avail] = recon[:, pad : pad + avail]
        else:
            trimmed = recon[:, pad : max(pad + 1, recon.shape[1] - pad)]
    elif length is not None:
        if length <= recon.shape[1]:
            trimmed = recon[:, :length]
        else:
            trimmed = np.zeros((channels, length), dtype=np.float64)
            trimmed[:, : recon.shape[1]] = recon
    else:
        trimmed = recon

    # Return (frames, channels) float32 matching Mashup Studio audio layout
    return np.ascontiguousarray(trimmed.T, dtype=np.float32)


def stft_to_onnx_tensor(spec: NDArray[np.complex64]) -> NDArray[np.float32]:
    """Pack ``(C, F, T)`` complex STFT into real-valued ``(1, 2*C, F, T)`` ONNX input."""
    channels, n_freqs, n_frames = spec.shape
    packed = np.empty((1, 2 * channels, n_freqs, n_frames), dtype=np.float32)
    for ch in range(channels):
        packed[0, 2 * ch] = spec[ch].real
        packed[0, 2 * ch + 1] = spec[ch].imag
    return np.ascontiguousarray(packed, dtype=np.float32)


def onnx_tensor_to_stft(
    tensor: NDArray[np.float32],
    *,
    channels: int,
) -> NDArray[np.complex64]:
    """Unpack ``(1, 2*C, F, T)`` or ``(2*C, F, T)`` real/imag tensor to ``(C, F, T)`` complex."""
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise AudioProcessingError(f"Expected batch size 1 in STFT output, got {arr.shape}.")
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[0] != (2 * channels):
        raise AudioProcessingError(
            f"Expected STFT output with {2 * channels} real/imag channels, got shape {arr.shape}."
        )
    _, n_freqs, n_frames = arr.shape
    spec = np.empty((channels, n_freqs, n_frames), dtype=np.complex64)
    for ch in range(channels):
        spec[ch] = arr[2 * ch] + (1j * arr[2 * ch + 1])
    return np.ascontiguousarray(spec, dtype=np.complex64)


# ---------------------------------------------------------------------------
# 5. Chunked ONNX Stem Separation Engine (Time & STFT Domains)
# ---------------------------------------------------------------------------


_STEM_NAME_ALIASES: Final[Mapping[str, StemKind]] = {
    "vocals": StemKind.VOCALS,
    "vocal": StemKind.VOCALS,
    "lead_vocals": StemKind.LEAD_VOCALS,
    "lead": StemKind.LEAD_VOCALS,
    "backing_vocals": StemKind.BACKING_VOCALS,
    "backing": StemKind.BACKING_VOCALS,
    "instrumental": StemKind.INSTRUMENTAL,
    "inst": StemKind.INSTRUMENTAL,
    "accompaniment": StemKind.INSTRUMENTAL,
    "no_vocals": StemKind.INSTRUMENTAL,
    "drums": StemKind.DRUMS,
    "drum": StemKind.DRUMS,
    "bass": StemKind.BASS,
    "other": StemKind.OTHER,
    "melody": StemKind.OTHER,
    "guitar": StemKind.GUITAR,
    "keys": StemKind.KEYS,
    "piano": StemKind.KEYS,
}

# Precompiled token-boundary patterns sorted by descending alias length so compound names
# like "no_vocals", "lead_vocals", and "backing_vocals" always match before "vocals"/"vocal",
# and unrelated words ("another_out", "instance_0") never false-match.
_STEM_NAME_ALIAS_PATTERNS: Final[tuple[tuple[re.Pattern[str], StemKind], ...]] = tuple(
    (
        re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"),
        stem_kind,
    )
    for alias, stem_kind in sorted(
        _STEM_NAME_ALIASES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )
)


_VOCAL_STEM_KINDS: Final[frozenset[StemKind]] = frozenset(
    {StemKind.VOCALS, StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS}
)


def _select_vocal_partition(
    *,
    requested: tuple[StemKind, ...],
    stitched_stems: Mapping[StemKind, NDArray[np.float32]],
    raw_stage0_vocals: NDArray[np.float32] | None,
    two_stage_dry_vocal: bool,
) -> NDArray[np.float32] | None:
    """Select the single canonical vocal partition for phase-exact residual subtraction."""
    if two_stage_dry_vocal and StemKind.VOCALS in requested:
        return raw_stage0_vocals
    if StemKind.VOCALS in requested and StemKind.VOCALS in stitched_stems:
        return stitched_stems[StemKind.VOCALS]
    if (
        StemKind.LEAD_VOCALS in requested
        and StemKind.BACKING_VOCALS in requested
        and StemKind.LEAD_VOCALS in stitched_stems
        and StemKind.BACKING_VOCALS in stitched_stems
    ):
        return np.ascontiguousarray(
            stitched_stems[StemKind.LEAD_VOCALS].astype(np.float64)
            + stitched_stems[StemKind.BACKING_VOCALS].astype(np.float64),
            dtype=np.float32,
        )
    if StemKind.LEAD_VOCALS in requested and StemKind.LEAD_VOCALS in stitched_stems:
        return stitched_stems[StemKind.LEAD_VOCALS]
    return raw_stage0_vocals


def _resolve_stem_kind_from_output_name(name: str) -> StemKind | None:
    normalized = name.strip().lower().replace("-", "_")
    if normalized in _STEM_NAME_ALIASES:
        return _STEM_NAME_ALIASES[normalized]
    for pattern, stem_kind in _STEM_NAME_ALIAS_PATTERNS:
        if pattern.search(normalized) is not None:
            return stem_kind
    return None


class OnnxStemEngine:
    """Chunked, overlap-add ONNX stem separator supporting time- and STFT-domain models."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        config: SeparationEngineConfig | None = None,
        expected_sha256: str | None = None,
        checkpoint: ModelCheckpointRef | None = None,
        allow_gpl_external_data: bool = False,
        allow_unstated_verify: bool = False,
        session_factory: Callable[..., object] | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        try:
            self._model_size_bytes = int(self._model_path.stat().st_size)
        except OSError:
            self._model_size_bytes = 0
        self._config = SeparationEngineConfig() if config is None else config
        self._expected_sha256 = expected_sha256
        self._checkpoint = checkpoint
        self._allow_gpl_external_data = allow_gpl_external_data
        self._allow_unstated_verify = allow_unstated_verify
        self._session_factory = session_factory

        self._handle: OnnxSeparationSession | None = self._create_session()
        self._last_session_telemetry = self._handle.telemetry
        self._resolved_domain = self._detect_input_domain()
        (
            self._stft_n_fft,
            self._stft_hop_length,
            self._stft_dim_f,
            self._stft_dim_t,
            self._effective_segment_frames,
        ) = self._resolve_stft_spec()
        self._compensate = float(self._config.compensate)

    def _create_session(self) -> OnnxSeparationSession:
        return create_separation_onnx_session(
            self._model_path,
            preferred_providers=self._config.preferred_providers,
            prefer_gpu=self._config.prefer_gpu,
            allow_cpu_fallback=self._config.allow_cpu_fallback,
            platform_name=self._config.platform_name,
            available_providers=self._config.available_providers,
            expected_sha256=self._expected_sha256,
            checkpoint=self._checkpoint,
            allow_gpl_external_data=self._allow_gpl_external_data,
            allow_unstated_verify=self._allow_unstated_verify,
            session_factory=self._session_factory,
        )

    def _ensure_handle(self) -> OnnxSeparationSession:
        if self._handle is None:
            self._handle = self._create_session()
            self._last_session_telemetry = self._handle.telemetry
        return self._handle

    def release_session(self) -> None:
        """Release the loaded ONNX session to reclaim RAM before heavy post-processing."""
        if self._handle is not None:
            self._last_session_telemetry = self._handle.telemetry
            self._handle = None
            gc.collect()

    @property
    def telemetry(self) -> SeparationSessionTelemetry:
        if self._handle is not None:
            return self._handle.telemetry
        return self._last_session_telemetry

    @property
    def resolved_domain(self) -> ModelInputDomain:
        return self._resolved_domain

    @property
    def stft_n_fft(self) -> int:
        return self._stft_n_fft

    @property
    def stft_hop_length(self) -> int:
        return self._stft_hop_length

    @property
    def stft_dim_f(self) -> int | None:
        return self._stft_dim_f

    @property
    def stft_dim_t(self) -> int | None:
        return self._stft_dim_t

    @property
    def effective_segment_frames(self) -> int:
        return self._effective_segment_frames

    def _resolve_stft_spec(self) -> tuple[int, int, int | None, int | None, int]:
        """Inspect ONNX input tensor shape to derive STFT/MDX-Net static or dynamic parameters."""
        cfg_n_fft = self._config.n_fft
        cfg_hop = self._config.hop_length
        cfg_seg = self._config.segment_frames
        if self._resolved_domain is not ModelInputDomain.STFT:
            # Inspect static time dimension on 3D TIME-domain models: (B, C, T) or (B, T, C)
            inputs = self._ensure_handle().session.get_inputs()
            eff_seg = cfg_seg
            if inputs:
                in_shape = tuple(inputs[0].shape)
                if len(in_shape) == 3:
                    d1, d2 = in_shape[1], in_shape[2]
                    d1_int = (
                        int(d1)
                        if isinstance(d1, int) and not isinstance(d1, bool) and d1 > 0
                        else None
                    )
                    d2_int = (
                        int(d2)
                        if isinstance(d2, int) and not isinstance(d2, bool) and d2 > 0
                        else None
                    )
                    if d2_int in (1, 2) and d1_int not in (1, 2):
                        if d1_int is not None:
                            eff_seg = d1_int
                    elif d1_int in (1, 2) and d2_int not in (1, 2):
                        if d2_int is not None:
                            eff_seg = d2_int
                    elif d2_int is not None and d2_int > 2:
                        eff_seg = d2_int
                    elif d1_int is not None and d1_int > 2:
                        eff_seg = d1_int
            return (cfg_n_fft, cfg_hop, None, None, eff_seg)

        inputs = self._ensure_handle().session.get_inputs()
        if not inputs:
            return (cfg_n_fft, cfg_hop, None, None, cfg_seg)
        in_shape = tuple(inputs[0].shape)
        if len(in_shape) != 4:
            return (cfg_n_fft, cfg_hop, None, None, cfg_seg)

        raw_f = in_shape[2]
        raw_t = in_shape[3]
        dim_f = (
            int(raw_f)
            if isinstance(raw_f, int) and not isinstance(raw_f, bool) and raw_f > 0
            else None
        )
        dim_t = (
            int(raw_t)
            if isinstance(raw_t, int) and not isinstance(raw_t, bool) and raw_t > 0
            else None
        )

        n_fft = cfg_n_fft
        hop_length = cfg_hop
        if dim_f is not None:
            full_cfg_bins = (cfg_n_fft // 2) + 1
            if dim_f in (full_cfg_bins, cfg_n_fft // 2) or dim_f < (cfg_n_fft // 2):
                # Configured n_fft accommodates dim_f (exact, Nyquist-trimmed, or MDX subset).
                n_fft = cfg_n_fft
                hop_length = cfg_hop
            else:
                # Static MDX-Net 4D STFT checkpoint exceeding default n_fft=2048.
                if dim_f == 2048:
                    n_fft = 6144
                    hop_length = 1024 if cfg_hop == DEFAULT_STFT_HOP_LENGTH else cfg_hop
                elif dim_f == 3072:
                    n_fft = 7680
                    hop_length = 1024 if cfg_hop == DEFAULT_STFT_HOP_LENGTH else cfg_hop
                else:
                    n_fft = max(cfg_n_fft, 2 * dim_f)
                    if n_fft % 2 != 0:
                        n_fft += 1
                    hop_length = (
                        1024 if (dim_f >= 2048 and cfg_hop == DEFAULT_STFT_HOP_LENGTH) else cfg_hop
                    )
            hop_length = min(hop_length, n_fft // 2)

        if dim_t is not None:
            # SCNet uses a fixed audio segment (e.g. 343,980 samples right-padded to match dim_t);
            # standard MDX-Net models derive exact segment length from (dim_t - 1) * hop_length.
            if self._config.stft_standardize:
                eff_seg = cfg_seg
            else:
                eff_seg = max(1, (dim_t - 1) * hop_length) if dim_t > 1 else max(1, hop_length // 2)
        else:
            eff_seg = cfg_seg
        return (n_fft, hop_length, dim_f, dim_t, eff_seg)

    def _detect_input_domain(self) -> ModelInputDomain:
        if self._config.input_domain is not ModelInputDomain.AUTO:
            return self._config.input_domain
        inputs = self._ensure_handle().session.get_inputs()
        if not inputs:
            raise AudioProcessingError("ONNX separation model declares no input tensors.")
        rank = len(tuple(inputs[0].shape))
        if rank == 4:
            return ModelInputDomain.STFT
        if rank == 3:
            return ModelInputDomain.TIME
        raise AudioProcessingError(
            f"Cannot auto-detect input domain for ONNX input rank {rank} "
            f"(shape={tuple(inputs[0].shape)}); expected rank 3 (time) or rank 4 (STFT)."
        )

    def _run_session_with_runtime_fallback(
        self,
        input_name: str,
        feed_tensor: NDArray[np.float32],
    ) -> Sequence[object]:
        handle = self._ensure_handle()
        try:
            return handle.session.run(None, {input_name: feed_tensor})
        except Exception as err:
            if is_corrupted_onnx_error(err):
                raise CacheIntegrityError(
                    f"ONNX model {self._model_path} failed with invalid graph/protobuf error "
                    f"during execution: {err}"
                ) from err
            active = handle.telemetry.active_providers
            has_non_cpu = any(p != "CPUExecutionProvider" for p in active)
            if not (self._config.allow_cpu_fallback and has_non_cpu):
                raise AudioProcessingError(f"ONNX stem inference failed: {err}") from err
            # Hardware EP runtime failure -> transparently rebuild on CPU and retry
            prev = handle.telemetry
            self._handle = None
            gc.collect()
            cpu_handle = create_separation_onnx_session(
                self._model_path,
                preferred_providers=("CPUExecutionProvider",),
                prefer_gpu=False,
                allow_cpu_fallback=False,
                expected_sha256=None,
                session_factory=self._session_factory,
            )
            self._handle = OnnxSeparationSession(
                session=cpu_handle.session,
                telemetry=SeparationSessionTelemetry(
                    requested_providers=prev.requested_providers,
                    active_providers=cpu_handle.telemetry.active_providers,
                    fell_back_to_cpu=True,
                    fallback_reason=f"Runtime EP failure ({type(err).__name__}: {err})",
                    directml_configured=prev.directml_configured,
                    enable_mem_pattern=cpu_handle.telemetry.enable_mem_pattern,
                    execution_mode=cpu_handle.telemetry.execution_mode,
                ),
            )
            self._last_session_telemetry = self._handle.telemetry
            try:
                return self._handle.session.run(None, {input_name: feed_tensor})
            except Exception as cpu_err:
                raise AudioProcessingError(
                    f"ONNX inference failed on hardware EP ({err}) and CPU fallback ({cpu_err})."
                ) from cpu_err

    def _extract_segment_stems_time(
        self,
        segment: NDArray[np.float32],
        requested_stems: tuple[StemKind, ...],
        phase_exact_subtraction: bool,
        *,
        two_stage_dry_vocal: bool = False,
        bleed_gate_enabled: bool = False,
        model_produced_stems: set[StemKind] | None = None,
    ) -> dict[StemKind, NDArray[np.float32]]:
        inputs = self._ensure_handle().session.get_inputs()
        input_meta = inputs[0]
        in_shape = tuple(input_meta.shape)
        seg_len, channels = segment.shape

        channels_last = len(in_shape) == 3 and in_shape[2] == channels and in_shape[1] != channels
        if channels_last:
            feed = np.ascontiguousarray(segment[np.newaxis, :, :], dtype=np.float32)
        else:
            feed = np.ascontiguousarray(segment.T[np.newaxis, :, :], dtype=np.float32)

        raw_outputs = self._run_session_with_runtime_fallback(input_meta.name, feed)
        output_metas = self._ensure_handle().session.get_outputs()
        stem_arrays = self._map_time_outputs(
            raw_outputs,
            output_metas,
            seg_len=seg_len,
            channels=channels,
            channels_last=channels_last,
            requested_stems=requested_stems,
        )
        return self._finalize_requested_stems(
            stem_arrays,
            mix_segment=segment,
            requested_stems=requested_stems,
            phase_exact_subtraction=phase_exact_subtraction,
            two_stage_dry_vocal=two_stage_dry_vocal,
            bleed_gate_enabled=bleed_gate_enabled,
            model_produced_stems=model_produced_stems,
        )

    def _extract_segment_stems_stft(
        self,
        segment: NDArray[np.float32],
        requested_stems: tuple[StemKind, ...],
        phase_exact_subtraction: bool,
        *,
        two_stage_dry_vocal: bool = False,
        bleed_gate_enabled: bool = False,
        model_produced_stems: set[StemKind] | None = None,
    ) -> dict[StemKind, NDArray[np.float32]]:
        seg_len, channels = segment.shape
        seg_for_stft = segment
        if self._config.stft_standardize:
            # Official SCNet right-padding so centered STFT yields an even frame count (e.g. 338).
            hop = self._stft_hop_length
            scnet_pad = hop - (seg_len % hop)
            if ((seg_len + scnet_pad) // hop) % 2 == 0:
                scnet_pad += hop
            seg_for_stft = np.pad(
                segment,
                ((0, scnet_pad), (0, 0)),
                mode="constant",
            )

        spec = numpy_stft(
            seg_for_stft,
            n_fft=self._stft_n_fft,
            hop_length=self._stft_hop_length,
            center=True,
            window_type=self._config.stft_window,
            normalized=self._config.stft_normalized,
        )
        inputs = self._ensure_handle().session.get_inputs()
        input_meta = inputs[0]
        full_freq_bins = int(spec.shape[1])
        orig_time_frames = int(spec.shape[2])

        spec_in = spec
        if self._stft_dim_f is not None:
            if full_freq_bins >= self._stft_dim_f:
                spec_in = spec_in[:, : self._stft_dim_f, :]
            else:
                padded_f = np.zeros(
                    (channels, self._stft_dim_f, spec_in.shape[2]), dtype=np.complex64
                )
                padded_f[:, :full_freq_bins, :] = spec_in
                spec_in = padded_f

        if self._stft_dim_t is not None and spec_in.shape[2] != self._stft_dim_t:
            if spec_in.shape[2] > self._stft_dim_t:
                spec_in = spec_in[:, :, : self._stft_dim_t]
            else:
                padded_t = np.zeros(
                    (channels, spec_in.shape[1], self._stft_dim_t), dtype=np.complex64
                )
                padded_t[:, :, : spec_in.shape[2]] = spec_in
                spec_in = padded_t

        feed = stft_to_onnx_tensor(spec_in)
        spec_mean = 0.0
        spec_std = 1.0
        if self._config.stft_standardize:
            feed_f64 = feed.astype(np.float64, copy=False)
            spec_mean = float(np.mean(feed_f64))
            spec_std = float(np.std(feed_f64, ddof=1)) if feed_f64.size > 1 else 0.0
            feed = np.ascontiguousarray(
                (feed_f64 - spec_mean) / (1e-5 + spec_std), dtype=np.float32
            )

        raw_outputs = self._run_session_with_runtime_fallback(input_meta.name, feed)
        if self._config.stft_standardize:
            raw_outputs = [
                np.ascontiguousarray(
                    np.asarray(out, dtype=np.float64) * spec_std + spec_mean,
                    dtype=np.float32,
                )
                for out in raw_outputs
            ]
        output_metas = self._ensure_handle().session.get_outputs()
        stem_specs = self._map_stft_outputs(
            raw_outputs,
            output_metas,
            channels=channels,
            requested_stems=requested_stems,
        )
        stem_arrays: dict[StemKind, NDArray[np.float32]] = {}
        for stem_kind, out_spec in stem_specs.items():
            # Restore upper frequency bins via zero-padding (MDX-Net dim_f < n_fft // 2 + 1)
            if out_spec.shape[1] < full_freq_bins:
                padded_spec = np.zeros(
                    (out_spec.shape[0], full_freq_bins, out_spec.shape[2]),
                    dtype=np.complex64,
                )
                padded_spec[:, : out_spec.shape[1], :] = out_spec
                out_spec = padded_spec
            elif out_spec.shape[1] > full_freq_bins:
                out_spec = out_spec[:, :full_freq_bins, :]

            if out_spec.shape[2] > orig_time_frames:
                out_spec = out_spec[:, :, :orig_time_frames]
            elif out_spec.shape[2] < orig_time_frames:
                padded_out_t = np.zeros(
                    (out_spec.shape[0], full_freq_bins, orig_time_frames),
                    dtype=np.complex64,
                )
                padded_out_t[:, :, : out_spec.shape[2]] = out_spec
                out_spec = padded_out_t

            reconstructed = numpy_istft(
                out_spec,
                n_fft=self._stft_n_fft,
                hop_length=self._stft_hop_length,
                length=seg_len,
                center=True,
                window_type=self._config.stft_window,
                normalized=self._config.stft_normalized,
            )
            if abs(self._compensate - 1.0) > 1e-9:
                reconstructed = np.ascontiguousarray(
                    reconstructed * np.float32(self._compensate), dtype=np.float32
                )
            stem_arrays[stem_kind] = reconstructed
        if self._config.invert_primary_output and len(stem_arrays) == 1:
            # E.g. UVR_MDXNET_KARA_2.onnx emits the karaoke/backing stem as its single output;
            # map it to secondary (BACKING_VOCALS) and recover primary as mix - out.
            sole_kind, sole_audio = next(iter(stem_arrays.items()))
            if (
                self._config.output_stem_order is not None
                and len(self._config.output_stem_order) >= 2
                and sole_kind is self._config.output_stem_order[0]
            ):
                primary_kind = self._config.output_stem_order[0]
                secondary_kind = self._config.output_stem_order[1]
                stem_arrays = {
                    secondary_kind: sole_audio,
                    primary_kind: np.ascontiguousarray(segment + (-sole_audio), dtype=np.float32),
                }
        return self._finalize_requested_stems(
            stem_arrays,
            mix_segment=segment,
            requested_stems=requested_stems,
            phase_exact_subtraction=phase_exact_subtraction,
            two_stage_dry_vocal=two_stage_dry_vocal,
            bleed_gate_enabled=bleed_gate_enabled,
            model_produced_stems=model_produced_stems,
        )

    def _to_segment_f32(
        self,
        raw: object,
        *,
        seg_len: int,
        channels: int,
        channels_last: bool,
    ) -> NDArray[np.float32]:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise AudioProcessingError(
                f"Expected 2D/3D time-domain stem output, got shape {arr.shape}."
            )
        if channels_last and arr.shape == (seg_len, channels):
            return np.ascontiguousarray(arr, dtype=np.float32)
        if arr.shape == (channels, seg_len):
            return np.ascontiguousarray(arr.T, dtype=np.float32)
        if arr.shape == (seg_len, channels):
            return np.ascontiguousarray(arr, dtype=np.float32)
        raise AudioProcessingError(
            f"Unexpected time-domain stem output shape {arr.shape} for "
            f"(frames={seg_len}, channels={channels})."
        )

    def _stem_order_for_count(
        self,
        count: int,
        requested_stems: tuple[StemKind, ...],
    ) -> tuple[StemKind, ...]:
        if (
            self._config.output_stem_order is not None
            and len(self._config.output_stem_order) >= count
        ):
            return self._config.output_stem_order[:count]
        if count == 1:
            return (requested_stems[0],)
        if count == 2:
            return (StemKind.VOCALS, StemKind.INSTRUMENTAL)
        if count == 4:
            return (StemKind.VOCALS, StemKind.DRUMS, StemKind.BASS, StemKind.OTHER)
        if count == 6:
            return (
                StemKind.VOCALS,
                StemKind.DRUMS,
                StemKind.BASS,
                StemKind.OTHER,
                StemKind.GUITAR,
                StemKind.KEYS,
            )
        if len(requested_stems) >= count:
            return requested_stems[:count]
        raise AudioProcessingError(
            f"Cannot map {count} anonymous ONNX outputs to requested stems {requested_stems}; "
            "provide explicit output_stem_order."
        )

    def _map_time_outputs(
        self,
        raw_outputs: Sequence[object],
        output_metas: Sequence[_OnnxNodeArgProtocol],
        *,
        seg_len: int,
        channels: int,
        channels_last: bool,
        requested_stems: tuple[StemKind, ...],
    ) -> dict[StemKind, NDArray[np.float32]]:
        if not raw_outputs:
            raise AudioProcessingError("ONNX time-domain model returned zero output tensors.")

        if len(raw_outputs) == 1:
            arr = np.asarray(raw_outputs[0], dtype=np.float32)
            if arr.ndim == 4 and arr.shape[0] == 1:
                num_stems = int(arr.shape[1])
                order = self._stem_order_for_count(num_stems, requested_stems)
                return {
                    stem_kind: self._to_segment_f32(
                        arr[0, idx],
                        seg_len=seg_len,
                        channels=channels,
                        channels_last=channels_last,
                    )
                    for idx, stem_kind in enumerate(order)
                }
            resolved = (
                _resolve_stem_kind_from_output_name(output_metas[0].name) if output_metas else None
            )
            stem_kind = (
                resolved
                if resolved is not None
                else self._stem_order_for_count(1, requested_stems)[0]
            )
            return {
                stem_kind: self._to_segment_f32(
                    arr,
                    seg_len=seg_len,
                    channels=channels,
                    channels_last=channels_last,
                )
            }

        fallback_order = self._stem_order_for_count(len(raw_outputs), requested_stems)
        assignments = self._assign_output_stem_kinds(output_metas, len(raw_outputs), fallback_order)
        mapped: dict[StemKind, NDArray[np.float32]] = {}
        for idx, raw in enumerate(raw_outputs):
            selected_stem = assignments[idx]
            if selected_stem is None:
                continue
            mapped[selected_stem] = self._to_segment_f32(
                raw,
                seg_len=seg_len,
                channels=channels,
                channels_last=channels_last,
            )
        return mapped

    @staticmethod
    def _assign_output_stem_kinds(
        output_metas: Sequence[_OnnxNodeArgProtocol],
        count: int,
        fallback_order: Sequence[StemKind],
    ) -> list[StemKind | None]:
        """Assign ONNX outputs to stems in two passes: explicit names first, then fallbacks."""
        assignments: list[StemKind | None] = [None] * count
        claimed: set[StemKind] = set()
        # Pass 1: honor every unique explicitly named output tensor before unnamed fallbacks.
        for idx in range(count):
            resolved = (
                _resolve_stem_kind_from_output_name(output_metas[idx].name)
                if idx < len(output_metas)
                else None
            )
            if resolved is not None and resolved not in claimed:
                assignments[idx] = resolved
                claimed.add(resolved)
        # Pass 2: assign remaining unnamed/duplicate outputs without stealing Pass-1 claims.
        for idx in range(count):
            if assignments[idx] is not None:
                continue
            if idx < len(fallback_order) and fallback_order[idx] not in claimed:
                selected: StemKind | None = fallback_order[idx]
            else:
                selected = next((s for s in fallback_order if s not in claimed), None)
            if selected is not None:
                assignments[idx] = selected
                claimed.add(selected)
        return assignments

    def _map_stft_outputs(
        self,
        raw_outputs: Sequence[object],
        output_metas: Sequence[_OnnxNodeArgProtocol],
        *,
        channels: int,
        requested_stems: tuple[StemKind, ...],
    ) -> dict[StemKind, NDArray[np.complex64]]:
        if not raw_outputs:
            raise AudioProcessingError("ONNX STFT-domain model returned zero output tensors.")

        if len(raw_outputs) == 1:
            arr = np.asarray(raw_outputs[0], dtype=np.float32)
            if arr.ndim == 5 and arr.shape[0] == 1:
                num_stems = int(arr.shape[1])
                order = self._stem_order_for_count(num_stems, requested_stems)
                return {
                    stem_kind: onnx_tensor_to_stft(arr[0, idx], channels=channels)
                    for idx, stem_kind in enumerate(order)
                }
            resolved = (
                _resolve_stem_kind_from_output_name(output_metas[0].name) if output_metas else None
            )
            stem_kind = (
                resolved
                if resolved is not None
                else self._stem_order_for_count(1, requested_stems)[0]
            )
            return {stem_kind: onnx_tensor_to_stft(arr, channels=channels)}

        fallback_order = self._stem_order_for_count(len(raw_outputs), requested_stems)
        assignments = self._assign_output_stem_kinds(output_metas, len(raw_outputs), fallback_order)
        mapped: dict[StemKind, NDArray[np.complex64]] = {}
        for idx, raw in enumerate(raw_outputs):
            selected_stem = assignments[idx]
            if selected_stem is None:
                continue
            mapped[selected_stem] = onnx_tensor_to_stft(
                np.asarray(raw, dtype=np.float32), channels=channels
            )
        return mapped

    def _finalize_requested_stems(
        self,
        produced: dict[StemKind, NDArray[np.float32]],
        *,
        mix_segment: NDArray[np.float32],
        requested_stems: tuple[StemKind, ...],
        phase_exact_subtraction: bool,
        two_stage_dry_vocal: bool = False,
        bleed_gate_enabled: bool = False,
        model_produced_stems: set[StemKind] | None = None,
    ) -> dict[StemKind, NDArray[np.float32]]:
        if model_produced_stems is not None:
            model_produced_stems.update(produced.keys())
        # Enforce phase-exact polarity-inverted vocal subtraction whenever instrumental
        # is requested with phase_exact_subtraction=True (per docs/SPEC.md), even when
        # a 2-stem model also emits a direct neural instrumental output.
        if (
            phase_exact_subtraction
            and (StemKind.INSTRUMENTAL in requested_stems or bleed_gate_enabled)
            and StemKind.VOCALS in produced
            and (
                StemKind.INSTRUMENTAL in requested_stems
                or StemKind.INSTRUMENTAL in produced
                or bleed_gate_enabled
            )
        ):
            produced[StemKind.INSTRUMENTAL] = np.ascontiguousarray(
                mix_segment + (-produced[StemKind.VOCALS]), dtype=np.float32
            )
        if (
            phase_exact_subtraction
            and (StemKind.VOCALS in requested_stems or two_stage_dry_vocal)
            and StemKind.VOCALS not in produced
            and StemKind.INSTRUMENTAL in produced
        ):
            produced[StemKind.VOCALS] = np.ascontiguousarray(
                mix_segment + (-produced[StemKind.INSTRUMENTAL]), dtype=np.float32
            )
        if (
            phase_exact_subtraction
            and not two_stage_dry_vocal
            and StemKind.BACKING_VOCALS in requested_stems
            and StemKind.BACKING_VOCALS not in produced
            and StemKind.LEAD_VOCALS in produced
        ):
            produced[StemKind.BACKING_VOCALS] = np.ascontiguousarray(
                mix_segment + (-produced[StemKind.LEAD_VOCALS]), dtype=np.float32
            )
        if (
            phase_exact_subtraction
            and not two_stage_dry_vocal
            and StemKind.LEAD_VOCALS in requested_stems
            and StemKind.LEAD_VOCALS not in produced
            and StemKind.BACKING_VOCALS in produced
        ):
            produced[StemKind.LEAD_VOCALS] = np.ascontiguousarray(
                mix_segment + (-produced[StemKind.BACKING_VOCALS]), dtype=np.float32
            )

        deferred_stems: frozenset[StemKind] = frozenset()
        extra_keep: list[StemKind] = []
        if two_stage_dry_vocal:
            vocal_src = (
                StemKind.VOCALS
                if StemKind.VOCALS in produced
                else (StemKind.LEAD_VOCALS if StemKind.LEAD_VOCALS in produced else None)
            )
            if vocal_src is None:
                raise AudioProcessingError(
                    f"two_stage_dry_vocal=True requires model {self._model_path.name} to produce "
                    "a vocal stem (vocals or lead_vocals), but it produced only: "
                    f"{[s.value for s in produced]}."
                )
            extra_keep.append(vocal_src)
            deferred_stems = frozenset(
                {StemKind.VOCALS, StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS}
            )

        if bleed_gate_enabled and StemKind.INSTRUMENTAL in produced:
            extra_keep.append(StemKind.INSTRUMENTAL)

        missing = [s for s in requested_stems if s not in produced and s not in deferred_stems]
        if missing:
            raise AudioProcessingError(
                f"ONNX model {self._model_path.name} did not produce requested stem(s): "
                f"{[s.value for s in missing]} (available: {[s.value for s in produced]})."
            )

        result: dict[StemKind, NDArray[np.float32]] = {}
        for stem in requested_stems:
            if stem in produced:
                result[stem] = produced[stem]
        for stem in extra_keep:
            if stem in produced and stem not in result:
                result[stem] = produced[stem]
        return result

    def separate_array(
        self,
        audio: NDArray[np.float32],
        *,
        stems: Sequence[StemKind],
        sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
        overlap: int | OverlapMode = OverlapMode.BALANCED,
        phase_exact_subtraction: bool = True,
        two_stage_dry_vocal: bool = False,
        bleed_gate_enabled: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> SeparationOutput:
        """Run chunked, overlap-add ONNX separation and optional Track-B post-processing."""
        if not stems:
            raise ContractValidationError("stems must contain at least one StemKind.")
        sr = _require_positive_int(sample_rate_hz, "sample_rate_hz")
        requested = tuple(dict.fromkeys(stems))
        ov = validate_overlap(overlap)
        stereo = _ensure_stereo_f32(audio)
        total_frames, channels = stereo.shape

        # Resample to the model's native training rate (e.g. 44.1 kHz for SCNet/MDX/RoFormer)
        # so learned frequency bands align accurately even on 48 kHz DJ studio projects.
        model_sr = self._config.model_sample_rate_hz
        needs_model_resample = model_sr is not None and model_sr != sr
        if needs_model_resample:
            assert model_sr is not None
            proc_audio = _ensure_stereo_f32(resample_audio(stereo, sr, model_sr))
        else:
            proc_audio = stereo
        proc_total_frames = int(proc_audio.shape[0])

        seg_frames = self._effective_segment_frames
        eff_chunk_frames = max(
            self._config.chunk_frames,
            seg_frames,
            2 * self._config.crossfade_frames,
        )
        chunks = split_overlapping_chunks(
            proc_audio,
            chunk_frames=eff_chunk_frames,
            crossfade_frames=self._config.crossfade_frames,
        )
        win_1d = _overlap_add_window(seg_frames)
        win_2d = win_1d[:, np.newaxis]

        # Precompute total forward pass count for deterministic progress reporting
        chunk_plans: list[tuple[AudioChunk, int, tuple[int, ...]]] = []
        total_passes = 0
        for chunk in chunks:
            hop, starts = compute_sliding_window_starts(
                int(chunk.audio.shape[0]),
                segment_frames=seg_frames,
                overlap=ov,
            )
            chunk_plans.append((chunk, hop, starts))
            total_passes += len(starts)

        per_stem_chunks: dict[StemKind, list[NDArray[np.float32]]] = {}
        model_produced_stems: set[StemKind] = set()
        completed_passes = 0
        hop_used = seg_frames // ov

        for chunk, _chunk_hop, starts in chunk_plans:
            chunk_audio = chunk.audio
            chunk_len = int(chunk_audio.shape[0])
            acc_buffers: dict[StemKind, NDArray[np.float64]] = {}
            weight_acc = np.zeros(chunk_len, dtype=np.float64)

            for start in starts:
                valid_len = min(seg_frames, chunk_len - start)
                if valid_len == seg_frames:
                    seg_in = chunk_audio[start : start + seg_frames]
                else:
                    seg_in = np.zeros((seg_frames, channels), dtype=np.float32)
                    seg_in[:valid_len] = chunk_audio[start : start + valid_len]

                if self._resolved_domain is ModelInputDomain.STFT:
                    seg_out = self._extract_segment_stems_stft(
                        seg_in,
                        requested,
                        phase_exact_subtraction,
                        two_stage_dry_vocal=two_stage_dry_vocal,
                        bleed_gate_enabled=bleed_gate_enabled,
                        model_produced_stems=model_produced_stems,
                    )
                else:
                    seg_out = self._extract_segment_stems_time(
                        seg_in,
                        requested,
                        phase_exact_subtraction,
                        two_stage_dry_vocal=two_stage_dry_vocal,
                        bleed_gate_enabled=bleed_gate_enabled,
                        model_produced_stems=model_produced_stems,
                    )

                w_slice_1d = win_1d[:valid_len]
                w_slice_2d = win_2d[:valid_len]
                weight_acc[start : start + valid_len] += w_slice_1d
                for stem_kind, stem_seg in seg_out.items():
                    if stem_kind not in acc_buffers:
                        acc_buffers[stem_kind] = np.zeros((chunk_len, channels), dtype=np.float64)
                    acc_buffers[stem_kind][start : start + valid_len] += (
                        stem_seg[:valid_len].astype(np.float64, copy=False) * w_slice_2d
                    )

                completed_passes += 1
                if progress_callback is not None:
                    progress_callback(completed_passes, total_passes)

            inv_weights = (1.0 / np.maximum(weight_acc, 1e-12))[:, np.newaxis]
            for stem_kind, buf in acc_buffers.items():
                normalized = np.ascontiguousarray(buf * inv_weights, dtype=np.float32)
                per_stem_chunks.setdefault(stem_kind, []).append(normalized)
            del acc_buffers, weight_acc, inv_weights
            if self._model_size_bytes >= LARGE_MODEL_LOW_MEM_BYTES:
                gc.collect()

        chunk_count = len(chunks)
        del chunks, chunk_plans
        if needs_model_resample:
            del proc_audio

        stitched_stems: dict[StemKind, NDArray[np.float32]] = {}
        for stem_kind, stem_chunks in per_stem_chunks.items():
            stitched = stitch_crossfaded_chunks(
                stem_chunks,
                crossfade_frames=self._config.crossfade_frames,
                total_frames=proc_total_frames,
            )
            if needs_model_resample:
                assert model_sr is not None
                back = _ensure_stereo_f32(resample_audio(stitched, model_sr, sr))
                if back.shape[0] > total_frames:
                    back = np.ascontiguousarray(back[:total_frames], dtype=np.float32)
                elif back.shape[0] < total_frames:
                    pad_n = total_frames - int(back.shape[0])
                    back = np.ascontiguousarray(
                        np.pad(back, ((0, pad_n), (0, 0)), mode="constant"), dtype=np.float32
                    )
                stitched = back
            stitched_stems[stem_kind] = stitched
        del per_stem_chunks

        session_telemetry = self.telemetry

        # Preserve Stage-0 full vocal stem before post-processing modifies vocal buffers
        raw_stage0_vocals = (
            stitched_stems[StemKind.VOCALS]
            if StemKind.VOCALS in stitched_stems
            else stitched_stems.get(StemKind.LEAD_VOCALS)
        )

        # Post-processing Stage 1: Two-Stage Dry Lead Acapella (Karaoke -> Dereverb)
        if two_stage_dry_vocal:
            if self._model_size_bytes >= LARGE_MODEL_LOW_MEM_BYTES:
                # Reclaim Stage-0 large transformer RAM before loading Karaoke/Dereverb sessions.
                self.release_session()
            vocal_audio = raw_stage0_vocals
            if vocal_audio is None:
                raise AudioProcessingError(
                    "two_stage_dry_vocal=True requires an extracted vocal stem "
                    "(vocals or lead_vocals), but none was produced."
                )
            eff_karaoke_hop = self._config.karaoke_hop_length
            if (
                eff_karaoke_hop is None
                and self._config.karaoke_n_fft is not None
                and self._config.karaoke_n_fft // 2 < DEFAULT_STFT_HOP_LENGTH
            ):
                eff_karaoke_hop = self._config.karaoke_n_fft // 2
            eff_dereverb_hop = self._config.dereverb_hop_length
            if (
                eff_dereverb_hop is None
                and self._config.dereverb_n_fft is not None
                and self._config.dereverb_n_fft // 2 < DEFAULT_STFT_HOP_LENGTH
            ):
                eff_dereverb_hop = self._config.dereverb_n_fft // 2
            dry_result = extract_dry_lead_vocal(
                vocal_audio,
                sample_rate_hz=sr,
                karaoke_model_path=self._config.karaoke_model_path,
                dereverb_model_path=self._config.dereverb_model_path,
                prefer_gpu=self._config.prefer_gpu,
                preferred_providers=self._config.preferred_providers,
                allow_cpu_fallback=self._config.allow_cpu_fallback,
                karaoke_n_fft=self._config.karaoke_n_fft,
                karaoke_hop_length=eff_karaoke_hop,
                karaoke_compensate=self._config.karaoke_compensate,
                karaoke_invert_primary_output=self._config.karaoke_invert_primary_output,
                karaoke_model_sample_rate_hz=self._config.karaoke_model_sample_rate_hz,
                dereverb_n_fft=self._config.dereverb_n_fft,
                dereverb_hop_length=eff_dereverb_hop,
                dereverb_compensate=self._config.dereverb_compensate,
                dereverb_invert_primary_output=self._config.dereverb_invert_primary_output,
                dereverb_model_sample_rate_hz=self._config.dereverb_model_sample_rate_hz,
                allow_gpl_external_data=self._allow_gpl_external_data,
                allow_unstated_verify=self._allow_unstated_verify,
            )
            stitched_stems[StemKind.LEAD_VOCALS] = dry_result.dry_lead_vocals
            # Do NOT overwrite StemKind.VOCALS with dry_lead_vocals when LEAD_VOCALS is also
            # requested; keep the Stage-0 full vocal stem intact so VOCALS != LEAD_VOCALS.
            if StemKind.VOCALS in requested and StemKind.LEAD_VOCALS not in requested:
                stitched_stems[StemKind.VOCALS] = dry_result.dry_lead_vocals
            if StemKind.BACKING_VOCALS in requested:
                stitched_stems[StemKind.BACKING_VOCALS] = dry_result.backing_vocals

        # Post-processing Stage 2: 10-second Chunked Wiener Soft-Mask + RMS Bleed Gate
        if bleed_gate_enabled:
            interference = stitched_stems.get(StemKind.INSTRUMENTAL)
            gated_by_buf_id: dict[int, NDArray[np.float32]] = {}
            for vocal_kind in (StemKind.VOCALS, StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS):
                if vocal_kind in requested and vocal_kind in stitched_stems:
                    vocal_buf = stitched_stems[vocal_kind]
                    buf_id = id(vocal_buf)
                    gated = gated_by_buf_id.get(buf_id)
                    if gated is None:
                        gated = apply_wiener_bleed_gate(
                            vocal_buf,
                            sample_rate_hz=sr,
                            interference_audio=interference,
                        )
                        gated_by_buf_id[buf_id] = gated
                    stitched_stems[vocal_kind] = gated

        # Post-processing Stage 3: Re-apply phase-exact polarity-inverted subtraction
        # AFTER two-stage dry vocal & bleed gate. When two_stage_dry_vocal=True and VOCALS
        # is requested, subtract the full Stage-0 vocal stem so stripped backing harmonies
        # and studio vocal reverb are NOT injected back into INSTRUMENTAL.
        if phase_exact_subtraction and StemKind.INSTRUMENTAL in requested:
            final_vocal_ref = _select_vocal_partition(
                requested=requested,
                stitched_stems=stitched_stems,
                raw_stage0_vocals=raw_stage0_vocals,
                two_stage_dry_vocal=two_stage_dry_vocal,
            )
            if final_vocal_ref is not None:
                stitched_stems[StemKind.INSTRUMENTAL] = np.ascontiguousarray(
                    stereo + (-final_vocal_ref), dtype=np.float32
                )
        elif (
            phase_exact_subtraction
            and not two_stage_dry_vocal
            and StemKind.LEAD_VOCALS in requested
            and StemKind.BACKING_VOCALS in requested
            and StemKind.LEAD_VOCALS in stitched_stems
            and StemKind.BACKING_VOCALS in stitched_stems
        ):
            if self._config.invert_primary_output:
                stitched_stems[StemKind.LEAD_VOCALS] = np.ascontiguousarray(
                    stereo + (-stitched_stems[StemKind.BACKING_VOCALS]), dtype=np.float32
                )
            else:
                stitched_stems[StemKind.BACKING_VOCALS] = np.ascontiguousarray(
                    stereo + (-stitched_stems[StemKind.LEAD_VOCALS]), dtype=np.float32
                )
        elif phase_exact_subtraction and StemKind.OTHER in requested:
            # Recompute OTHER as mix residual ONLY when a full partition of all non-OTHER
            # stems emitted by the model is present (never on partial subsets like
            # (DRUMS, OTHER) omitting BASS/VOCALS), and subtract at most ONE vocal partition
            # so VOCALS + LEAD_VOCALS/BACKING_VOCALS are never double-subtracted.
            model_non_other = model_produced_stems - {StemKind.OTHER}
            model_non_vocal_non_other = model_non_other - _VOCAL_STEM_KINDS
            model_vocal_stems = model_non_other & _VOCAL_STEM_KINDS
            model_has_vocal = bool(model_vocal_stems)

            all_non_vocal_present = all(
                stem_kind in requested and stem_kind in stitched_stems
                for stem_kind in model_non_vocal_non_other
            )
            if two_stage_dry_vocal:
                vocal_partition_requested = any(
                    stem_kind in requested for stem_kind in _VOCAL_STEM_KINDS
                )
            else:
                vocal_partition_requested = all(
                    stem_kind in requested and stem_kind in stitched_stems
                    for stem_kind in model_vocal_stems
                )

            vocal_partition: NDArray[np.float32] | None = None
            if model_has_vocal and vocal_partition_requested:
                vocal_partition = _select_vocal_partition(
                    requested=requested,
                    stitched_stems=stitched_stems,
                    raw_stage0_vocals=raw_stage0_vocals,
                    two_stage_dry_vocal=two_stage_dry_vocal,
                )

            full_partition_present = (
                bool(model_non_other)
                and all_non_vocal_present
                and (
                    not model_has_vocal
                    or (vocal_partition_requested and vocal_partition is not None)
                )
            )
            if full_partition_present:
                residual = stereo.astype(np.float64)
                for stem_kind in model_non_vocal_non_other:
                    residual -= stitched_stems[stem_kind].astype(np.float64)
                if vocal_partition is not None:
                    residual -= vocal_partition.astype(np.float64)
                stitched_stems[StemKind.OTHER] = np.ascontiguousarray(residual, dtype=np.float32)

        final_stems = {stem: stitched_stems[stem] for stem in requested}
        return SeparationOutput(
            stems=final_stems,
            telemetry=SeparationInferenceTelemetry(
                forward_passes=completed_passes,
                chunk_count=chunk_count,
                overlap=ov,
                segment_frames=seg_frames,
                hop_frames=hop_used,
                input_domain=self._resolved_domain,
                session_telemetry=session_telemetry,
                two_stage_dry_vocal=two_stage_dry_vocal,
                bleed_gate_enabled=bleed_gate_enabled,
            ),
        )


# ---------------------------------------------------------------------------
# 6. Spawned OS Subprocess Worker Entrypoint & Pool
# ---------------------------------------------------------------------------


class _SubprocessCancelledSignal(BaseException):
    """Internal signal exception raised inside a child process on SIGTERM."""


@dataclass(frozen=True, slots=True)
class _WorkerTaskPayload:
    job_id: str
    source_path: str
    source_audio_sha256: str
    params: StemSeparationParams
    stems: tuple[StemKind, ...]
    model_path: str
    model_checkpoint: ModelCheckpointRef
    cache_dir: str
    cache_quota_bytes: int | None
    config: SeparationEngineConfig
    allow_gpl_external_data: bool
    allow_unstated_verify: bool


def _cleanup_pid_temp_files(cache_dir: Path, pid: int) -> None:
    stems_dir = cache_dir / "stems"
    if not stems_dir.exists():
        return
    pattern = f"*.{pid}.*.tmp"
    for tmp_file in stems_dir.rglob(pattern):
        with contextlib.suppress(OSError):
            tmp_file.unlink(missing_ok=True)


def _separation_child_entrypoint(
    payload: _WorkerTaskPayload,
    conn: Connection,
) -> None:
    """Spawned OS child process executing Track B validation, ONNX inference, and disk caching."""
    pid = os.getpid()
    cache_dir = Path(payload.cache_dir)

    def _on_sigterm(_signum: int, _frame: object) -> None:
        raise _SubprocessCancelledSignal("Separation subprocess received SIGTERM.")

    prev_sigterm: Callable[[int, FrameType | None], object] | int | signal.Handlers | None = None
    sigterm_installed = False
    with contextlib.suppress(ValueError, OSError):
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        sigterm_installed = True

    try:
        conn.send(("started", pid))

        # 1. Enforce Track B compliance & model SHA-256 inside child process boundary
        validate_track_b_model(
            payload.model_checkpoint,
            allow_gpl_external_data=payload.allow_gpl_external_data,
            allow_unstated_verify=payload.allow_unstated_verify,
        )
        if payload.model_checkpoint.sha256 != payload.params.model_sha256:
            raise CacheIntegrityError(
                f"params.model_sha256 ({payload.params.model_sha256}) does not match "
                f"checkpoint.sha256 ({payload.model_checkpoint.sha256})."
            )
        model_path = Path(payload.model_path)
        actual_model_sha = compute_streaming_sha256(model_path)
        if actual_model_sha != payload.model_checkpoint.sha256:
            raise CacheIntegrityError(
                f"Model checkpoint {model_path} SHA-256 mismatch: "
                f"expected {payload.model_checkpoint.sha256}, got {actual_model_sha}."
            )

        # 2. Decode source audio directly inside child process (zero IPC audio copies)
        decoded = decode_audio_file(
            Path(payload.source_path),
            target_sample_rate_hz=payload.params.sample_rate_hz,
        )
        if decoded.source_sha256 != payload.source_audio_sha256:
            raise CacheIntegrityError(
                f"Source audio SHA-256 mismatch for {payload.source_path}: "
                f"expected {payload.source_audio_sha256}, got {decoded.source_sha256}."
            )

        # 3. Load ONNX engine & execute chunked overlap-add inference
        engine = OnnxStemEngine(
            model_path,
            config=payload.config,
            expected_sha256=None,  # Already verified above
            checkpoint=payload.model_checkpoint,
            allow_gpl_external_data=payload.allow_gpl_external_data,
            allow_unstated_verify=payload.allow_unstated_verify,
        )

        def _report_progress(completed: int, total: int) -> None:
            with contextlib.suppress(BrokenPipeError, EOFError, OSError):
                conn.send(("progress", completed, total))

        output = engine.separate_array(
            decoded.audio,
            stems=payload.stems,
            sample_rate_hz=payload.params.sample_rate_hz,
            overlap=payload.params.overlap,
            phase_exact_subtraction=payload.params.phase_exact_subtraction,
            two_stage_dry_vocal=payload.params.two_stage_dry_vocal,
            bleed_gate_enabled=payload.params.bleed_gate_enabled,
            progress_callback=_report_progress,
        )

        # 4. Write all 32-bit float stems atomically as a batch to DiskStemCacheStore
        cache_store = DiskStemCacheStore(
            cache_dir=cache_dir,
            cache_quota_bytes=payload.cache_quota_bytes,
            channels=2,
        )
        stem_keys: dict[StemKind, StemCacheKey] = {
            stem_kind: StemCacheKey(
                source_audio_sha256=payload.source_audio_sha256,
                stem_kind=stem_kind,
                params=payload.params,
            )
            for stem_kind in payload.stems
        }
        batch_items = {stem_keys[sk]: output.stems[sk] for sk in payload.stems}
        written_by_key = cache_store.put_stems(batch_items)
        cache_paths: dict[StemKind, Path] = {
            stem_kind: written_by_key[stem_keys[stem_kind]] for stem_kind in payload.stems
        }

        result = SeparationJobResult(
            job_id=payload.job_id,
            worker_pid=pid,
            stem_keys=stem_keys,
            cache_paths=cache_paths,
            telemetry=output.telemetry,
        )
        conn.send(("done", result))
    except _SubprocessCancelledSignal:
        _cleanup_pid_temp_files(cache_dir, pid)
    except Exception as err:
        _cleanup_pid_temp_files(cache_dir, pid)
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
    "LicenseComplianceError": LicenseComplianceError,
    "CacheIntegrityError": CacheIntegrityError,
    "ContractValidationError": ContractValidationError,
    "AudioProcessingError": AudioProcessingError,
}


def _reconstruct_worker_error(error_type: str, message: str) -> Exception:
    exc_cls = _ERROR_CLASS_MAP.get(error_type, AudioProcessingError)
    return exc_cls(message)


@dataclass
class SeparationJob:
    """Handle for tracking, awaiting, and immediately cancelling a subprocess separation job."""

    job_id: str
    _payload: _WorkerTaskPayload
    _pool: SeparationWorkerPool
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _done_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _running_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _state: JobState = JobState.QUEUED
    _worker_pid: int | None = None
    _completed_passes: int = 0
    _total_passes: int = 0
    _result: SeparationJobResult | None = None
    _error: Exception | None = None
    _cancel_requested: bool = False
    _cancel_grace_seconds: float = DEFAULT_CANCEL_GRACE_SECONDS
    _process: SpawnProcess | None = field(default=None, repr=False)
    _parent_conn: Connection | None = field(default=None, repr=False)
    _watcher_thread: threading.Thread | None = field(default=None, repr=False)

    @property
    def state(self) -> JobState:
        with self._lock:
            return self._state

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            return self._worker_pid

    @property
    def progress(self) -> tuple[int, int]:
        with self._lock:
            return (self._completed_passes, self._total_passes)

    @property
    def is_done(self) -> bool:
        return self._done_event.is_set()

    def wait_until_running(self, timeout: float | None = None) -> bool:
        """Wait until the spawned child subprocess has started (or the job has terminated)."""
        return self._running_event.wait(timeout=timeout) and self.state is JobState.RUNNING

    def cancel(self, *, grace_seconds: float = DEFAULT_CANCEL_GRACE_SECONDS) -> bool:
        """Immediately cancel this job, terminating any active OS subprocess cleanly."""
        return self._pool._cancel_job(self, grace_seconds=grace_seconds)

    def result(self, timeout: float | None = None) -> SeparationJobResult:
        """Block until the separation job completes and return its lightweight cache-key result."""
        if not self._done_event.wait(timeout=timeout):
            raise TimeoutError(f"Separation job {self.job_id!r} did not complete within timeout.")
        with self._lock:
            if self._state is JobState.CANCELLED:
                raise SeparationCancelledError(f"Separation job {self.job_id!r} was cancelled.")
            if self._error is not None:
                raise self._error
            if self._result is None:
                raise AudioProcessingError(
                    f"Separation job {self.job_id!r} finished without a result."
                )
            return self._result


class SeparationWorkerPool:
    """Bounded ``spawn`` OS subprocess pool for cancellable ONNX stem separation."""

    def __init__(
        self,
        *,
        max_workers: int = DEFAULT_POOL_WORKERS,
        teardown_join_seconds: float = DEFAULT_TEARDOWN_JOIN_SECONDS,
    ) -> None:
        _require_positive_int(max_workers, "max_workers")
        if (
            isinstance(teardown_join_seconds, bool)
            or not isinstance(teardown_join_seconds, (int, float))
            or not math.isfinite(teardown_join_seconds)
            or teardown_join_seconds <= 0.0
        ):
            raise ContractValidationError(
                "teardown_join_seconds must be a positive finite float, "
                f"got {teardown_join_seconds!r}."
            )
        self._max_workers = max_workers
        self._teardown_join_seconds = float(teardown_join_seconds)
        self._mp_ctx = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        self._queued: deque[SeparationJob] = deque()
        self._active: dict[str, SeparationJob] = {}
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
        source_audio_sha256: str,
        params: StemSeparationParams,
        stems: Sequence[StemKind],
        model_path: Path | str,
        model_checkpoint: ModelCheckpointRef,
        cache_dir: Path | str,
        cache_quota_bytes: int | None = None,
        config: SeparationEngineConfig | None = None,
        allow_gpl_external_data: bool = False,
        allow_unstated_verify: bool = False,
    ) -> SeparationJob:
        """Enqueue a separation job on a spawned OS subprocess and return its ``SeparationJob``."""
        validate_sha256(source_audio_sha256, field_name="source_audio_sha256")
        if not isinstance(params, StemSeparationParams):
            raise ContractValidationError("params must be a StemSeparationParams instance.")
        validate_overlap(params.overlap)
        if not stems:
            raise ContractValidationError("stems must contain at least one StemKind.")
        validate_track_b_model(
            model_checkpoint,
            allow_gpl_external_data=allow_gpl_external_data,
            allow_unstated_verify=allow_unstated_verify,
        )
        engine_cfg = SeparationEngineConfig() if config is None else config
        deduped_stems = tuple(dict.fromkeys(stems))
        job_id = uuid.uuid4().hex
        payload = _WorkerTaskPayload(
            job_id=job_id,
            source_path=str(Path(source_path)),
            source_audio_sha256=source_audio_sha256,
            params=params,
            stems=deduped_stems,
            model_path=str(Path(model_path)),
            model_checkpoint=model_checkpoint,
            cache_dir=str(Path(cache_dir)),
            cache_quota_bytes=cache_quota_bytes,
            config=engine_cfg,
            allow_gpl_external_data=allow_gpl_external_data,
            allow_unstated_verify=allow_unstated_verify,
        )
        job = SeparationJob(job_id=job_id, _payload=payload, _pool=self)

        with self._lock:
            if self._closed:
                raise AudioProcessingError("SeparationWorkerPool is already shut down.")
            self._queued.append(job)
            self._dispatch_locked()
        return job

    def _dispatch_locked(self) -> None:
        while not self._closed and len(self._active) < self._max_workers and self._queued:
            job = self._queued.popleft()
            with job._lock:
                if job._cancel_requested or job._state is JobState.CANCELLED:
                    continue
                parent_conn, child_conn = self._mp_ctx.Pipe(duplex=False)
                proc = self._mp_ctx.Process(
                    target=_separation_child_entrypoint,
                    args=(job._payload, child_conn),
                    name=f"mashup-sep-{job.job_id[:8]}",
                    daemon=False,
                )
                job._process = proc
                job._parent_conn = parent_conn
                job._state = JobState.RUNNING

            try:
                proc.start()
            except Exception as err:
                with contextlib.suppress(OSError):
                    child_conn.close()
                with contextlib.suppress(OSError):
                    parent_conn.close()
                with job._lock:
                    job._error = AudioProcessingError(
                        f"Failed to spawn separation worker subprocess: {err}"
                    )
                    job._state = JobState.FAILED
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
                name=f"mashup-sep-watch-{job.job_id[:8]}",
                daemon=True,
            )
            with job._lock:
                job._watcher_thread = watcher
            watcher.start()

    def _watch_job(
        self,
        job: SeparationJob,
        proc: SpawnProcess,
        parent_conn: Connection,
    ) -> None:
        final_result: SeparationJobResult | None = None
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
                            job._completed_passes = int(msg[1])
                            job._total_passes = int(msg[2])
                        job._running_event.set()
                    elif kind == "done":
                        final_result = cast("SeparationJobResult", msg[1])
                        break
                    elif kind == "error":
                        final_error = _reconstruct_worker_error(str(msg[1]), str(msg[2]))
                        break
                elif not proc.is_alive():
                    # Drain all remaining buffered messages flushed just before process exit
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
                                    job._completed_passes = int(msg[1])
                                    job._total_passes = int(msg[2])
                                job._running_event.set()
                            elif msg[0] == "done":
                                final_result = cast("SeparationJobResult", msg[1])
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
                proc.join(timeout=self._teardown_join_seconds)
                if proc.is_alive():
                    self._terminate_process(proc, grace_seconds=grace)

            if child_pid is not None and (
                cancelled or final_error is not None or final_result is None
            ):
                _cleanup_pid_temp_files(Path(job._payload.cache_dir), child_pid)

            with job._lock:
                if job._cancel_requested or job._state is JobState.CANCELLED:
                    job._state = JobState.CANCELLED
                elif final_result is not None:
                    job._result = final_result
                    job._state = JobState.SUCCEEDED
                elif final_error is not None:
                    job._error = final_error
                    job._state = JobState.FAILED
                else:
                    exit_code = proc.exitcode
                    if exit_code in (-9, 137):
                        job._error = AudioProcessingError(
                            f"Separation worker subprocess was terminated by the OS "
                            f"(SIGKILL / exitcode={exit_code}), typically due to insufficient "
                            "system RAM for this model. Try closing other memory-intensive apps, "
                            "lowering Overlap to Draft (2x), or selecting a lighter Track-B "
                            "model (such as Kim Vocal 2 or SCNet 4-Stem)."
                        )
                    else:
                        job._error = AudioProcessingError(
                            "Separation worker subprocess exited unexpectedly "
                            f"(exitcode={exit_code})."
                        )
                    job._state = JobState.FAILED

            # Free pool slot and dispatch queued work BEFORE signalling done to callers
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
        with contextlib.suppress(ValueError, OSError):
            if not proc.is_alive():
                proc.join(timeout=0.0)

    def _cancel_job(self, job: SeparationJob, *, grace_seconds: float) -> bool:
        with self._lock:
            # Case 1: Job is still queued and has never spawned a subprocess
            if job in self._queued:
                self._queued.remove(job)
                with job._lock:
                    job._cancel_requested = True
                    job._state = JobState.CANCELLED
                    job._running_event.set()
                    job._done_event.set()
                return True

            with job._lock:
                if job._state in (JobState.SUCCEEDED, JobState.FAILED):
                    return False
                if job._state is JobState.CANCELLED and job._done_event.is_set():
                    return True
                job._cancel_requested = True
                job._cancel_grace_seconds = max(0.05, grace_seconds)
                proc = job._process
                watcher = job._watcher_thread
                child_pid = job._worker_pid

        # Signal immediate termination outside pool lock; watcher thread owns proc.join()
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
            _cleanup_pid_temp_files(Path(job._payload.cache_dir), child_pid)
        return job.state is JobState.CANCELLED

    def shutdown(
        self,
        *,
        cancel_active: bool = True,
        grace_seconds: float = DEFAULT_CANCEL_GRACE_SECONDS,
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
                job._state = JobState.CANCELLED
                job._running_event.set()
                job._done_event.set()

        if cancel_active:
            for job in active_jobs:
                self._cancel_job(job, grace_seconds=grace_seconds)
        else:
            for job in active_jobs:
                job._done_event.wait()


# ---------------------------------------------------------------------------
# 7. SubprocessStemSeparator (Conforming to contracts.StemSeparator Protocol)
# ---------------------------------------------------------------------------


class SubprocessStemSeparator:
    """Process-isolated stem separator implementing ``contracts.StemSeparator``."""

    def __init__(
        self,
        *,
        model_manager: ModelManager,
        cache_store: DiskStemCacheStore,
        pool: SeparationWorkerPool | None = None,
        engine_config: SeparationEngineConfig | None = None,
        use_cache: bool = True,
        max_workers: int = DEFAULT_POOL_WORKERS,
    ) -> None:
        if not isinstance(model_manager, ModelManager):
            raise ContractValidationError("model_manager must be a ModelManager instance.")
        if not isinstance(cache_store, DiskStemCacheStore):
            raise ContractValidationError("cache_store must be a DiskStemCacheStore instance.")
        if cache_store.channels != 2:
            raise ContractValidationError(
                "SubprocessStemSeparator requires a stereo (channels=2) DiskStemCacheStore, "
                f"got channels={cache_store.channels!r}."
            )

        self._model_manager = model_manager
        self._cache_store = cache_store
        self._owns_pool = pool is None
        self._pool = SeparationWorkerPool(max_workers=max_workers) if pool is None else pool
        self._engine_config = SeparationEngineConfig() if engine_config is None else engine_config
        self._use_cache = bool(use_cache)
        self._last_telemetry: SeparationInferenceTelemetry | None = None

    @property
    def model_manager(self) -> ModelManager:
        return self._model_manager

    @property
    def cache_store(self) -> DiskStemCacheStore:
        return self._cache_store

    @property
    def pool(self) -> SeparationWorkerPool:
        return self._pool

    @property
    def last_telemetry(self) -> SeparationInferenceTelemetry | None:
        return self._last_telemetry

    def close(self, *, cancel_active: bool = True) -> None:
        if self._owns_pool:
            self._pool.shutdown(cancel_active=cancel_active)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close(cancel_active=True)

    def _resolve_installed_onnx_for_task(
        self, task: ModelTask
    ) -> tuple[str, str, ModelInferenceProfile | None] | None:
        """Return ``(path, sha256, profile)`` for the first verified ONNX model for ``task``."""
        for entry in self._model_manager.list_models(task=task):
            if not entry.is_onnx_runtime_ready:
                continue
            if not self._model_manager.is_installed(entry.model_id):
                continue
            with contextlib.suppress(CacheIntegrityError, LicenseComplianceError, KeyError):
                verified = self._model_manager.activate_model(entry.model_id)
                return (str(verified.path), verified.sha256, verified.entry.inference_profile)
        return None

    def _resolve_effective_params_and_config(
        self,
        installed: InstalledModel,
        params: StemSeparationParams,
        engine_config: SeparationEngineConfig | None,
    ) -> tuple[StemSeparationParams, SeparationEngineConfig]:
        """Resolve engine config and stamp resolved post-stage ONNX digests into cache params."""
        cfg = self._engine_config if engine_config is None else engine_config
        output_stem_order = (
            installed.entry.output_stems
            if (cfg.output_stem_order is None and installed.entry.output_stems)
            else cfg.output_stem_order
        )
        profile = installed.entry.inference_profile
        n_fft = cfg.n_fft
        hop_length = cfg.hop_length
        segment_frames = cfg.segment_frames
        compensate = cfg.compensate
        model_sample_rate_hz = cfg.model_sample_rate_hz
        stft_window = cfg.stft_window
        stft_normalized = cfg.stft_normalized
        stft_standardize = cfg.stft_standardize
        invert_primary_output = cfg.invert_primary_output
        if profile is not None:
            if n_fft == DEFAULT_STFT_N_FFT and profile.n_fft is not None:
                n_fft = profile.n_fft
            if (
                hop_length == DEFAULT_STFT_HOP_LENGTH
                and profile.hop_length is not None
                and profile.hop_length <= n_fft // 2
            ):
                hop_length = profile.hop_length
            hop_length = min(hop_length, n_fft // 2)
            if segment_frames == DEFAULT_SEGMENT_FRAMES and profile.segment_frames is not None:
                segment_frames = profile.segment_frames
            if abs(compensate - 1.0) < 1e-9 and abs(profile.compensate - 1.0) > 1e-9:
                compensate = profile.compensate
            if model_sample_rate_hz is None and profile.model_sample_rate_hz is not None:
                model_sample_rate_hz = profile.model_sample_rate_hz
            if stft_window == "hann" and profile.stft_window != "hann":
                stft_window = profile.stft_window
            if not stft_normalized and profile.stft_normalized:
                stft_normalized = True
            if not stft_standardize and profile.stft_standardize:
                stft_standardize = True
            if not invert_primary_output and profile.invert_primary_output:
                invert_primary_output = True

        karaoke_path = cfg.karaoke_model_path
        karaoke_n_fft = cfg.karaoke_n_fft
        karaoke_hop_length = cfg.karaoke_hop_length
        karaoke_compensate = cfg.karaoke_compensate
        karaoke_invert = cfg.karaoke_invert_primary_output
        karaoke_sr = cfg.karaoke_model_sample_rate_hz

        dereverb_path = cfg.dereverb_model_path
        dereverb_n_fft = cfg.dereverb_n_fft
        dereverb_hop_length = cfg.dereverb_hop_length
        dereverb_compensate = cfg.dereverb_compensate
        dereverb_invert = cfg.dereverb_invert_primary_output
        dereverb_sr = cfg.dereverb_model_sample_rate_hz
        effective_params = params

        if params.two_stage_dry_vocal:
            karaoke_sha: str | None = None
            dereverb_sha: str | None = None

            if karaoke_path is None:
                resolved_kara = self._resolve_installed_onnx_for_task(
                    ModelTask.KARAOKE_LEAD_BACKING
                )
                if resolved_kara is not None:
                    karaoke_path, karaoke_sha, kara_prof = resolved_kara
                    if kara_prof is not None:
                        if karaoke_n_fft is None:
                            karaoke_n_fft = kara_prof.n_fft
                        if karaoke_hop_length is None:
                            karaoke_hop_length = kara_prof.hop_length
                        if abs(karaoke_compensate - 1.0) < 1e-9:
                            karaoke_compensate = kara_prof.compensate
                        if not karaoke_invert:
                            karaoke_invert = kara_prof.invert_primary_output
                        if karaoke_sr is None:
                            karaoke_sr = kara_prof.model_sample_rate_hz
            else:
                validate_track_b_model_path(karaoke_path)
                karaoke_sha = compute_streaming_sha256(Path(karaoke_path))

            effective_karaoke_n_fft = (
                karaoke_n_fft if karaoke_n_fft is not None else DEFAULT_STFT_N_FFT
            )
            if karaoke_hop_length is not None:
                karaoke_hop_length = min(karaoke_hop_length, effective_karaoke_n_fft // 2)
            elif effective_karaoke_n_fft // 2 < DEFAULT_STFT_HOP_LENGTH:
                karaoke_hop_length = effective_karaoke_n_fft // 2

            if dereverb_path is None:
                resolved_derev = self._resolve_installed_onnx_for_task(ModelTask.DEREVERB)
                if resolved_derev is not None:
                    dereverb_path, dereverb_sha, derev_prof = resolved_derev
                    if derev_prof is not None:
                        if dereverb_n_fft is None:
                            dereverb_n_fft = derev_prof.n_fft
                        if dereverb_hop_length is None:
                            dereverb_hop_length = derev_prof.hop_length
                        if abs(dereverb_compensate - 1.0) < 1e-9:
                            dereverb_compensate = derev_prof.compensate
                        if not dereverb_invert:
                            dereverb_invert = derev_prof.invert_primary_output
                        if dereverb_sr is None:
                            dereverb_sr = derev_prof.model_sample_rate_hz
            else:
                validate_track_b_model_path(dereverb_path)
                dereverb_sha = compute_streaming_sha256(Path(dereverb_path))

            effective_dereverb_n_fft = (
                dereverb_n_fft if dereverb_n_fft is not None else DEFAULT_STFT_N_FFT
            )
            if dereverb_hop_length is not None:
                dereverb_hop_length = min(dereverb_hop_length, effective_dereverb_n_fft // 2)
            elif effective_dereverb_n_fft // 2 < DEFAULT_STFT_HOP_LENGTH:
                dereverb_hop_length = effective_dereverb_n_fft // 2

            extra_map = dict(params.extra_options)
            extra_map["karaoke_stage"] = f"onnx:{karaoke_sha}" if karaoke_sha is not None else "dsp"
            extra_map["dereverb_stage"] = (
                f"onnx:{dereverb_sha}" if dereverb_sha is not None else "dsp"
            )
            sorted_extra = tuple(sorted(extra_map.items()))
            if sorted_extra != params.extra_options:
                effective_params = StemSeparationParams(
                    model_id=params.model_id,
                    model_sha256=params.model_sha256,
                    sample_rate_hz=params.sample_rate_hz,
                    overlap=params.overlap,
                    two_stage_dry_vocal=params.two_stage_dry_vocal,
                    phase_exact_subtraction=params.phase_exact_subtraction,
                    bleed_gate_enabled=params.bleed_gate_enabled,
                    extra_options=sorted_extra,
                )

        cfg = SeparationEngineConfig(
            segment_frames=segment_frames,
            chunk_frames=cfg.chunk_frames,
            crossfade_frames=cfg.crossfade_frames,
            input_domain=cfg.input_domain,
            n_fft=n_fft,
            hop_length=hop_length,
            preferred_providers=cfg.preferred_providers,
            prefer_gpu=cfg.prefer_gpu,
            allow_cpu_fallback=cfg.allow_cpu_fallback,
            platform_name=cfg.platform_name,
            available_providers=cfg.available_providers,
            output_stem_order=output_stem_order,
            compensate=compensate,
            model_sample_rate_hz=model_sample_rate_hz,
            stft_window=stft_window,
            stft_normalized=stft_normalized,
            stft_standardize=stft_standardize,
            invert_primary_output=invert_primary_output,
            karaoke_model_path=karaoke_path,
            karaoke_n_fft=karaoke_n_fft,
            karaoke_hop_length=karaoke_hop_length,
            karaoke_compensate=karaoke_compensate,
            karaoke_invert_primary_output=karaoke_invert,
            karaoke_model_sample_rate_hz=karaoke_sr,
            dereverb_model_path=dereverb_path,
            dereverb_n_fft=dereverb_n_fft,
            dereverb_hop_length=dereverb_hop_length,
            dereverb_compensate=dereverb_compensate,
            dereverb_invert_primary_output=dereverb_invert,
            dereverb_model_sample_rate_hz=dereverb_sr,
        )

        return effective_params, cfg

    @staticmethod
    def _build_cache_hit_telemetry(
        *,
        params: StemSeparationParams,
        engine_config: SeparationEngineConfig,
    ) -> SeparationInferenceTelemetry:
        return SeparationInferenceTelemetry(
            forward_passes=0,
            chunk_count=0,
            overlap=params.overlap,
            segment_frames=engine_config.segment_frames,
            hop_frames=max(1, engine_config.segment_frames // params.overlap),
            input_domain=engine_config.input_domain,
            session_telemetry=SeparationSessionTelemetry(
                requested_providers=(),
                active_providers=("DiskCacheHit",),
                fell_back_to_cpu=False,
                fallback_reason=None,
                directml_configured=False,
                enable_mem_pattern=True,
                execution_mode="CACHE",
            ),
            two_stage_dry_vocal=params.two_stage_dry_vocal,
            bleed_gate_enabled=params.bleed_gate_enabled,
        )

    def _make_cached_job(
        self,
        *,
        source_path: Path,
        source_audio_sha256: str,
        params: StemSeparationParams,
        stems: tuple[StemKind, ...],
        installed: InstalledModel,
        cached_keys: Mapping[StemKind, StemCacheKey],
        engine_config: SeparationEngineConfig,
    ) -> SeparationJob:
        job_id = uuid.uuid4().hex
        payload = _WorkerTaskPayload(
            job_id=job_id,
            source_path=str(source_path),
            source_audio_sha256=source_audio_sha256,
            params=params,
            stems=stems,
            model_path=str(installed.path),
            model_checkpoint=installed.checkpoint,
            cache_dir=str(self._cache_store.cache_dir),
            cache_quota_bytes=self._cache_store.cache_quota_bytes,
            config=engine_config,
            allow_gpl_external_data=self._model_manager.allow_gpl_external_data,
            allow_unstated_verify=self._model_manager.allow_unstated_verify,
        )
        telemetry = self._build_cache_hit_telemetry(params=params, engine_config=engine_config)
        cache_paths = {
            stem: self._cache_store.resolve_path(key) for stem, key in cached_keys.items()
        }
        result = SeparationJobResult(
            job_id=job_id,
            worker_pid=0,
            stem_keys=dict(cached_keys),
            cache_paths=cache_paths,
            telemetry=telemetry,
        )
        job = SeparationJob(job_id=job_id, _payload=payload, _pool=self._pool)
        job._state = JobState.SUCCEEDED
        job._worker_pid = 0
        job._completed_passes = 1
        job._total_passes = 1
        job._result = result
        job._running_event.set()
        job._done_event.set()
        self._last_telemetry = telemetry
        return job

    def _submit_with_installed(
        self,
        installed: InstalledModel,
        *,
        source_path: Path,
        source_audio_sha256: str,
        params: StemSeparationParams,
        stems: tuple[StemKind, ...],
        engine_config: SeparationEngineConfig | None = None,
    ) -> SeparationJob:
        effective_params, cfg = self._resolve_effective_params_and_config(
            installed, params, engine_config
        )
        return self._pool.submit(
            source_path=source_path,
            source_audio_sha256=source_audio_sha256,
            params=effective_params,
            stems=stems,
            model_path=installed.path,
            model_checkpoint=installed.checkpoint,
            cache_dir=self._cache_store.cache_dir,
            cache_quota_bytes=self._cache_store.cache_quota_bytes,
            config=cfg,
            allow_gpl_external_data=self._model_manager.allow_gpl_external_data,
            allow_unstated_verify=self._model_manager.allow_unstated_verify,
        )

    def submit_separation(
        self,
        source_path: Path,
        source_audio_sha256: str,
        params: StemSeparationParams,
        stems: Sequence[StemKind],
        *,
        engine_config: SeparationEngineConfig | None = None,
    ) -> SeparationJob:
        """Validate model compliance/integrity and submit an asynchronous subprocess job.

        When ``use_cache=True`` and every requested stem is already cached in
        ``DiskStemCacheStore``, returns an immediately completed ``SeparationJob``
        without spawning a redundant ONNX subprocess.
        """
        validate_sha256(source_audio_sha256, field_name="source_audio_sha256")
        if not isinstance(params, StemSeparationParams):
            raise ContractValidationError("params must be a StemSeparationParams instance.")
        validate_overlap(params.overlap)
        if not stems:
            raise ContractValidationError("stems must contain at least one StemKind.")

        installed = self._model_manager.activate_model(params.model_id)
        if installed.sha256 != params.model_sha256:
            raise CacheIntegrityError(
                f"params.model_sha256 ({params.model_sha256}) does not match installed "
                f"checkpoint {installed.model_id!r} digest ({installed.sha256})."
            )
        deduped_stems = tuple(dict.fromkeys(stems))
        effective_params, resolved_cfg = self._resolve_effective_params_and_config(
            installed, params, engine_config
        )
        if self._use_cache:
            cached_keys = {
                stem: StemCacheKey(
                    source_audio_sha256=source_audio_sha256,
                    stem_kind=stem,
                    params=effective_params,
                )
                for stem in deduped_stems
            }
            if all(self._cache_store.contains(key) for key in cached_keys.values()):
                return self._make_cached_job(
                    source_path=source_path,
                    source_audio_sha256=source_audio_sha256,
                    params=effective_params,
                    stems=deduped_stems,
                    installed=installed,
                    cached_keys=cached_keys,
                    engine_config=resolved_cfg,
                )
        return self._pool.submit(
            source_path=source_path,
            source_audio_sha256=source_audio_sha256,
            params=effective_params,
            stems=deduped_stems,
            model_path=installed.path,
            model_checkpoint=installed.checkpoint,
            cache_dir=self._cache_store.cache_dir,
            cache_quota_bytes=self._cache_store.cache_quota_bytes,
            config=resolved_cfg,
            allow_gpl_external_data=self._model_manager.allow_gpl_external_data,
            allow_unstated_verify=self._model_manager.allow_unstated_verify,
        )

    def separate(
        self,
        source_path: Path,
        source_audio_sha256: str,
        params: StemSeparationParams,
        stems: Sequence[StemKind],
    ) -> Mapping[StemKind, StemCacheKey]:
        """Separate stems in an isolated OS subprocess and return content-addressed cache keys."""
        validate_sha256(source_audio_sha256, field_name="source_audio_sha256")
        if not isinstance(params, StemSeparationParams):
            raise ContractValidationError("params must be a StemSeparationParams instance.")
        validate_overlap(params.overlap)
        if not stems:
            raise ContractValidationError("stems must contain at least one StemKind.")

        requested = tuple(dict.fromkeys(stems))
        # Always enforce Track B & installed checkpoint verification even on cache hit
        installed = self._model_manager.activate_model(params.model_id)
        if installed.sha256 != params.model_sha256:
            raise CacheIntegrityError(
                f"params.model_sha256 ({params.model_sha256}) does not match installed "
                f"checkpoint {installed.model_id!r} digest ({installed.sha256})."
            )

        effective_params, resolved_cfg = self._resolve_effective_params_and_config(
            installed, params, None
        )
        if self._use_cache:
            cached_keys = {
                stem: StemCacheKey(
                    source_audio_sha256=source_audio_sha256,
                    stem_kind=stem,
                    params=effective_params,
                )
                for stem in requested
            }
            if all(self._cache_store.contains(key) for key in cached_keys.values()):
                self._last_telemetry = self._build_cache_hit_telemetry(
                    params=effective_params,
                    engine_config=resolved_cfg,
                )
                return cached_keys

        job = self._pool.submit(
            source_path=source_path,
            source_audio_sha256=source_audio_sha256,
            params=effective_params,
            stems=requested,
            model_path=installed.path,
            model_checkpoint=installed.checkpoint,
            cache_dir=self._cache_store.cache_dir,
            cache_quota_bytes=self._cache_store.cache_quota_bytes,
            config=resolved_cfg,
            allow_gpl_external_data=self._model_manager.allow_gpl_external_data,
            allow_unstated_verify=self._model_manager.allow_unstated_verify,
        )
        job_result = job.result()
        self._last_telemetry = job_result.telemetry
        return job_result.stem_keys


__all__ = [
    "DEFAULT_CANCEL_GRACE_SECONDS",
    "DEFAULT_CHUNK_FRAMES",
    "DEFAULT_CROSSFADE_FRAMES",
    "DEFAULT_POOL_WORKERS",
    "DEFAULT_SEGMENT_FRAMES",
    "DEFAULT_STFT_HOP_LENGTH",
    "DEFAULT_STFT_N_FFT",
    "DEFAULT_TEARDOWN_JOIN_SECONDS",
    "MAX_OVERLAP",
    "MIN_OVERLAP",
    "AudioChunk",
    "DiskStemCacheStore",
    "JobState",
    "ModelInputDomain",
    "OnnxSeparationSession",
    "OnnxStemEngine",
    "OverlapMode",
    "SeparationCancelledError",
    "SeparationEngineConfig",
    "SeparationInferenceTelemetry",
    "SeparationJob",
    "SeparationJobResult",
    "SeparationOutput",
    "SeparationSessionTelemetry",
    "SeparationWorkerPool",
    "SubprocessStemSeparator",
    "compute_sliding_window_starts",
    "create_separation_onnx_session",
    "is_corrupted_onnx_error",
    "numpy_istft",
    "numpy_stft",
    "onnx_tensor_to_stft",
    "raised_cosine_crossfade_weights",
    "select_separation_onnx_providers",
    "split_overlapping_chunks",
    "stft_to_onnx_tensor",
    "stitch_crossfaded_chunks",
    "validate_overlap",
]
