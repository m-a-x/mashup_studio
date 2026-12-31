"""Real-time multi-stem audio mixing engine and zero-copy numpy.memmap feeder.

Bridges the frozen :mod:`mashup_studio.contracts` data model and the compiled C++17
nanobind + PortAudio extension (:mod:`mashup_studio._rt_audio`):

- Reads cached 32-bit float stem files via zero-copy ``numpy.memmap`` on a background
  feeder thread so the C++ PortAudio hardware callback never performs disk I/O, Python
  calls, heap allocations, or locks.
- Streams tempo/pitch edits immediately through Signalsmith ``presetCheaper`` (100 ms
  blocks, 40 ms intervals, ``splitComputation=True``) while asynchronously rendering
  sample-exact ``presetDefault`` + ``outputSeek`` offline buffers and atomically swapping
  each lane's lock-free C++ ring buffer pointer on completion.
- Exposes per-lane C++ biquad DSP (automatic 100 Hz vocal high-pass filter, 3-band
  full-kill LR4 DJ isolators at 246 Hz / 2.5 kHz, dynamic Vocal Pocket Carve EQ keyed to
  vocal presence across 250-400 Hz and 1-3 kHz) and master Mono Club Check.
"""

from __future__ import annotations

import bisect
import concurrent.futures
import contextlib
import hashlib
import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self

import numpy as np

from mashup_studio import _dsp_stretch, _rt_audio
from mashup_studio.contracts import (
    DEFAULT_SAMPLE_RATE_HZ,
    DEFAULT_VOCAL_HPF_HZ,
    MAX_GAIN_DB,
    MIN_GAIN_DB,
    SUPPORTED_PROJECT_SAMPLE_RATES,
    AudioProcessingError,
    CacheIntegrityError,
    ContractValidationError,
    IsolatorSettings,
    PitchShiftSpec,
    StemClip,
    StemKind,
    StretchQualityMode,
    WarpAnchor,
)
from mashup_studio.stretch import SignalsmithStretcher

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

DEFAULT_RING_BUFFER_FRAMES: Final[int] = 4_096
DEFAULT_SMOOTHING_MS: Final[float] = 7.5
DEFAULT_FEEDER_CHUNK_FRAMES: Final[int] = 512
DEFAULT_FEEDER_POLL_INTERVAL_S: Final[float] = 0.002
DEFAULT_MAX_LANES: Final[int] = 32
DEFAULT_OFFLINE_WORKERS: Final[int] = 2

VOCAL_STEM_KINDS: Final[frozenset[StemKind]] = frozenset(
    {StemKind.VOCALS, StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS}
)
VOCAL_SIDECHAIN_KINDS: Final[frozenset[StemKind]] = frozenset(
    {StemKind.VOCALS, StemKind.LEAD_VOCALS}
)


# ---------------------------------------------------------------------------
# Public Immutable Snapshots & Telemetry Payloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Descriptor for an enumerated PortAudio audio device."""

    index: int
    name: str
    host_api_index: int
    host_api_name: str
    host_api_type_id: int
    low_latency_priority: int
    max_input_channels: int
    max_output_channels: int
    default_low_output_latency: float
    default_high_output_latency: float
    default_sample_rate: float
    is_default_output: bool


@dataclass(frozen=True, slots=True)
class LaneStatus:
    """Immutable inspection snapshot for a single active mixer lane."""

    lane_id: str
    slot_index: int
    stem_kind: StemKind
    stretch_mode: StretchQualityMode
    render_revision: int
    active_render_revision: int
    swap_count: int
    ring_available_frames: int
    high_pass_enabled: bool
    high_pass_hz: float
    vocal_pocket_carve_db: float
    is_vocal_sidechain: bool
    muted: bool
    solo: bool
    gain_db: float
    faulted: bool = False
    fault_error: str | None = None
    offline_render_error: str | None = None
    source_in_frame: int = 0
    source_out_frame: int = 0
    time_map: tuple[WarpAnchor, ...] = ()
    pitch_shift: PitchShiftSpec = field(default_factory=PitchShiftSpec)


@dataclass(frozen=True, slots=True)
class MixerTelemetry:
    """Immutable real-time mixer telemetry snapshot read atomically from C++."""

    playhead_frame: int
    callback_count: int
    underrun_count: int
    xrun_count: int
    ftz_daz_active: bool
    vocal_presence: float
    ring_swap_count: int
    completed_ring_swaps: int
    snapshot_swap_count: int
    reclaimed_count: int
    smooth_samples: int
    active_lanes: int
    offline_render_error_count: int = 0


# ---------------------------------------------------------------------------
# Zero-Copy numpy.memmap Stem Storage Helpers
# ---------------------------------------------------------------------------


def _validate_audio_array(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asanyarray(audio)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(f"Expected floating-point audio array, got dtype {arr.dtype!r}.")
    if arr.ndim == 1:
        pass
    elif arr.ndim == 2:
        if arr.shape[1] not in (1, 2):
            raise AudioProcessingError(
                f"Mixer lanes support mono or stereo audio (1 or 2 channels), got {arr.shape[1]}."
            )
    else:
        raise AudioProcessingError(
            f"Expected 1D (frames,) or 2D (frames, channels) audio array, got {arr.ndim}D."
        )
    if isinstance(arr, np.memmap) and arr.dtype == np.float32 and arr.flags.c_contiguous:
        return arr
    with np.errstate(over="ignore"):
        return np.ascontiguousarray(arr, dtype=np.float32)


def _to_stereo_f32(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = _validate_audio_array(audio)
    if arr.ndim == 1:
        stereo = np.empty((arr.shape[0], 2), dtype=np.float32)
        stereo[:, 0] = arr
        stereo[:, 1] = arr
        return stereo
    if arr.shape[1] == 1:
        stereo = np.empty((arr.shape[0], 2), dtype=np.float32)
        stereo[:, 0] = arr[:, 0]
        stereo[:, 1] = arr[:, 0]
        return stereo
    if isinstance(arr, np.memmap) and arr.dtype == np.float32 and arr.flags.c_contiguous:
        return arr
    with np.errstate(over="ignore"):
        return np.ascontiguousarray(arr, dtype=np.float32)


_CACHE_NONCE_LOCK = threading.Lock()
_CACHE_NONCE_COUNTER = 0


def _is_finite_chunked(
    audio: NDArray[np.float32],
    *,
    chunk_frames: int = 262_144,
) -> bool:
    """Verify all samples are finite using bounded-memory slices (safe for large memmaps)."""
    total_frames = int(audio.shape[0])
    for pos in range(0, total_frames, chunk_frames):
        if not bool(np.all(np.isfinite(audio[pos : pos + chunk_frames]))):
            return False
    return True


def _next_cache_nonce() -> int:
    global _CACHE_NONCE_COUNTER
    with _CACHE_NONCE_LOCK:
        _CACHE_NONCE_COUNTER += 1
        return _CACHE_NONCE_COUNTER


def write_stem_memmap(
    path: Path,
    audio: NDArray[np.float32],
    *,
    ensure_stereo: bool = True,
) -> Path:
    """Atomically write a raw 32-bit float stem file suitable for zero-copy numpy.memmap."""
    if not isinstance(path, Path) or not str(path).strip():
        raise ContractValidationError("path must be a non-empty Path.")
    prepared = _to_stereo_f32(audio) if ensure_stereo else _validate_audio_array(audio)
    if prepared.shape[0] <= 0:
        raise AudioProcessingError("Cannot write an empty audio buffer to a memmap stem file.")
    if not np.all(np.isfinite(prepared)):
        raise AudioProcessingError("Audio buffer contains NaN or Inf samples.")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{_next_cache_nonce()}.tmp"
    )
    try:
        with tmp_path.open("wb") as fh:
            fh.write(memoryview(prepared).cast("B"))
        os.replace(tmp_path, path)
    except OSError as err:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise AudioProcessingError(f"Failed to write stem memmap {path}: {err}") from err
    return path


def open_stem_memmap(
    path: Path, *, channels: int = 2
) -> np.memmap[tuple[int, ...], np.dtype[np.float32]]:
    """Open a cached raw float32 stem file via zero-copy read-only numpy.memmap."""
    if not isinstance(path, Path) or not str(path).strip():
        raise ContractValidationError("path must be a non-empty Path.")
    if isinstance(channels, bool) or channels not in (1, 2):
        raise ContractValidationError(f"channels must be 1 or 2, got {channels!r}.")
    if not path.is_file():
        raise CacheIntegrityError(f"Stem memmap file does not exist: {path}")

    byte_size = path.stat().st_size
    frame_bytes = channels * 4
    if byte_size <= 0 or (byte_size % frame_bytes) != 0:
        raise CacheIntegrityError(
            f"Corrupted stem memmap {path}: size {byte_size} bytes is not a positive "
            f"multiple of {frame_bytes} bytes ({channels} float32 channels)."
        )

    frames = byte_size // frame_bytes
    shape: tuple[int, ...] = (frames,) if channels == 1 else (frames, channels)
    try:
        return np.memmap(path, dtype=np.float32, mode="r", shape=shape)
    except OSError as err:
        raise CacheIntegrityError(f"Failed to memory-map stem file {path}: {err}") from err


def list_audio_devices() -> tuple[AudioDeviceInfo, ...]:
    """Return available PortAudio devices sorted by low-latency host API preference."""
    raw_devices = _rt_audio.list_audio_devices()
    devices = [
        AudioDeviceInfo(
            index=d["index"],
            name=d["name"],
            host_api_index=d["host_api_index"],
            host_api_name=d["host_api_name"],
            host_api_type_id=d["host_api_type_id"],
            low_latency_priority=d["low_latency_priority"],
            max_input_channels=d["max_input_channels"],
            max_output_channels=d["max_output_channels"],
            default_low_output_latency=d["default_low_output_latency"],
            default_high_output_latency=d["default_high_output_latency"],
            default_sample_rate=d["default_sample_rate"],
            is_default_output=d["is_default_output"],
        )
        for d in raw_devices
    ]
    devices.sort(key=lambda item: (-item.low_latency_priority, item.index))
    return tuple(devices)


# ---------------------------------------------------------------------------
# Piecewise-Linear Time-Map Evaluator & Live Preview Stretcher (presetCheaper)
# ---------------------------------------------------------------------------


def _llround(value: float) -> int:
    """Round half away from zero to match C++ std::llround in _dsp_stretch."""
    if value >= 0.0:
        return math.floor(value + 0.5)
    return -math.floor(-value + 0.5)


class _TimeMapEvaluator:
    """Double-precision monotonic piecewise-linear warp evaluator matching _dsp_stretch."""

    __slots__ = (
        "_src_points",
        "_tgt_points",
        "is_identity",
        "leading_silence_frames",
        "source_frames",
        "source_origin",
        "stretched_output_frames",
        "total_output_frames",
    )

    def __init__(self, source_frames: int, time_map: Sequence[WarpAnchor]) -> None:
        if source_frames <= 0:
            raise AudioProcessingError(f"source_frames must be > 0, got {source_frames}.")
        self.source_frames = source_frames

        if not time_map:
            self.leading_silence_frames = 0
            self.source_origin = 0
            self.stretched_output_frames = source_frames
            self.total_output_frames = source_frames
            self._src_points: tuple[int, ...] = (0, source_frames)
            self._tgt_points: tuple[int, ...] = (0, source_frames)
            self.is_identity = True
            return

        anchors: list[tuple[int, int]] = []
        prev_s = -1
        prev_t = -1
        for idx, anchor in enumerate(time_map):
            if not isinstance(anchor, WarpAnchor):
                raise AudioProcessingError(
                    f"time_map[{idx}] must be a WarpAnchor, got {type(anchor).__name__}."
                )
            s = anchor.source_frame
            t = anchor.target_frame
            if s > source_frames:
                raise AudioProcessingError(
                    f"time_map[{idx}].source_frame ({s}) exceeds clip length ({source_frames})."
                )
            if s <= prev_s or t <= prev_t:
                raise AudioProcessingError("time_map anchors must be strictly increasing.")
            anchors.append((s, t))
            prev_s = s
            prev_t = t

        if anchors[0][0] > 0 and anchors[0][1] > 0:
            anchors.insert(0, (0, 0))

        leading_silence = anchors[0][1] if anchors[0][0] == 0 else 0

        if anchors[-1][0] < source_frames:
            if len(anchors) >= 2:
                ds = anchors[-1][0] - anchors[-2][0]
                dt = anchors[-1][1] - anchors[-2][1]
                tail_rate = ds / dt
            else:
                tail_rate = 1.0
            rem_src = source_frames - anchors[-1][0]
            rem_tgt = max(1, _llround(rem_src / tail_rate))
            anchors.append((source_frames, anchors[-1][1] + rem_tgt))

        total_out = anchors[-1][1]
        stretched_out = total_out - leading_silence
        if stretched_out > 0 and len(anchors) < 2:
            raise AudioProcessingError(
                "time_map must define a positive span between at least two anchors."
            )

        self.leading_silence_frames = leading_silence
        self.source_origin = anchors[0][0]
        self.total_output_frames = total_out
        self.stretched_output_frames = stretched_out
        self._src_points = tuple(s for s, _ in anchors)
        self._tgt_points = tuple(t - leading_silence for _, t in anchors)
        self.is_identity = (
            leading_silence == 0
            and self.source_origin == 0
            and total_out == source_frames
            and all(s == t for s, t in anchors)
        )

    def source_at_target(self, t: float) -> float:
        n = len(self._tgt_points)
        if n < 2:
            return float(self.source_origin) + t
        if t > float(self._tgt_points[-1]):
            s_a = self._src_points[n - 2]
            s_b = self._src_points[n - 1]
            t_a = self._tgt_points[n - 2]
            t_b = self._tgt_points[n - 1]
            rate = min(float(s_b - s_a) / float(t_b - t_a), 64.0)
            return float(s_b) + (t - float(t_b)) * rate
        if t <= float(self._tgt_points[0]):
            seg = 0
        elif t >= float(self._tgt_points[-1]):
            seg = n - 2
        else:
            idx = bisect.bisect_right(self._tgt_points, t) - 1
            seg = max(0, min(n - 2, idx))
        s_a = self._src_points[seg]
        s_b = self._src_points[seg + 1]
        t_a = self._tgt_points[seg]
        t_b = self._tgt_points[seg + 1]
        return float(s_a) + (t - float(t_a)) * (float(s_b - s_a) / float(t_b - t_a))


def _slice_stereo_padded(
    audio: NDArray[np.float32],
    clip_start: int,
    clip_end: int,
    abs_start: int,
    length: int,
) -> NDArray[np.float32]:
    """Slice a zero-padded stereo float32 window from a (possibly memmap) 1D or 2D array."""
    out = np.zeros((length, 2), dtype=np.float32)
    if length <= 0:
        return out
    req_start = abs_start
    req_end = abs_start + length
    lo = max(clip_start, req_start)
    hi = min(clip_end, req_end)
    if lo >= hi:
        return out
    dst_lo = lo - req_start
    dst_hi = dst_lo + (hi - lo)
    view = audio[lo:hi]
    if view.ndim == 1:
        out[dst_lo:dst_hi, 0] = view
        out[dst_lo:dst_hi, 1] = view
    elif view.shape[1] == 1:
        out[dst_lo:dst_hi, 0] = view[:, 0]
        out[dst_lo:dst_hi, 1] = view[:, 0]
    else:
        out[dst_lo:dst_hi, :] = view
    return out


class LivePreviewStream:
    """Real-time feeder-side preview stretcher using Signalsmith presetCheaper.

    Configured with 100 ms blocks, 40 ms intervals, and ``splitComputation=True`` per
    ``docs/SPEC.md``, reading bounded slices from ``numpy.memmap`` without loading whole
    tracks into memory.
    """

    def __init__(
        self,
        source_audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        source_in_frame: int,
        source_out_frame: int,
        timeline_offset_frames: int,
        time_map: Sequence[WarpAnchor],
        pitch_shift: PitchShiftSpec,
        seed: int = 0,
    ) -> None:
        self._audio = source_audio
        self._sample_rate_hz = sample_rate_hz
        self._source_in = source_in_frame
        self._source_out = source_out_frame
        self._timeline_offset = timeline_offset_frames
        self._tmap = _TimeMapEvaluator(source_out_frame - source_in_frame, time_map)
        self._pitch_shift = pitch_shift

        try:
            self._stretcher = _dsp_stretch.SignalsmithStretch(seed=seed)
            self._stretcher.preset_cheaper(2, float(sample_rate_hz), split_computation=True)

            norm_tonality = pitch_shift.tonality_limit_hz / float(sample_rate_hz)
            self._stretcher.set_transpose_semitones(pitch_shift.net_semitones, norm_tonality)
            self._stretcher.set_formant_semitones(0.0, pitch_shift.formant_preserve)
            norm_formant_base = (
                pitch_shift.formant_base_hz / float(sample_rate_hz)
                if pitch_shift.formant_base_hz > 0.0
                else 0.0
            )
            self._stretcher.set_formant_base(norm_formant_base)
        except (ValueError, RuntimeError) as err:
            raise AudioProcessingError(
                f"Failed to initialize live preview stretcher: {err}"
            ) from err

        self._input_latency = self._stretcher.input_latency
        self._output_latency = self._stretcher.output_latency
        self._stream_cursor_timeline: int | None = None
        self._in_cursor_rel: int = 0

    @property
    def block_samples(self) -> int:
        return self._stretcher.block_samples

    @property
    def interval_samples(self) -> int:
        return self._stretcher.interval_samples

    @property
    def split_computation(self) -> bool:
        return self._stretcher.split_computation

    @property
    def total_output_frames(self) -> int:
        return self._tmap.total_output_frames

    def set_timeline_offset(self, timeline_offset_frames: int) -> None:
        """Update the clip's timeline start frame and invalidate the stream cursor."""
        self._timeline_offset = max(0, int(timeline_offset_frames))
        self._stream_cursor_timeline = None

    def seek(self, timeline_frame: int) -> None:
        """Align the live preview stretcher to an exact timeline frame via outputSeek."""
        active_start = self._timeline_offset + self._tmap.leading_silence_frames
        rel_out = timeline_frame - active_start
        if rel_out < 0:
            # Seeking before clip's stretched audio begins: prime at sample 0 of clip
            rel_out = 0
            s0 = self._tmap.source_at_target(0.0)
            s_lat = self._tmap.source_at_target(float(self._output_latency))
        else:
            s0 = self._tmap.source_at_target(float(rel_out))
            s_lat = self._tmap.source_at_target(float(rel_out + self._output_latency))

        init_rate = (s_lat - s0) / float(self._output_latency) if self._output_latency > 0 else 1.0
        if not math.isfinite(init_rate) or init_rate <= 0.0:
            init_rate = 1.0
        clamped_rate = min(init_rate, 64.0)
        try:
            seek_len = self._stretcher.output_seek_length(clamped_rate)

            s0_int = _llround(s0)
            pre_roll = _slice_stereo_padded(
                self._audio,
                self._source_in,
                self._source_out,
                self._source_in + s0_int,
                seek_len,
            )
            self._stretcher.output_seek(pre_roll)
        except (ValueError, RuntimeError) as err:
            self._stream_cursor_timeline = None
            raise AudioProcessingError(
                f"Live preview seek failed at timeline frame {timeline_frame}: {err}"
            ) from err
        self._in_cursor_rel = s0_int + seek_len
        self._stream_cursor_timeline = active_start + rel_out

    def read_frames(self, timeline_frame: int, num_frames: int) -> NDArray[np.float32]:
        """Produce stereo float32 live-preview frames for [timeline_frame, +num_frames)."""
        out = np.zeros((num_frames, 2), dtype=np.float32)
        if num_frames <= 0:
            return out

        active_start = self._timeline_offset + self._tmap.leading_silence_frames
        active_end = active_start + self._tmap.stretched_output_frames

        req_start = timeline_frame
        req_end = timeline_frame + num_frames
        lo = max(active_start, req_start)
        hi = min(active_end, req_end)
        if lo >= hi:
            return out

        if self._stream_cursor_timeline != lo:
            self.seek(lo)

        block_out_total = hi - lo
        dst_lo = lo - req_start
        interval = max(1, self._stretcher.interval_samples)
        done = 0
        while done < block_out_total:
            chunk_out = min(interval, block_out_total - done)
            cur_hi = lo + done + chunk_out
            rel_out_next = cur_hi - active_start
            target_src_rel = self._tmap.source_at_target(float(rel_out_next + self._output_latency))
            in_target_rel = _llround(target_src_rel) + self._input_latency
            block_in = max(0, in_target_rel - self._in_cursor_rel)

            try:
                in_chunk = _slice_stereo_padded(
                    self._audio,
                    self._source_in,
                    self._source_out,
                    self._source_in + self._in_cursor_rel,
                    block_in,
                )
                rendered = self._stretcher.process(in_chunk, chunk_out)
            except (ValueError, RuntimeError) as err:
                self._stream_cursor_timeline = None
                raise AudioProcessingError(
                    f"Live preview stretch failed at timeline frame {lo + done}: {err}"
                ) from err
            self._in_cursor_rel += block_in
            self._stream_cursor_timeline = cur_hi

            out[dst_lo + done : dst_lo + done + chunk_out, :] = rendered
            done += chunk_out
        return out


# ---------------------------------------------------------------------------
# Internal Lane Management State
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PendingOfflineSwap:
    revision: int
    audio: NDArray[np.float32]
    memmap_path: Path | None
    owned_cache_file: bool = False
    owned_mmap_handle: bool = False


@dataclass(slots=True)
class _ManagedLane:
    lane_id: str
    slot_index: int
    stem_kind: StemKind
    source_audio: NDArray[np.float32]
    source_in_frame: int
    source_out_frame: int
    timeline_offset_frames: int
    time_map: tuple[WarpAnchor, ...]
    pitch_shift: PitchShiftSpec
    gain_db: float
    muted: bool
    solo: bool
    isolator: IsolatorSettings
    is_vocal_sidechain: bool
    stretch_mode: StretchQualityMode
    needs_stretch: bool
    render_revision: int
    active_render_revision: int
    swap_count: int
    feeder_timeline_frame: int
    source_memmap_owned: bool = False
    preview_stream: LivePreviewStream | None = None
    offline_audio: NDArray[np.float32] | None = None
    offline_memmap_path: Path | None = None
    offline_memmap_owned: bool = False
    offline_memmap_owned_handle: bool = False
    offline_future: concurrent.futures.Future[None] | None = None
    inflight_offline_futures: set[concurrent.futures.Future[None]] = field(default_factory=set)
    pending_offline_swap: _PendingOfflineSwap | None = None
    pending_source_reset: bool = False
    pending_source_reset_counts_swap: bool = False
    pending_initial_activation: bool = False
    seek_generation: int = 0
    removed: bool = False
    faulted: bool = False
    fault_error: str | None = None
    offline_render_error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def _resolve_lane_isolator(
    stem_kind: StemKind,
    isolator: IsolatorSettings | None,
    auto_vocal_hpf: bool,
) -> IsolatorSettings:
    is_vocal = stem_kind in VOCAL_STEM_KINDS
    if isolator is None:
        if is_vocal and auto_vocal_hpf:
            return IsolatorSettings(
                high_pass_enabled=True,
                high_pass_hz=DEFAULT_VOCAL_HPF_HZ,
            )
        return IsolatorSettings()
    if not isinstance(isolator, IsolatorSettings):
        raise AudioProcessingError(
            f"isolator must be an IsolatorSettings instance, got {type(isolator).__name__}."
        )
    if is_vocal and auto_vocal_hpf and not isolator.high_pass_enabled:
        return replace(isolator, high_pass_enabled=True)
    return isolator


# ---------------------------------------------------------------------------
# High-Level Real-Time Mashup Mixer
# ---------------------------------------------------------------------------


class MashupMixer:
    """Real-time multi-stem mixer combining C++ PortAudio output and numpy.memmap feeding."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
        ring_buffer_frames: int = DEFAULT_RING_BUFFER_FRAMES,
        smoothing_ms: float = DEFAULT_SMOOTHING_MS,
        max_lanes: int = DEFAULT_MAX_LANES,
        cache_dir: Path | None = None,
        persistent_cache: bool = False,
        offline_workers: int = DEFAULT_OFFLINE_WORKERS,
        feeder_chunk_frames: int = DEFAULT_FEEDER_CHUNK_FRAMES,
        feeder_poll_interval_s: float = DEFAULT_FEEDER_POLL_INTERVAL_S,
        on_offline_render_error: Callable[[str, AudioProcessingError], None] | None = None,
    ) -> None:
        if (
            isinstance(sample_rate_hz, bool)
            or not isinstance(sample_rate_hz, int)
            or sample_rate_hz not in SUPPORTED_PROJECT_SAMPLE_RATES
        ):
            raise ContractValidationError(
                f"sample_rate_hz must be one of {SUPPORTED_PROJECT_SAMPLE_RATES}, "
                f"got {sample_rate_hz!r}."
            )
        if isinstance(ring_buffer_frames, bool) or not isinstance(ring_buffer_frames, int):
            raise ContractValidationError(
                f"ring_buffer_frames must be an int, got {ring_buffer_frames!r}."
            )
        if isinstance(smoothing_ms, bool) or not isinstance(smoothing_ms, (int, float)):
            raise ContractValidationError(f"smoothing_ms must be a number, got {smoothing_ms!r}.")
        if isinstance(max_lanes, bool) or not isinstance(max_lanes, int):
            raise ContractValidationError(f"max_lanes must be an int, got {max_lanes!r}.")
        if (
            isinstance(offline_workers, bool)
            or not isinstance(offline_workers, int)
            or not (1 <= offline_workers <= 3)
        ):
            raise ContractValidationError(
                f"offline_workers must be in [1, 3], got {offline_workers!r}."
            )
        if (
            isinstance(feeder_chunk_frames, bool)
            or not isinstance(feeder_chunk_frames, int)
            or feeder_chunk_frames < 64
        ):
            raise ContractValidationError(
                f"feeder_chunk_frames must be >= 64, got {feeder_chunk_frames!r}."
            )
        if (
            isinstance(feeder_poll_interval_s, bool)
            or not isinstance(feeder_poll_interval_s, (int, float))
            or not math.isfinite(feeder_poll_interval_s)
            or feeder_poll_interval_s <= 0.0
        ):
            raise ContractValidationError(
                f"feeder_poll_interval_s must be > 0, got {feeder_poll_interval_s!r}."
            )
        if cache_dir is not None:
            if not isinstance(cache_dir, Path) or not str(cache_dir).strip():
                raise ContractValidationError("cache_dir must be a non-empty Path when provided.")
            cache_dir.mkdir(parents=True, exist_ok=True)

        try:
            self._engine = _rt_audio.RealtimeMixerEngine(
                sample_rate_hz=sample_rate_hz,
                ring_buffer_frames=ring_buffer_frames,
                smoothing_ms=smoothing_ms,
                max_lanes=max_lanes,
            )
        except (ValueError, RuntimeError, TypeError) as err:
            raise AudioProcessingError(f"Failed to initialize C++ mixer engine: {err}") from err

        self._sample_rate_hz = sample_rate_hz
        self._ring_buffer_frames = ring_buffer_frames
        self._smoothing_ms = smoothing_ms
        self._max_lanes = max_lanes
        self._cache_dir = cache_dir
        self._persistent_cache = bool(persistent_cache)
        self._on_offline_render_error = on_offline_render_error
        self._feeder_chunk_frames = min(feeder_chunk_frames, ring_buffer_frames // 2)
        self._feeder_poll_interval_s = feeder_poll_interval_s

        self._lanes_lock = threading.RLock()
        self._seek_lock = threading.Lock()
        self._executor_lock = threading.Lock()
        self._executor_closed = False
        self._lanes: dict[str, _ManagedLane] = {}
        self._free_slots: deque[int] = deque(range(max_lanes))
        self._offline_stretcher = SignalsmithStretcher(
            quality_mode=StretchQualityMode.OFFLINE_MASTER
        )
        self._offline_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=offline_workers,
            thread_name_prefix="mashup-offline-stretch",
        )

        self._feeder_lock = threading.Lock()
        self._feeder_stop = threading.Event()
        self._feeder_thread: threading.Thread | None = None
        self._feeder_errors_lock = threading.Lock()
        self._feeder_errors: dict[str, AudioProcessingError] = {}
        self._last_feeder_error: AudioProcessingError | None = None
        self._offline_errors_lock = threading.Lock()
        self._offline_render_errors: dict[str, AudioProcessingError] = {}
        self._last_offline_render_error: AudioProcessingError | None = None
        self._closed = False
        self._mono_club_check = False
        self._master_gain_db = 0.0
        self._playing = False

    def _require_open(self) -> None:
        if self._closed:
            raise AudioProcessingError("MashupMixer is already closed.")

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def ring_buffer_frames(self) -> int:
        return self._ring_buffer_frames

    @property
    def smoothing_ms(self) -> float:
        return self._smoothing_ms

    @property
    def smooth_samples(self) -> int:
        return self._engine.smooth_samples

    @property
    def engine(self) -> _rt_audio.RealtimeMixerEngine:
        return self._engine

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_feeder_running(self) -> bool:
        with self._feeder_lock:
            thread = self._feeder_thread
        return thread is not None and thread.is_alive()

    @property
    def feeder_errors(self) -> dict[str, AudioProcessingError]:
        """Return a snapshot mapping lane_id -> AudioProcessingError for faulted lanes."""
        with self._feeder_errors_lock:
            return dict(self._feeder_errors)

    @property
    def last_feeder_error(self) -> AudioProcessingError | None:
        """Return the most recent background feeder AudioProcessingError, if any."""
        with self._feeder_errors_lock:
            return self._last_feeder_error

    def clear_feeder_errors(self) -> None:
        """Clear recorded background feeder errors."""
        with self._feeder_errors_lock:
            self._feeder_errors.clear()
            self._last_feeder_error = None

    @property
    def offline_render_errors(self) -> dict[str, AudioProcessingError]:
        """Return a snapshot mapping lane_id -> AudioProcessingError for offline render failures."""
        with self._offline_errors_lock:
            return dict(self._offline_render_errors)

    @property
    def last_offline_render_error(self) -> AudioProcessingError | None:
        """Return the most recent background offline stretch AudioProcessingError, if any."""
        with self._offline_errors_lock:
            return self._last_offline_render_error

    def clear_offline_render_errors(self) -> None:
        """Clear recorded background offline stretch errors."""
        with self._offline_errors_lock:
            self._offline_render_errors.clear()
            self._last_offline_render_error = None

    @property
    def max_lanes(self) -> int:
        return self._max_lanes

    @property
    def mono_club_check(self) -> bool:
        return self._mono_club_check

    @property
    def lane_ids(self) -> tuple[str, ...]:
        """Return a thread-safe snapshot of currently registered mixer lane IDs."""
        with self._lanes_lock:
            return tuple(self._lanes.keys())

    @property
    def stats(self) -> MixerTelemetry:
        raw = self._engine.telemetry()
        with self._lanes_lock:
            active_lanes = len(self._lanes)
        with self._offline_errors_lock:
            offline_err_count = len(self._offline_render_errors)
        return MixerTelemetry(
            playhead_frame=raw["playhead_frame"],
            callback_count=raw["callback_count"],
            underrun_count=raw["underrun_count"],
            xrun_count=raw["xrun_count"],
            ftz_daz_active=raw["ftz_daz_active"],
            vocal_presence=raw["vocal_presence"],
            ring_swap_count=raw["ring_swap_count"],
            completed_ring_swaps=raw["completed_ring_swaps"],
            snapshot_swap_count=raw["snapshot_swap_count"],
            reclaimed_count=raw["reclaimed_count"],
            smooth_samples=raw["smooth_samples"],
            active_lanes=active_lanes,
            offline_render_error_count=offline_err_count,
        )

    # -----------------------------------------------------------------------
    # Lane Management
    # -----------------------------------------------------------------------

    def add_lane(
        self,
        lane_id: str,
        audio: NDArray[np.float32] | Path,
        *,
        stem_kind: StemKind = StemKind.OTHER,
        channels: int = 2,
        source_in_frame: int = 0,
        source_out_frame: int | None = None,
        timeline_offset_frames: int = 0,
        time_map: Sequence[WarpAnchor] = (),
        pitch_shift: PitchShiftSpec | None = None,
        gain_db: float = 0.0,
        muted: bool = False,
        solo: bool = False,
        isolator: IsolatorSettings | None = None,
        is_vocal_sidechain: bool | None = None,
        auto_vocal_hpf: bool = True,
        auto_offline_render: bool = True,
    ) -> int:
        """Attach a numpy.memmap/ndarray stem lane and configure its C++ DSP."""
        self._require_open()
        if not isinstance(lane_id, str) or not lane_id.strip():
            raise ContractValidationError("lane_id must be a non-empty string.")
        if not isinstance(stem_kind, StemKind):
            raise ContractValidationError(f"stem_kind must be a StemKind, got {stem_kind!r}.")

        opened_source_mm = isinstance(audio, Path)
        source_arr: NDArray[np.float32] = (
            open_stem_memmap(audio, channels=channels)
            if isinstance(audio, Path)
            else _validate_audio_array(audio)
        )
        lane_registered = False
        source_mm_handled = False
        try:
            total_frames = int(source_arr.shape[0])
            if total_frames <= 0:
                raise AudioProcessingError("Lane audio buffer must contain at least 1 frame.")
            if not isinstance(source_arr, np.memmap) and not np.all(np.isfinite(source_arr)):
                raise AudioProcessingError("Lane audio buffer contains NaN or Inf samples.")

            resolved_out = total_frames if source_out_frame is None else source_out_frame
            if (
                isinstance(source_in_frame, bool)
                or not isinstance(source_in_frame, int)
                or isinstance(resolved_out, bool)
                or not isinstance(resolved_out, int)
                or source_in_frame < 0
                or resolved_out <= source_in_frame
                or resolved_out > total_frames
            ):
                raise ContractValidationError(
                    f"Invalid source frame range [{source_in_frame}, {resolved_out}) "
                    f"for audio length {total_frames}."
                )
            if (
                isinstance(timeline_offset_frames, bool)
                or not isinstance(timeline_offset_frames, int)
                or timeline_offset_frames < 0
            ):
                raise ContractValidationError(
                    f"timeline_offset_frames must be >= 0, got {timeline_offset_frames!r}."
                )
            if (
                isinstance(gain_db, bool)
                or not isinstance(gain_db, (int, float))
                or not math.isfinite(gain_db)
                or not (MIN_GAIN_DB <= gain_db <= MAX_GAIN_DB)
            ):
                raise ContractValidationError(
                    f"gain_db must be in [{MIN_GAIN_DB}, {MAX_GAIN_DB}], got {gain_db!r}."
                )

            resolved_pitch = PitchShiftSpec() if pitch_shift is None else pitch_shift
            if not isinstance(resolved_pitch, PitchShiftSpec):
                raise ContractValidationError("pitch_shift must be a PitchShiftSpec.")
            if resolved_pitch.tonality_limit_hz > self._sample_rate_hz / 2.0:
                raise ContractValidationError("pitch_shift.tonality_limit_hz exceeds Nyquist.")

            resolved_map = tuple(time_map)
            tmap_eval = _TimeMapEvaluator(resolved_out - source_in_frame, resolved_map)
            needs_stretch = (not tmap_eval.is_identity) or (
                abs(resolved_pitch.net_semitones) > 1e-9
            )

            resolved_iso = _resolve_lane_isolator(stem_kind, isolator, auto_vocal_hpf)
            resolved_sidechain = (
                (stem_kind in VOCAL_SIDECHAIN_KINDS)
                if is_vocal_sidechain is None
                else bool(is_vocal_sidechain)
            )

            preview_stream: LivePreviewStream | None = None
            if needs_stretch:
                preview_stream = LivePreviewStream(
                    source_arr,
                    self._sample_rate_hz,
                    source_in_frame=source_in_frame,
                    source_out_frame=resolved_out,
                    timeline_offset_frames=timeline_offset_frames,
                    time_map=resolved_map,
                    pitch_shift=resolved_pitch,
                )

            with self._lanes_lock:
                self._require_open()
                if lane_id in self._lanes:
                    raise ContractValidationError(f"Lane {lane_id!r} already exists.")
                if not self._free_slots:
                    raise AudioProcessingError(f"Maximum lane count ({self._max_lanes}) reached.")
                slot_index = self._free_slots.popleft()

                telem = self._engine.telemetry()
                playhead = telem["playhead_frame"]
                seek_gen = telem["seek_generation"]

                lane = _ManagedLane(
                    lane_id=lane_id,
                    slot_index=slot_index,
                    stem_kind=stem_kind,
                    source_audio=source_arr,
                    source_in_frame=source_in_frame,
                    source_out_frame=resolved_out,
                    timeline_offset_frames=timeline_offset_frames,
                    time_map=resolved_map,
                    pitch_shift=resolved_pitch,
                    gain_db=float(gain_db),
                    muted=bool(muted),
                    solo=bool(solo),
                    isolator=resolved_iso,
                    is_vocal_sidechain=resolved_sidechain,
                    stretch_mode=(
                        StretchQualityMode.LIVE_PREVIEW
                        if needs_stretch
                        else StretchQualityMode.OFFLINE_MASTER
                    ),
                    needs_stretch=needs_stretch,
                    render_revision=1,
                    active_render_revision=0 if needs_stretch else 1,
                    swap_count=0,
                    feeder_timeline_frame=playhead,
                    source_memmap_owned=opened_source_mm,
                    preview_stream=preview_stream,
                    seek_generation=seek_gen,
                    lock=threading.Lock(),
                )
                self._lanes[lane_id] = lane
                worker_dispatched = False
                try:
                    with lane.lock:
                        # Hard-drop any lingering deactivation fade-out tail on a recycled slot
                        # BEFORE publishing this new lane's ring buffer source.
                        self._engine.configure_lane(slot_index, active=False, reset_dsp=True)
                        # Pre-fill initial ring buffer via atomic swap so lane starts aligned at
                        # playhead.
                        prefill_len = self._initial_prefill_frames()
                        prefill = self._read_lane_audio_locked(lane, playhead, prefill_len)
                        swapped, written, _ = self._engine.swap_lane_ring_source(
                            slot_index,
                            prefill,
                            playhead,
                            is_offline_master=not needs_stretch,
                            expected_seek_generation=seek_gen,
                        )
                        if swapped:
                            lane.feeder_timeline_frame = playhead + written
                            self._publish_lane_config(lane, active=True, reset_dsp=True)
                        else:
                            # Keep the C++ slot inactive and hard-reset until this lane's first
                            # own ring swap succeeds so a recycled slot never leaks audio from a
                            # removed lane.
                            lane.pending_source_reset = True
                            lane.pending_source_reset_counts_swap = False
                            lane.pending_initial_activation = True
                            self._publish_lane_config(lane, active=False, reset_dsp=True)

                        if needs_stretch and auto_offline_render:
                            self._dispatch_offline_render_locked(lane)
                            worker_dispatched = True
                except BaseException as err:
                    with lane.lock:
                        lane.removed = True
                        lane.render_revision += 1
                        lane.pending_offline_swap = None
                        lane.pending_source_reset = False
                        lane.pending_initial_activation = False
                        self._engine.configure_lane(slot_index, active=False, reset_dsp=True)
                    self._lanes.pop(lane_id, None)
                    self._free_slots.append(slot_index)
                    if opened_source_mm:
                        source_mm_handled = True
                        if worker_dispatched and lane.inflight_offline_futures:
                            self._defer_close_memmap_after_futures(
                                tuple(lane.inflight_offline_futures), source_arr
                            )
                        else:
                            self._close_memmap_handle(source_arr)
                    if isinstance(err, (ValueError, RuntimeError)):
                        raise AudioProcessingError(
                            f"Failed to initialize lane {lane_id!r}: {err}"
                        ) from err
                    raise

                lane_registered = True
                with self._feeder_errors_lock:
                    self._feeder_errors.pop(lane_id, None)
                with self._offline_errors_lock:
                    self._offline_render_errors.pop(lane_id, None)
                return slot_index
        except BaseException:
            if opened_source_mm and not lane_registered and not source_mm_handled:
                self._close_memmap_handle(source_arr)
            raise

    def add_clip(
        self,
        clip: StemClip,
        audio: NDArray[np.float32] | Path,
        *,
        channels: int = 2,
        auto_vocal_hpf: bool = True,
        auto_offline_render: bool = True,
    ) -> int:
        """Attach a frozen StemClip contract directly as a mixer lane."""
        if not isinstance(clip, StemClip):
            raise ContractValidationError(f"clip must be a StemClip, got {type(clip).__name__}.")
        return self.add_lane(
            lane_id=clip.clip_id,
            audio=audio,
            stem_kind=clip.stem_kind,
            channels=channels,
            source_in_frame=clip.source_in_frame,
            source_out_frame=clip.source_out_frame,
            timeline_offset_frames=clip.timeline_offset_frames,
            time_map=clip.time_map,
            pitch_shift=clip.pitch_shift,
            gain_db=clip.gain_db,
            muted=clip.muted,
            solo=clip.solo,
            isolator=clip.isolator,
            auto_vocal_hpf=auto_vocal_hpf,
            auto_offline_render=auto_offline_render,
        )

    def remove_lane(self, lane_id: str) -> None:
        """Deactivate and release a mixer lane slot."""
        self._require_open()
        with self._lanes_lock:
            self._require_open()
            lane = self._lanes.pop(lane_id, None)
            if lane is None:
                raise KeyError(f"Unknown lane_id: {lane_id!r}.")
            with lane.lock:
                lane.removed = True
                lane.render_revision += 1  # invalidate any in-flight offline render
                stale_pending = lane.pending_offline_swap
                stale_offline_audio = lane.offline_audio
                stale_offline_path = lane.offline_memmap_path
                stale_offline_owned = lane.offline_memmap_owned
                stale_offline_owned_handle = lane.offline_memmap_owned_handle
                source_audio = lane.source_audio
                source_owned = lane.source_memmap_owned
                inflight_futures = tuple(lane.inflight_offline_futures)
                lane.inflight_offline_futures.clear()
                lane.pending_offline_swap = None
                lane.pending_source_reset = False
                lane.pending_initial_activation = False
                lane.offline_audio = None
                lane.offline_memmap_path = None
                lane.offline_memmap_owned = False
                lane.offline_memmap_owned_handle = False
                lane.source_memmap_owned = False
                lane.preview_stream = None
                self._engine.configure_lane(lane.slot_index, active=False)
                if stale_pending is not None:
                    self._release_memmap_and_prune(
                        stale_pending.audio,
                        stale_pending.memmap_path,
                        owned_cache_file=stale_pending.owned_cache_file,
                        owned_mmap_handle=stale_pending.owned_mmap_handle,
                    )
                if stale_offline_owned or stale_offline_owned_handle:
                    self._release_memmap_and_prune(
                        stale_offline_audio,
                        stale_offline_path,
                        owned_cache_file=stale_offline_owned,
                        owned_mmap_handle=stale_offline_owned_handle,
                    )
            self._free_slots.append(lane.slot_index)
        if source_owned:
            self._defer_close_memmap_after_futures(inflight_futures, source_audio)

    def update_lane_dsp(
        self,
        lane_id: str,
        *,
        gain_db: float | None = None,
        muted: bool | None = None,
        solo: bool | None = None,
        isolator: IsolatorSettings | None = None,
        is_vocal_sidechain: bool | None = None,
    ) -> None:
        """Atomically update a lane's gain, mute/solo, HPF, isolator, or pocket carve DSP."""
        self._require_open()
        lane = self._get_lane(lane_id)
        with lane.lock:
            if self._closed:
                raise AudioProcessingError("MashupMixer is already closed.")
            if lane.removed:
                raise KeyError(f"Unknown lane_id: {lane_id!r}.")
            if gain_db is not None:
                if (
                    isinstance(gain_db, bool)
                    or not isinstance(gain_db, (int, float))
                    or not math.isfinite(gain_db)
                    or not (MIN_GAIN_DB <= gain_db <= MAX_GAIN_DB)
                ):
                    raise ContractValidationError(
                        f"gain_db must be in [{MIN_GAIN_DB}, {MAX_GAIN_DB}], got {gain_db!r}."
                    )
                lane.gain_db = float(gain_db)
            if muted is not None:
                lane.muted = bool(muted)
            if solo is not None:
                lane.solo = bool(solo)
            if isolator is not None:
                if not isinstance(isolator, IsolatorSettings):
                    raise ContractValidationError(
                        f"isolator must be IsolatorSettings, got {type(isolator).__name__}."
                    )
                lane.isolator = isolator
            if is_vocal_sidechain is not None:
                lane.is_vocal_sidechain = bool(is_vocal_sidechain)
            self._publish_lane_config(
                lane,
                active=(not lane.pending_initial_activation) and (not lane.faulted),
                reset_dsp=False,
            )

    def update_lane_offset(
        self,
        lane_id: str,
        timeline_offset_frames: int,
    ) -> None:
        """Reposition a lane on the timeline without discarding its rendered offline buffer."""
        self._require_open()
        if (
            isinstance(timeline_offset_frames, bool)
            or not isinstance(timeline_offset_frames, int)
            or timeline_offset_frames < 0
        ):
            raise ContractValidationError(
                "timeline_offset_frames must be a non-negative int, "
                f"got {timeline_offset_frames!r}."
            )
        lane = self._get_lane(lane_id)
        with lane.lock:
            if self._closed:
                raise AudioProcessingError("MashupMixer is already closed.")
            if lane.removed:
                raise KeyError(f"Unknown lane_id: {lane_id!r}.")
            if lane.timeline_offset_frames == timeline_offset_frames:
                return
            lane.timeline_offset_frames = timeline_offset_frames
            if lane.preview_stream is not None:
                lane.preview_stream.set_timeline_offset(timeline_offset_frames)
            lane.pending_source_reset_counts_swap = (
                lane.pending_source_reset and lane.pending_source_reset_counts_swap
            )
            lane.pending_source_reset = True
            if not lane.faulted:
                self._try_apply_pending_source_reset_locked(lane)

    def update_lane_stretch(
        self,
        lane_id: str,
        *,
        time_map: Sequence[WarpAnchor] | None = None,
        pitch_shift: PitchShiftSpec | None = None,
        trigger_offline_render: bool = True,
    ) -> int:
        """Update warp anchors or pitch shift: streams presetCheaper live & renders offline."""
        self._require_open()
        lane = self._get_lane(lane_id)
        with lane.lock:
            if self._closed:
                raise AudioProcessingError("MashupMixer is already closed.")
            if lane.removed:
                raise KeyError(f"Unknown lane_id: {lane_id!r}.")
            if lane.faulted:
                raise AudioProcessingError(
                    f"Cannot update stretch for faulted lane {lane_id!r}: {lane.fault_error}"
                )
            next_map = lane.time_map if time_map is None else tuple(time_map)
            next_pitch = lane.pitch_shift if pitch_shift is None else pitch_shift
            if not isinstance(next_pitch, PitchShiftSpec):
                raise ContractValidationError("pitch_shift must be a PitchShiftSpec.")
            if next_pitch.tonality_limit_hz > self._sample_rate_hz / 2.0:
                raise ContractValidationError("pitch_shift.tonality_limit_hz exceeds Nyquist.")

            tmap_eval = _TimeMapEvaluator(lane.source_out_frame - lane.source_in_frame, next_map)
            needs_stretch = (not tmap_eval.is_identity) or (abs(next_pitch.net_semitones) > 1e-9)

            next_preview: LivePreviewStream | None = None
            if needs_stretch:
                next_preview = LivePreviewStream(
                    lane.source_audio,
                    self._sample_rate_hz,
                    source_in_frame=lane.source_in_frame,
                    source_out_frame=lane.source_out_frame,
                    timeline_offset_frames=lane.timeline_offset_frames,
                    time_map=next_map,
                    pitch_shift=next_pitch,
                )

            prev_time_map = lane.time_map
            prev_pitch = lane.pitch_shift
            prev_needs_stretch = lane.needs_stretch
            prev_render_revision = lane.render_revision
            prev_active_revision = lane.active_render_revision
            prev_stretch_mode = lane.stretch_mode
            prev_preview = lane.preview_stream
            prev_offline_audio = lane.offline_audio
            prev_offline_path = lane.offline_memmap_path
            prev_offline_owned = lane.offline_memmap_owned
            prev_offline_owned_handle = lane.offline_memmap_owned_handle
            prev_pending = lane.pending_offline_swap
            prev_pending_reset = lane.pending_source_reset
            prev_pending_reset_counts = lane.pending_source_reset_counts_swap

            lane.time_map = next_map
            lane.pitch_shift = next_pitch
            lane.needs_stretch = needs_stretch
            lane.render_revision += 1
            rev = lane.render_revision
            lane.offline_audio = None
            lane.offline_memmap_path = None
            lane.offline_memmap_owned = False
            lane.offline_memmap_owned_handle = False
            lane.pending_offline_swap = None
            lane.offline_render_error = None
            with self._offline_errors_lock:
                self._offline_render_errors.pop(lane_id, None)

            if needs_stretch:
                lane.preview_stream = next_preview
                lane.stretch_mode = StretchQualityMode.LIVE_PREVIEW
            else:
                lane.preview_stream = None
                lane.stretch_mode = StretchQualityMode.OFFLINE_MASTER
                lane.active_render_revision = rev

            lane.pending_source_reset = True
            lane.pending_source_reset_counts_swap = True
            try:
                self._try_apply_pending_source_reset_locked(lane)
            except BaseException as err:
                lane.time_map = prev_time_map
                lane.pitch_shift = prev_pitch
                lane.needs_stretch = prev_needs_stretch
                lane.render_revision = prev_render_revision
                lane.active_render_revision = prev_active_revision
                lane.stretch_mode = prev_stretch_mode
                lane.preview_stream = prev_preview
                lane.offline_audio = prev_offline_audio
                lane.offline_memmap_path = prev_offline_path
                lane.offline_memmap_owned = prev_offline_owned
                lane.offline_memmap_owned_handle = prev_offline_owned_handle
                lane.pending_offline_swap = prev_pending
                lane.pending_source_reset = prev_pending_reset
                lane.pending_source_reset_counts_swap = prev_pending_reset_counts
                if isinstance(err, (ValueError, RuntimeError)):
                    raise AudioProcessingError(
                        f"Failed to update stretch for lane {lane_id!r}: {err}"
                    ) from err
                raise

            if prev_offline_owned or prev_offline_owned_handle:
                self._release_memmap_and_prune(
                    prev_offline_audio,
                    prev_offline_path,
                    owned_cache_file=prev_offline_owned,
                    owned_mmap_handle=prev_offline_owned_handle,
                )
            if prev_pending is not None:
                self._release_memmap_and_prune(
                    prev_pending.audio,
                    prev_pending.memmap_path,
                    owned_cache_file=prev_pending.owned_cache_file,
                    owned_mmap_handle=prev_pending.owned_mmap_handle,
                )

            if needs_stretch and trigger_offline_render:
                self._dispatch_offline_render_locked(lane)

            return rev

    def swap_lane_offline_buffer(
        self,
        lane_id: str,
        rendered_audio: NDArray[np.float32] | Path,
        *,
        channels: int = 2,
    ) -> int:
        """Manually publish a pre-rendered offline buffer via atomic ring-pointer swap."""
        self._require_open()
        lane = self._get_lane(lane_id)
        opened_path_mm = isinstance(rendered_audio, Path)
        arr: NDArray[np.float32] = (
            open_stem_memmap(rendered_audio, channels=channels)
            if isinstance(rendered_audio, Path)
            else _validate_audio_array(rendered_audio)
        )
        committed = False
        try:
            if arr.shape[0] <= 0:
                raise AudioProcessingError("Rendered offline buffer cannot be empty.")
            if not isinstance(arr, np.memmap) and not np.all(np.isfinite(arr)):
                raise AudioProcessingError("Rendered offline buffer contains NaN or Inf samples.")

            with lane.lock:
                if self._closed:
                    raise AudioProcessingError("MashupMixer is already closed.")
                if lane.removed:
                    raise KeyError(f"Unknown lane_id: {lane_id!r}.")
                if lane.faulted:
                    raise AudioProcessingError(
                        f"Cannot swap offline buffer for faulted lane {lane_id!r}: "
                        f"{lane.fault_error}"
                    )
                prev_revision = lane.render_revision
                prev_pending = lane.pending_offline_swap
                lane.render_revision += 1
                rev = lane.render_revision
                lane.pending_offline_swap = _PendingOfflineSwap(
                    revision=rev,
                    audio=arr,
                    memmap_path=rendered_audio if isinstance(rendered_audio, Path) else None,
                    owned_cache_file=False,
                    owned_mmap_handle=opened_path_mm,
                )
                try:
                    self._try_apply_pending_offline_swap_locked(lane)
                except AudioProcessingError:
                    lane.render_revision = prev_revision
                    lane.pending_offline_swap = prev_pending
                    raise
                except (ValueError, RuntimeError) as err:
                    lane.render_revision = prev_revision
                    lane.pending_offline_swap = prev_pending
                    raise AudioProcessingError(
                        f"Failed to swap offline buffer for lane {lane_id!r}: {err}"
                    ) from err
                committed = True
                if prev_pending is not None:
                    self._release_memmap_and_prune(
                        prev_pending.audio,
                        prev_pending.memmap_path,
                        owned_cache_file=prev_pending.owned_cache_file,
                        owned_mmap_handle=prev_pending.owned_mmap_handle,
                    )
                return lane.swap_count
        except BaseException:
            if opened_path_mm and not committed:
                self._close_memmap_handle(arr)
            raise

    def wait_for_offline_render(self, lane_id: str, *, timeout_s: float = 30.0) -> bool:
        """Wait for a lane's background offline render to finish and apply its atomic swap."""
        self._require_open()
        deadline = time.monotonic() + max(0.0, timeout_s)
        lane = self._get_lane(lane_id)

        last_awaited: concurrent.futures.Future[None] | None = None
        while True:
            future_to_wait: concurrent.futures.Future[None] | None = None
            with lane.lock:
                if self._closed or self._is_lane_removed_locked(lane) or lane.faulted:
                    return False
                if lane.offline_render_error is not None:
                    return False
                if lane.pending_offline_swap is not None:
                    self._try_apply_pending_offline_swap_locked(lane)
                if (
                    lane.stretch_mode is StretchQualityMode.OFFLINE_MASTER
                    and lane.pending_offline_swap is None
                ):
                    return True
                if lane.pending_offline_swap is None:
                    cur_future = lane.offline_future
                    if cur_future is not None and (
                        cur_future is not last_awaited or not cur_future.done()
                    ):
                        future_to_wait = cur_future
                    else:
                        return False

            if future_to_wait is not None:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    future_to_wait.result(timeout=remaining)
                except (concurrent.futures.TimeoutError, concurrent.futures.CancelledError):
                    return False
                last_awaited = future_to_wait
                continue

            if time.monotonic() >= deadline:
                return False
            time.sleep(0.001)

    def lane_state(self, lane_id: str) -> LaneStatus:
        """Return an immutable snapshot of a lane's stretch mode, DSP, and ring status."""
        self._require_open()
        lane = self._get_lane(lane_id)
        with lane.lock:
            if self._closed:
                raise AudioProcessingError("MashupMixer is already closed.")
            if lane.removed:
                raise KeyError(f"Unknown lane_id: {lane_id!r}.")
            avail = (
                0
                if (lane.pending_initial_activation or lane.faulted)
                else self._engine.lane_available_read(lane.slot_index)
            )
            return LaneStatus(
                lane_id=lane.lane_id,
                slot_index=lane.slot_index,
                stem_kind=lane.stem_kind,
                stretch_mode=lane.stretch_mode,
                render_revision=lane.render_revision,
                active_render_revision=lane.active_render_revision,
                swap_count=lane.swap_count,
                ring_available_frames=avail,
                high_pass_enabled=lane.isolator.high_pass_enabled,
                high_pass_hz=lane.isolator.high_pass_hz,
                vocal_pocket_carve_db=lane.isolator.vocal_pocket_carve_db,
                is_vocal_sidechain=lane.is_vocal_sidechain,
                muted=lane.muted,
                solo=lane.solo,
                gain_db=lane.gain_db,
                faulted=lane.faulted,
                fault_error=lane.fault_error,
                offline_render_error=lane.offline_render_error,
                source_in_frame=lane.source_in_frame,
                source_out_frame=lane.source_out_frame,
                time_map=lane.time_map,
                pitch_shift=lane.pitch_shift,
            )

    def lane_preview_info(self, lane_id: str) -> tuple[int, int, bool] | None:
        """Return (block_samples, interval_samples, split_computation) if live preview active."""
        self._require_open()
        lane = self._get_lane(lane_id)
        with lane.lock:
            if self._closed:
                raise AudioProcessingError("MashupMixer is already closed.")
            if lane.removed:
                raise KeyError(f"Unknown lane_id: {lane_id!r}.")
            ps = lane.preview_stream
            if ps is None:
                return None
            return (ps.block_samples, ps.interval_samples, ps.split_computation)

    def get_lane_audio_for_export(self, lane_id: str) -> NDArray[np.float32] | None:
        """Return a stereo float32 copy of a lane's rendered or sliced source audio."""
        if self._is_closed():
            return None
        with self._lanes_lock:
            lane = self._lanes.get(lane_id)
        if lane is None:
            return None
        with lane.lock:
            if (
                lane.removed
                or lane.faulted
                or lane.stretch_mode is not StretchQualityMode.OFFLINE_MASTER
                or (lane.needs_stretch and lane.offline_audio is None)
            ):
                return None
            if lane.offline_audio is not None:
                return _to_stereo_f32(lane.offline_audio).copy()
            length = max(0, lane.source_out_frame - lane.source_in_frame)
            if length <= 0:
                return None
            return _slice_stereo_padded(
                lane.source_audio,
                lane.source_in_frame,
                lane.source_out_frame,
                lane.source_in_frame,
                length,
            )

    def get_lane_audio_slice_for_clip(
        self,
        clip: StemClip,
    ) -> tuple[NDArray[np.float32], bool] | None:
        """Atomically resolve ``(stereo_f32_audio, True)`` if lane matches ``clip`` offline."""
        if self._is_closed():
            return None
        with self._lanes_lock:
            lane = self._lanes.get(clip.clip_id)
        if lane is None:
            return None
        with lane.lock:
            if lane.removed or lane.faulted:
                return None
            params_match = (
                lane.source_in_frame == clip.source_in_frame
                and lane.source_out_frame == clip.source_out_frame
                and lane.time_map == clip.time_map
                and lane.pitch_shift == clip.pitch_shift
            )
            if not (params_match and lane.stretch_mode is StretchQualityMode.OFFLINE_MASTER):
                return None
            if lane.offline_audio is not None:
                return (_to_stereo_f32(lane.offline_audio).copy(), True)
            length = max(0, lane.source_out_frame - lane.source_in_frame)
            if length <= 0:
                return None
            return (
                _slice_stereo_padded(
                    lane.source_audio,
                    lane.source_in_frame,
                    lane.source_out_frame,
                    lane.source_in_frame,
                    length,
                ),
                True,
            )

    def peek_lane_window(
        self,
        lane_id: str,
        timeline_frame: int,
        num_frames: int = 256,
    ) -> NDArray[np.float32] | None:
        """Return a tiny O(1) stereo float32 window at ``timeline_frame`` for live UI meters.

        Reads ONLY ``num_frames`` (default 256 frames = 2 KB) from ``lane.offline_audio``
        when ``OFFLINE_MASTER`` is active, avoiding full-song buffer copies on the GUI thread.
        Returns ``None`` when the lane is absent, faulted, not in ``OFFLINE_MASTER`` mode, or
        ``timeline_frame`` falls outside the rendered clip range.
        """
        if self._is_closed() or num_frames <= 0:
            return None
        with self._lanes_lock:
            lane = self._lanes.get(lane_id)
        if lane is None:
            return None
        with lane.lock:
            if lane.removed or lane.faulted:
                return None
            if lane.stretch_mode is not StretchQualityMode.OFFLINE_MASTER:
                return None
            rel_out = int(timeline_frame) - lane.timeline_offset_frames
            if rel_out < 0:
                return None
            if lane.offline_audio is not None:
                total = int(lane.offline_audio.shape[0])
                if rel_out >= total:
                    return None
                length = min(int(num_frames), total - rel_out)
                return _slice_stereo_padded(lane.offline_audio, 0, total, rel_out, length)
            span = max(0, lane.source_out_frame - lane.source_in_frame)
            if rel_out >= span:
                return None
            length = min(int(num_frames), span - rel_out)
            return _slice_stereo_padded(
                lane.source_audio,
                lane.source_in_frame,
                lane.source_out_frame,
                lane.source_in_frame + rel_out,
                length,
            )

    def get_lane_source_slice(
        self,
        lane_id: str,
        *,
        source_in_frame: int,
        source_out_frame: int,
    ) -> NDArray[np.float32] | None:
        """Return a stereo float32 copy of a lane's raw source audio over ``[in, out)``."""
        if self._is_closed():
            return None
        with self._lanes_lock:
            lane = self._lanes.get(lane_id)
        if lane is None:
            return None
        with lane.lock:
            if lane.removed or lane.faulted:
                return None
            total = int(lane.source_audio.shape[0])
            in_frame = max(0, min(int(source_in_frame), total))
            out_frame = max(in_frame, min(int(source_out_frame), total))
            length = out_frame - in_frame
            if length <= 0:
                return None
            return _slice_stereo_padded(
                lane.source_audio,
                in_frame,
                out_frame,
                in_frame,
                length,
            )

    # -----------------------------------------------------------------------
    # Master Controls & Transport
    # -----------------------------------------------------------------------

    def set_mono_club_check(self, enabled: bool) -> None:
        self._require_open()
        self._mono_club_check = bool(enabled)
        self._engine.set_mono_club_check(self._mono_club_check)

    def set_master_gain_db(self, gain_db: float) -> None:
        self._require_open()
        if (
            isinstance(gain_db, bool)
            or not isinstance(gain_db, (int, float))
            or not math.isfinite(gain_db)
            or not (MIN_GAIN_DB <= gain_db <= MAX_GAIN_DB)
        ):
            raise ContractValidationError(
                f"master_gain_db must be in [{MIN_GAIN_DB}, {MAX_GAIN_DB}], got {gain_db!r}."
            )
        self._master_gain_db = float(gain_db)
        self._engine.set_master_gain_db(self._master_gain_db)

    def set_vocal_pocket_thresholds_db(self, threshold_db: float, full_db: float) -> None:
        self._require_open()
        if isinstance(threshold_db, bool) or not isinstance(threshold_db, (int, float)):
            raise ContractValidationError(
                f"threshold_db must be a finite number, got {threshold_db!r}."
            )
        if isinstance(full_db, bool) or not isinstance(full_db, (int, float)):
            raise ContractValidationError(f"full_db must be a finite number, got {full_db!r}.")
        try:
            self._engine.set_vocal_pocket_thresholds_db(threshold_db, full_db)
        except ValueError as err:
            raise ContractValidationError(str(err)) from err

    def play(self) -> None:
        self._require_open()
        self._playing = True
        self._engine.set_playing(True)

    def pause(self) -> None:
        self._require_open()
        self._playing = False
        self._engine.set_playing(False)

    def seek(self, timeline_frame: int) -> None:
        """Seek transport and atomically re-prime every lane's ring buffer at timeline_frame."""
        self._require_open()
        if (
            isinstance(timeline_frame, bool)
            or not isinstance(timeline_frame, int)
            or (timeline_frame < 0)
        ):
            raise ContractValidationError(
                f"timeline_frame must be a non-negative int, got {timeline_frame!r}."
            )

        with self._seek_lock:
            try:
                self._engine.seek(timeline_frame)
            except (ValueError, RuntimeError) as err:
                raise AudioProcessingError(
                    f"Failed to seek mixer to timeline frame {timeline_frame}: {err}"
                ) from err
            seek_gen = self._engine.seek_generation
            with self._lanes_lock:
                lanes = list(self._lanes.values())

            prefill_len = self._initial_prefill_frames()
            first_error: AudioProcessingError | None = None
            for lane in lanes:
                with lane.lock:
                    if lane.removed or lane.faulted:
                        continue
                    lane.seek_generation = seek_gen
                    lane.pending_source_reset = True
                    lane.pending_source_reset_counts_swap = False
                    try:
                        if lane.preview_stream is not None:
                            lane.preview_stream.seek(timeline_frame)
                        prefill = self._read_lane_audio_locked(lane, timeline_frame, prefill_len)
                        swapped, written, _ = self._engine.swap_lane_ring_source(
                            lane.slot_index,
                            prefill,
                            timeline_frame,
                            is_offline_master=(
                                lane.stretch_mode is StretchQualityMode.OFFLINE_MASTER
                            ),
                            expected_seek_generation=seek_gen,
                        )
                    except AudioProcessingError as err:
                        if first_error is None:
                            first_error = err
                        continue
                    except (ValueError, RuntimeError) as err:
                        wrapped = AudioProcessingError(
                            f"Failed to seek lane {lane.lane_id!r} to timeline frame "
                            f"{timeline_frame}: {err}"
                        )
                        wrapped.__cause__ = err
                        if first_error is None:
                            first_error = wrapped
                        continue
                    if swapped:
                        lane.feeder_timeline_frame = timeline_frame + written
                        lane.pending_source_reset = False
                        if lane.pending_initial_activation:
                            lane.pending_initial_activation = False
                            self._publish_lane_config(lane, active=True, reset_dsp=True)
            if first_error is not None:
                raise first_error

    # -----------------------------------------------------------------------
    # Feeder Thread & Deterministic Stepper
    # -----------------------------------------------------------------------

    def step_feeder(self, *, max_chunks_per_lane: int = 8) -> int:
        """Synchronously apply pending atomic swaps and refill lane SPSC ring buffers."""
        self._require_open()
        with self._lanes_lock:
            lanes = list(self._lanes.values())

        total_pushed = 0
        first_error: AudioProcessingError | None = None
        for lane in lanes:
            with lane.lock:
                if lane.removed or lane.faulted:
                    continue
                try:
                    total_pushed += self._step_lane_locked(lane, max_chunks_per_lane)
                except AudioProcessingError as err:
                    if first_error is None:
                        first_error = err
        if first_error is not None:
            raise first_error
        return total_pushed

    def start_feeder(self) -> None:
        """Start the background feeder thread reading numpy.memmap -> SPSC ring buffers."""
        with self._feeder_lock:
            self._require_open()
            if self._feeder_thread is not None and self._feeder_thread.is_alive():
                return
            self._feeder_stop.clear()
            thread = threading.Thread(
                target=self._feeder_loop,
                name="mashup-memmap-feeder",
                daemon=True,
            )
            self._feeder_thread = thread
            thread.start()

    def stop_feeder(self) -> None:
        """Stop and join the background feeder thread cleanly."""
        with self._feeder_lock:
            thread = self._feeder_thread
            if thread is None:
                return
            self._feeder_stop.set()
        if thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        with self._feeder_lock:
            if self._feeder_thread is thread and not thread.is_alive():
                self._feeder_thread = None

    def _feeder_loop(self) -> None:
        while not self._feeder_stop.is_set() and not self._closed:
            pushed = self._step_lanes_for_background_feeder(max_chunks_per_lane=4)
            if pushed == 0:
                self._feeder_stop.wait(self._feeder_poll_interval_s)

    # -----------------------------------------------------------------------
    # PortAudio Hardware Output & Headless Native Callback Execution
    # -----------------------------------------------------------------------

    def start_audio_stream(
        self,
        *,
        device_index: int | None = None,
        frames_per_buffer: int = 256,
        suggested_latency: float | None = None,
    ) -> None:
        """Open and start the real-time PortAudio output stream."""
        self._require_open()
        try:
            self._engine.start_stream(
                device_index=device_index,
                frames_per_buffer=frames_per_buffer,
                suggested_latency=suggested_latency,
            )
        except (RuntimeError, ValueError) as err:
            raise AudioProcessingError(f"Failed to start PortAudio stream: {err}") from err

    def stop_audio_stream(self) -> None:
        self._engine.stop_stream()

    def start_headless_stream(
        self,
        *,
        frames_per_buffer: int = 256,
        realtime_pacing: bool = False,
        capture_output: bool = True,
    ) -> None:
        """Start a native C++ thread driving pa_stream_callback without audio hardware."""
        self._require_open()
        try:
            self._engine.start_headless_stream(
                frames_per_buffer=frames_per_buffer,
                realtime_pacing=realtime_pacing,
                capture_output=capture_output,
            )
        except (RuntimeError, ValueError) as err:
            raise AudioProcessingError(f"Failed to start headless stream: {err}") from err

    def stop_headless_stream(self) -> None:
        self._engine.stop_headless_stream()

    def read_headless_capture(self, max_frames: int) -> NDArray[np.float32]:
        self._require_open()
        if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 0:
            raise ContractValidationError(
                f"max_frames must be a non-negative int, got {max_frames!r}."
            )
        return self._engine.read_headless_capture(max_frames)

    def render_block(self, frames: int) -> NDArray[np.float32]:
        """Synchronously invoke the C++ pa_stream_callback for `frames` stereo frames."""
        self._require_open()
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 0:
            raise ContractValidationError(f"frames must be a non-negative int, got {frames!r}.")
        return self._engine.render_callback_block(frames)

    def close(self) -> None:
        """Stop all threads/streams and release resources idempotently."""
        with self._lanes_lock, self._feeder_lock:
            if self._closed:
                return
            self._closed = True
            self._feeder_stop.set()
        self.stop_feeder()
        with self._feeder_lock:
            lingering_feeder = self._feeder_thread
        if (
            lingering_feeder is not None
            and lingering_feeder.is_alive()
            and lingering_feeder is not threading.current_thread()
        ):
            lingering_feeder.join()
            with self._feeder_lock:
                if self._feeder_thread is lingering_feeder and not lingering_feeder.is_alive():
                    self._feeder_thread = None
        self._engine.stop_headless_stream()
        self._engine.stop_stream()
        with self._executor_lock:
            self._executor_closed = True
        self._offline_executor.shutdown(wait=True, cancel_futures=True)
        with self._lanes_lock:
            for lane in self._lanes.values():
                with lane.lock:
                    lane.removed = True
                    lane.render_revision += 1
                    stale_pending = lane.pending_offline_swap
                    active_offline_audio = lane.offline_audio
                    active_offline_path = lane.offline_memmap_path
                    active_offline_owned_file = lane.offline_memmap_owned
                    active_offline_owned_handle = lane.offline_memmap_owned_handle
                    source_audio = lane.source_audio
                    source_owned_handle = lane.source_memmap_owned
                    lane.pending_offline_swap = None
                    lane.pending_source_reset = False
                    lane.pending_initial_activation = False
                    lane.offline_audio = None
                    lane.offline_memmap_path = None
                    lane.offline_memmap_owned = False
                    lane.offline_memmap_owned_handle = False
                    lane.source_memmap_owned = False
                    lane.preview_stream = None
                    if stale_pending is not None:
                        self._release_memmap_and_prune(
                            stale_pending.audio,
                            stale_pending.memmap_path,
                            owned_cache_file=stale_pending.owned_cache_file,
                            owned_mmap_handle=stale_pending.owned_mmap_handle,
                        )
                    # Release OS mmap handles on close and clean up ephemeral owned cache files
                    # while preserving persistent or caller-owned files on disk.
                    if active_offline_owned_file or active_offline_owned_handle:
                        self._release_memmap_and_prune(
                            active_offline_audio,
                            active_offline_path,
                            owned_cache_file=active_offline_owned_file,
                            owned_mmap_handle=active_offline_owned_handle,
                        )
                    if source_owned_handle:
                        self._close_memmap_handle(source_audio)
            self._lanes.clear()

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # -----------------------------------------------------------------------
    # Private Helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _is_lane_removed_locked(lane: _ManagedLane) -> bool:
        return lane.removed

    def _is_closed(self) -> bool:
        return self._closed

    @classmethod
    def _defer_close_memmap_after_futures(
        cls,
        futures: Sequence[concurrent.futures.Future[None]],
        audio: NDArray[np.float32] | None,
    ) -> None:
        if not isinstance(audio, np.memmap):
            return
        pending = [fut for fut in futures if not fut.done()]
        if not pending:
            cls._close_memmap_handle(audio)
            return

        remaining_lock = threading.Lock()
        remaining = [len(pending)]

        def _on_done(_fut: concurrent.futures.Future[None]) -> None:
            close_now = False
            with remaining_lock:
                remaining[0] -= 1
                if remaining[0] == 0:
                    close_now = True
            if close_now:
                cls._close_memmap_handle(audio)

        for fut in pending:
            fut.add_done_callback(_on_done)

    @staticmethod
    def _fingerprint_source_slice(
        source_audio: NDArray[np.float32],
        source_in: int,
        source_out: int,
    ) -> str:
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(
            f"{source_audio.shape}:{source_audio.dtype}:{source_in}:{source_out}:".encode()
        )
        if (
            isinstance(source_audio, np.memmap)
            and source_audio.filename
            and not isinstance(source_audio.base, np.ndarray)
            and getattr(source_audio, "mode", None) == "r"
            and source_audio.flags.c_contiguous
        ):
            try:
                st = os.stat(source_audio.filename)
                offset = int(getattr(source_audio, "offset", 0))
                hasher.update(
                    f"mmap:{Path(source_audio.filename).resolve()}:"
                    f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:"
                    f"{st.st_ctime_ns}:{offset}:{source_audio.strides}".encode()
                )
                return hasher.hexdigest()
            except OSError:
                pass
        length = max(0, source_out - source_in)
        if length <= 0:
            return hasher.hexdigest()
        sliced = source_audio[source_in:source_out]
        if sliced.size <= 0:
            return hasher.hexdigest()
        if sliced.flags.c_contiguous:
            mv = memoryview(sliced).cast("B")
            chunk_bytes = 1_048_576
            total_bytes = len(mv)
            for pos in range(0, total_bytes, chunk_bytes):
                hasher.update(mv[pos : pos + chunk_bytes])
        else:
            chunk_frames = 65_536
            slice_frames = int(sliced.shape[0])
            for pos in range(0, slice_frames, chunk_frames):
                chunk = np.ascontiguousarray(sliced[pos : pos + chunk_frames])
                hasher.update(memoryview(chunk).cast("B"))
        return hasher.hexdigest()

    def _compute_offline_cache_path(
        self,
        *,
        slot_index: int,
        revision: int,
        source_fingerprint: str,
        source_in: int,
        source_out: int,
        sample_rate_hz: int,
        time_map: tuple[WarpAnchor, ...],
        pitch_shift: PitchShiftSpec,
    ) -> Path | None:
        if self._cache_dir is None:
            return None
        key_seed = (
            f"v2:{source_fingerprint}:{source_in}:{source_out}:{sample_rate_hz}:"
            f"{[(a.source_frame, a.target_frame) for a in time_map]}:"
            f"{pitch_shift.semitone_interval}:{pitch_shift.micro_tuning_cents:.6f}:"
            f"{pitch_shift.formant_preserve}:{pitch_shift.formant_base_hz:.6f}:"
            f"{pitch_shift.tonality_limit_hz:.6f}"
        ).encode()
        digest = hashlib.sha256(key_seed).hexdigest()[:20]
        if self._persistent_cache:
            return self._cache_dir / f"offline_slot_{digest}.f32"
        nonce = _next_cache_nonce()
        return (
            self._cache_dir
            / f"offline_slot{slot_index}_p{os.getpid()}_r{revision}_n{nonce}_{digest}.f32"
        )

    def _record_offline_render_error(
        self,
        lane: _ManagedLane,
        revision: int,
        err: BaseException,
    ) -> None:
        wrapped = (
            err
            if isinstance(err, AudioProcessingError)
            else AudioProcessingError(
                f"Offline stretch render failed for lane {lane.lane_id!r}: {err}"
            )
        )
        if wrapped is not err:
            wrapped.__cause__ = err
        should_notify = False
        with lane.lock:
            if not self._closed and not lane.removed and revision == lane.render_revision:
                lane.offline_render_error = str(wrapped)
                should_notify = True
        if should_notify:
            with self._offline_errors_lock:
                self._offline_render_errors[lane.lane_id] = wrapped
                self._last_offline_render_error = wrapped
            logger.warning("Offline stretch failed for lane %r: %s", lane.lane_id, wrapped)
            cb = self._on_offline_render_error
            if cb is not None:
                with contextlib.suppress(Exception):
                    cb(lane.lane_id, wrapped)

    @staticmethod
    def _close_memmap_handle(audio: NDArray[np.float32] | None) -> None:
        if isinstance(audio, np.memmap):
            mm = getattr(audio, "_mmap", None)
            close_fn = getattr(mm, "close", None)
            if callable(close_fn):
                with contextlib.suppress(OSError, BufferError, ValueError):
                    close_fn()

    @staticmethod
    def _best_effort_unlink_cache_file(path: Path | None, *, owned: bool) -> None:
        if not owned or path is None:
            return
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)

    @classmethod
    def _release_memmap_and_prune(
        cls,
        audio: NDArray[np.float32] | None,
        path: Path | None,
        *,
        owned_cache_file: bool,
        owned_mmap_handle: bool,
    ) -> None:
        if owned_mmap_handle or owned_cache_file:
            cls._close_memmap_handle(audio)
        cls._best_effort_unlink_cache_file(path, owned=owned_cache_file)

    def _fault_lane_locked(self, lane: _ManagedLane, err: AudioProcessingError) -> None:
        lane.faulted = True
        lane.fault_error = str(err)
        stale_pending = lane.pending_offline_swap
        stale_offline_audio = lane.offline_audio
        stale_offline_path = lane.offline_memmap_path
        stale_offline_owned = lane.offline_memmap_owned
        stale_offline_owned_handle = lane.offline_memmap_owned_handle
        lane.pending_offline_swap = None
        lane.pending_source_reset = False
        lane.pending_source_reset_counts_swap = False
        lane.pending_initial_activation = False
        lane.offline_audio = None
        lane.offline_memmap_path = None
        lane.offline_memmap_owned = False
        lane.offline_memmap_owned_handle = False
        lane.preview_stream = None
        self._publish_lane_config(lane, active=False, reset_dsp=True)
        if stale_pending is not None:
            self._release_memmap_and_prune(
                stale_pending.audio,
                stale_pending.memmap_path,
                owned_cache_file=stale_pending.owned_cache_file,
                owned_mmap_handle=stale_pending.owned_mmap_handle,
            )
        if stale_offline_owned or stale_offline_owned_handle:
            self._release_memmap_and_prune(
                stale_offline_audio,
                stale_offline_path,
                owned_cache_file=stale_offline_owned,
                owned_mmap_handle=stale_offline_owned_handle,
            )
        with self._feeder_errors_lock:
            self._feeder_errors[lane.lane_id] = err
            self._last_feeder_error = err

    def _step_lane_locked(self, lane: _ManagedLane, max_chunks_per_lane: int) -> int:
        if lane.removed or lane.faulted:
            return 0
        try:
            if lane.pending_offline_swap is not None:
                self._try_apply_pending_offline_swap_locked(lane)
            if lane.pending_source_reset:
                self._try_apply_pending_source_reset_locked(lane)
            if lane.pending_source_reset or lane.pending_initial_activation:
                # Wait for pending seek/reset swap to succeed before pushing any frames.
                return 0

            engine_seek_gen = self._engine.seek_generation
            if lane.seek_generation != engine_seek_gen:
                # A seek is actively propagating across lanes; avoid pushing pre-seek frames.
                return 0

            lane_pushed = 0
            for _ in range(max_chunks_per_lane):
                if self._engine.seek_generation != lane.seek_generation:
                    break
                avail_write = self._engine.lane_available_write(lane.slot_index)
                if avail_write < self._feeder_chunk_frames:
                    break
                chunk_len = min(avail_write, self._feeder_chunk_frames)
                chunk = self._read_lane_audio_locked(lane, lane.feeder_timeline_frame, chunk_len)
                if self._engine.seek_generation != lane.seek_generation:
                    break
                written = self._engine.push_lane_frames(lane.slot_index, chunk)
                lane.feeder_timeline_frame += written
                lane_pushed += written
                if written < chunk_len:
                    break
            return lane_pushed
        except AudioProcessingError:
            raise
        except OSError as err:
            raise AudioProcessingError(
                f"Feeder I/O failed for lane {lane.lane_id!r}: {err}"
            ) from err
        except (ValueError, RuntimeError) as err:
            raise AudioProcessingError(f"Feeder failed for lane {lane.lane_id!r}: {err}") from err

    def _step_lanes_for_background_feeder(self, *, max_chunks_per_lane: int) -> int:
        if self._is_closed():
            return 0
        with self._lanes_lock:
            lanes = list(self._lanes.values())

        total_pushed = 0
        for lane in lanes:
            if self._is_closed() or self._feeder_stop.is_set():
                break
            with lane.lock:
                if self._is_closed() or lane.removed or lane.faulted:
                    continue
                try:
                    total_pushed += self._step_lane_locked(lane, max_chunks_per_lane)
                except AudioProcessingError as err:
                    if self._is_closed():
                        continue
                    self._fault_lane_locked(lane, err)
                except OSError as err:
                    if self._is_closed():
                        continue
                    wrapped = AudioProcessingError(
                        f"Feeder I/O failed for lane {lane.lane_id!r}: {err}"
                    )
                    wrapped.__cause__ = err
                    self._fault_lane_locked(lane, wrapped)
                except Exception as err:
                    if self._is_closed():
                        continue
                    wrapped = AudioProcessingError(
                        f"Unexpected feeder failure for lane {lane.lane_id!r}: {err}"
                    )
                    wrapped.__cause__ = err
                    self._fault_lane_locked(lane, wrapped)
        return total_pushed

    def _get_lane(self, lane_id: str) -> _ManagedLane:
        with self._lanes_lock:
            lane = self._lanes.get(lane_id)
        if lane is None:
            raise KeyError(f"Unknown lane_id: {lane_id!r}.")
        return lane

    def _initial_prefill_frames(self) -> int:
        return min(self._ring_buffer_frames // 2, max(self._feeder_chunk_frames * 2, 1024))

    def _publish_lane_config(
        self,
        lane: _ManagedLane,
        *,
        active: bool,
        reset_dsp: bool,
    ) -> None:
        iso = lane.isolator
        self._engine.configure_lane(
            lane_index=lane.slot_index,
            active=active,
            gain_db=lane.gain_db,
            muted=lane.muted,
            solo=lane.solo,
            is_vocal_sidechain=lane.is_vocal_sidechain,
            low_gain_db=iso.low_gain_db,
            mid_gain_db=iso.mid_gain_db,
            high_gain_db=iso.high_gain_db,
            low_kill=iso.low_kill,
            mid_kill=iso.mid_kill,
            high_kill=iso.high_kill,
            low_crossover_hz=iso.low_crossover_hz,
            high_crossover_hz=iso.high_crossover_hz,
            hpf_enabled=iso.high_pass_enabled,
            hpf_hz=iso.high_pass_hz,
            vocal_pocket_carve_db=iso.vocal_pocket_carve_db,
            reset_dsp=reset_dsp,
        )

    def _read_lane_audio_locked(
        self,
        lane: _ManagedLane,
        timeline_frame: int,
        num_frames: int,
    ) -> NDArray[np.float32]:
        if lane.offline_audio is not None:
            return _slice_stereo_padded(
                lane.offline_audio,
                0,
                int(lane.offline_audio.shape[0]),
                timeline_frame - lane.timeline_offset_frames,
                num_frames,
            )
        if lane.preview_stream is not None:
            return lane.preview_stream.read_frames(timeline_frame, num_frames)
        # Unstretched direct read from source numpy.memmap
        return _slice_stereo_padded(
            lane.source_audio,
            lane.source_in_frame,
            lane.source_out_frame,
            lane.source_in_frame + (timeline_frame - lane.timeline_offset_frames),
            num_frames,
        )

    def _try_apply_pending_source_reset_locked(self, lane: _ManagedLane) -> bool:
        if lane.removed or lane.faulted:
            return False
        try:
            telem = self._engine.telemetry()
            playhead = telem["playhead_frame"]
            seek_gen = telem["seek_generation"]
            prefill_len = self._initial_prefill_frames()
            if lane.preview_stream is not None:
                lane.preview_stream.seek(playhead)
            prefill = self._read_lane_audio_locked(lane, playhead, prefill_len)
            swapped, written, _ = self._engine.swap_lane_ring_source(
                lane.slot_index,
                prefill,
                playhead,
                is_offline_master=lane.stretch_mode is StretchQualityMode.OFFLINE_MASTER,
                expected_seek_generation=seek_gen,
            )
        except AudioProcessingError:
            raise
        except (ValueError, RuntimeError) as err:
            raise AudioProcessingError(
                f"Failed to reset audio source for lane {lane.lane_id!r}: {err}"
            ) from err
        if swapped:
            lane.feeder_timeline_frame = playhead + written
            lane.seek_generation = seek_gen
            lane.pending_source_reset = False
            if lane.pending_source_reset_counts_swap:
                lane.swap_count += 1
                lane.pending_source_reset_counts_swap = False
            if lane.pending_initial_activation:
                lane.pending_initial_activation = False
                self._publish_lane_config(lane, active=True, reset_dsp=True)
        return swapped

    def _try_apply_pending_offline_swap_locked(self, lane: _ManagedLane) -> bool:
        pending = lane.pending_offline_swap
        if pending is None:
            return False
        if lane.removed or lane.faulted or pending.revision != lane.render_revision:
            lane.pending_offline_swap = None
            self._release_memmap_and_prune(
                pending.audio,
                pending.memmap_path,
                owned_cache_file=pending.owned_cache_file,
                owned_mmap_handle=pending.owned_mmap_handle,
            )
            return False

        try:
            telem = self._engine.telemetry()
            playhead = telem["playhead_frame"]
            seek_gen = telem["seek_generation"]
            prefill_len = self._initial_prefill_frames()
            prefill = _slice_stereo_padded(
                pending.audio,
                0,
                int(pending.audio.shape[0]),
                playhead - lane.timeline_offset_frames,
                prefill_len,
            )
            swapped, written, _ = self._engine.swap_lane_ring_source(
                lane.slot_index,
                prefill,
                playhead,
                is_offline_master=True,
                expected_seek_generation=seek_gen,
            )
        except AudioProcessingError:
            raise
        except (ValueError, RuntimeError) as err:
            raise AudioProcessingError(
                f"Failed to swap offline buffer for lane {lane.lane_id!r}: {err}"
            ) from err
        if not swapped:
            return False

        prev_audio = lane.offline_audio
        prev_path = lane.offline_memmap_path
        prev_owned = lane.offline_memmap_owned
        prev_owned_handle = lane.offline_memmap_owned_handle

        lane.offline_audio = pending.audio
        lane.offline_memmap_path = pending.memmap_path
        lane.offline_memmap_owned = pending.owned_cache_file
        lane.offline_memmap_owned_handle = pending.owned_mmap_handle
        lane.offline_render_error = None
        with self._offline_errors_lock:
            self._offline_render_errors.pop(lane.lane_id, None)
        lane.preview_stream = None
        lane.stretch_mode = StretchQualityMode.OFFLINE_MASTER
        lane.active_render_revision = pending.revision
        lane.pending_offline_swap = None
        lane.pending_source_reset = False
        lane.pending_source_reset_counts_swap = False
        lane.seek_generation = seek_gen
        lane.feeder_timeline_frame = playhead + written
        lane.swap_count += 1
        if lane.pending_initial_activation:
            lane.pending_initial_activation = False
            self._publish_lane_config(lane, active=True, reset_dsp=True)

        if (prev_owned or prev_owned_handle) and prev_audio is not pending.audio:
            self._release_memmap_and_prune(
                prev_audio,
                prev_path,
                owned_cache_file=prev_owned and prev_path != pending.memmap_path,
                owned_mmap_handle=prev_owned_handle,
            )
        return True

    def _dispatch_offline_render_locked(self, lane: _ManagedLane) -> None:
        revision = lane.render_revision
        source_audio = lane.source_audio
        source_in = lane.source_in_frame
        source_out = lane.source_out_frame
        time_map = lane.time_map
        pitch_shift = lane.pitch_shift
        sample_rate_hz = self._sample_rate_hz
        slot_index = lane.slot_index
        persistent_cache = self._persistent_cache
        has_cache_dir = self._cache_dir is not None

        expected_frames = _TimeMapEvaluator(source_out - source_in, time_map).total_output_frames

        def _worker() -> None:
            if self._closed:
                return
            wrote_cache_file = False
            out_path: Path | None = None
            try:
                if has_cache_dir:
                    source_fp = self._fingerprint_source_slice(source_audio, source_in, source_out)
                    out_path = self._compute_offline_cache_path(
                        slot_index=slot_index,
                        revision=revision,
                        source_fingerprint=source_fp,
                        source_in=source_in,
                        source_out=source_out,
                        sample_rate_hz=sample_rate_hz,
                        time_map=time_map,
                        pitch_shift=pitch_shift,
                    )
                reused_buf: NDArray[np.float32] | None = None
                if persistent_cache and out_path is not None and out_path.is_file():
                    candidate_mm: np.memmap[tuple[int, ...], np.dtype[np.float32]] | None = None
                    with contextlib.suppress(CacheIntegrityError, OSError):
                        candidate_mm = open_stem_memmap(out_path, channels=2)
                    if (
                        candidate_mm is not None
                        and candidate_mm.shape == (expected_frames, 2)
                        and _is_finite_chunked(candidate_mm)
                    ):
                        reused_buf = candidate_mm
                    else:
                        self._close_memmap_handle(candidate_mm)

                target_buf: NDArray[np.float32] | None = None
                owned_cache_file = False
                owned_mmap_handle = False

                if reused_buf is not None:
                    target_buf = reused_buf
                    owned_cache_file = False
                    owned_mmap_handle = True
                else:
                    clip_slice = _slice_stereo_padded(
                        source_audio,
                        source_in,
                        source_out,
                        source_in,
                        source_out - source_in,
                    )
                    rendered = self._offline_stretcher.process_offline(
                        clip_slice,
                        sample_rate_hz,
                        time_map=time_map,
                        pitch_shift=pitch_shift,
                    )
                    rendered_stereo = _to_stereo_f32(rendered)

                    with lane.lock:
                        if (
                            self._closed
                            or lane.removed
                            or lane.faulted
                            or revision != lane.render_revision
                        ):
                            return

                    if out_path is not None and rendered_stereo.shape[0] > 0:
                        try:
                            write_stem_memmap(out_path, rendered_stereo, ensure_stereo=True)
                            wrote_cache_file = not persistent_cache
                        except AudioProcessingError as write_err:
                            # On Windows, replacing an already-mapped shared persistent cache
                            # target raises PermissionError. If the content-addressed target
                            # already exists and matches expected shape, reuse it cleanly.
                            if (
                                persistent_cache
                                and isinstance(write_err.__cause__, PermissionError)
                                and out_path.is_file()
                            ):
                                existing_mm: (
                                    np.memmap[tuple[int, ...], np.dtype[np.float32]] | None
                                ) = None
                                with contextlib.suppress(CacheIntegrityError, OSError):
                                    existing_mm = open_stem_memmap(out_path, channels=2)
                                if (
                                    existing_mm is not None
                                    and existing_mm.shape == rendered_stereo.shape
                                    and _is_finite_chunked(existing_mm)
                                ):
                                    target_buf = existing_mm
                                    owned_cache_file = False
                                    owned_mmap_handle = True
                                else:
                                    self._close_memmap_handle(existing_mm)
                                    raise
                            else:
                                raise

                    with lane.lock:
                        if (
                            self._closed
                            or lane.removed
                            or lane.faulted
                            or revision != lane.render_revision
                        ):
                            if target_buf is not None:
                                self._release_memmap_and_prune(
                                    target_buf,
                                    out_path,
                                    owned_cache_file=owned_cache_file,
                                    owned_mmap_handle=owned_mmap_handle,
                                )
                            else:
                                self._best_effort_unlink_cache_file(
                                    out_path, owned=wrote_cache_file
                                )
                            return

                    if target_buf is None:
                        if out_path is not None and rendered_stereo.shape[0] > 0:
                            try:
                                target_buf = open_stem_memmap(out_path, channels=2)
                            except BaseException:
                                self._best_effort_unlink_cache_file(
                                    out_path, owned=wrote_cache_file
                                )
                                raise
                            owned_cache_file = not persistent_cache
                            owned_mmap_handle = True
                        else:
                            target_buf = rendered_stereo
                            owned_cache_file = False
                            owned_mmap_handle = False

                with lane.lock:
                    if (
                        self._closed
                        or lane.removed
                        or lane.faulted
                        or revision != lane.render_revision
                    ):
                        self._release_memmap_and_prune(
                            target_buf,
                            out_path,
                            owned_cache_file=owned_cache_file,
                            owned_mmap_handle=owned_mmap_handle,
                        )
                        return
                    prev_pending = lane.pending_offline_swap
                    lane.pending_offline_swap = _PendingOfflineSwap(
                        revision=revision,
                        audio=target_buf,
                        memmap_path=out_path if owned_mmap_handle else None,
                        owned_cache_file=owned_cache_file,
                        owned_mmap_handle=owned_mmap_handle,
                    )
                    wrote_cache_file = False
                    if prev_pending is not None:
                        self._release_memmap_and_prune(
                            prev_pending.audio,
                            prev_pending.memmap_path,
                            owned_cache_file=prev_pending.owned_cache_file,
                            owned_mmap_handle=prev_pending.owned_mmap_handle,
                        )
                    # If no background feeder thread is running, execute the atomic ring swap
                    # immediately so headless callers observe completion as soon as the worker
                    # ends.
                    if not self.is_feeder_running:
                        try:
                            self._try_apply_pending_offline_swap_locked(lane)
                        except Exception:
                            failed_pending = lane.pending_offline_swap
                            lane.pending_offline_swap = None
                            if failed_pending is not None:
                                self._release_memmap_and_prune(
                                    failed_pending.audio,
                                    failed_pending.memmap_path,
                                    owned_cache_file=failed_pending.owned_cache_file,
                                    owned_mmap_handle=failed_pending.owned_mmap_handle,
                                )
                            raise
            except Exception as err:
                self._best_effort_unlink_cache_file(out_path, owned=wrote_cache_file)
                self._record_offline_render_error(lane, revision, err)

        lane.inflight_offline_futures = {f for f in lane.inflight_offline_futures if not f.done()}
        with self._executor_lock:
            if self._closed or self._executor_closed:
                raise AudioProcessingError("MashupMixer is already closed.")
            fut = self._offline_executor.submit(_worker)
        lane.offline_future = fut
        lane.inflight_offline_futures.add(fut)


__all__ = [
    "DEFAULT_FEEDER_CHUNK_FRAMES",
    "DEFAULT_FEEDER_POLL_INTERVAL_S",
    "DEFAULT_MAX_LANES",
    "DEFAULT_OFFLINE_WORKERS",
    "DEFAULT_RING_BUFFER_FRAMES",
    "DEFAULT_SMOOTHING_MS",
    "VOCAL_SIDECHAIN_KINDS",
    "VOCAL_STEM_KINDS",
    "AudioDeviceInfo",
    "LaneStatus",
    "LivePreviewStream",
    "MashupMixer",
    "MixerTelemetry",
    "list_audio_devices",
    "open_stem_memmap",
    "write_stem_memmap",
]
