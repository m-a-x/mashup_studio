"""Type stubs for the compiled C++17 nanobind + PortAudio real-time mixer extension."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

CXX_STANDARD: int
CACHE_LINE_SIZE: int
MAX_LANES: int
MAX_CALLBACK_FRAMES: int
PORTAUDIO_VERSION: int
PORTAUDIO_VERSION_TEXT: str
PULSEAUDIO_DEVICE_INDEX: int
BUILD_OPTIMIZED: bool
OPTIMIZATION_FLAG: str

class HostApiDict(TypedDict):
    index: int
    type_id: int
    name: str
    device_count: int
    default_output_device: int
    is_default: bool
    low_latency_priority: int

class AudioDeviceDict(TypedDict):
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

class SpscLayoutDict(TypedDict):
    alignment: int
    size: int
    write_index_offset: int
    read_index_offset: int
    capacity_offset: int
    write_index_addr: int
    read_index_addr: int
    lock_free: bool

class EngineRingLayoutDict(TypedDict):
    alignment: int
    lane_alignment: int
    write_index_offset: int
    read_index_offset: int
    capacity_offset: int
    write_index_addr: int
    read_index_addr: int
    lock_free: bool

class TelemetryDict(TypedDict):
    playhead_frame: int
    seek_generation: int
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

class LaneSourceInfoDict(TypedDict):
    producer_active_ring: int
    producer_source_generation: int
    consumer_source_generation: int
    consumer_is_offline_master: bool
    available_read: int
    available_write: int
    consumer_busy_mask: int

def probe_denormal_flush(
    subnormal_value: float = 1e-40,
) -> tuple[float, float, bool, bool]: ...
def probe_denormal_flush_double(
    subnormal_value: float = 1e-315,
) -> tuple[float, float, bool, bool]: ...
def list_host_apis() -> list[HostApiDict]: ...
def list_audio_devices() -> list[AudioDeviceDict]: ...

class SpscRingBuffer:
    def __init__(self, capacity_frames: int = 4096) -> None: ...
    def push(self, audio: NDArray[np.float32]) -> int: ...
    def pop(self, max_frames: int) -> NDArray[np.float32]: ...
    @property
    def capacity(self) -> int: ...
    @property
    def available_read(self) -> int: ...
    @property
    def available_write(self) -> int: ...
    def layout_info(self) -> SpscLayoutDict: ...

class RealtimeMixerEngine:
    def __init__(
        self,
        sample_rate_hz: int = 48000,
        ring_buffer_frames: int = 4096,
        smoothing_ms: float = 7.5,
        max_lanes: int = 32,
    ) -> None: ...
    def configure_lane(
        self,
        lane_index: int,
        active: bool,
        gain_db: float = 0.0,
        muted: bool = False,
        solo: bool = False,
        is_vocal_sidechain: bool = False,
        low_gain_db: float = 0.0,
        mid_gain_db: float = 0.0,
        high_gain_db: float = 0.0,
        low_kill: bool = False,
        mid_kill: bool = False,
        high_kill: bool = False,
        low_crossover_hz: float = 246.0,
        high_crossover_hz: float = 2500.0,
        hpf_enabled: bool = False,
        hpf_hz: float = 100.0,
        vocal_pocket_carve_db: float = 0.0,
        reset_dsp: bool = False,
    ) -> None: ...
    def set_playing(self, playing: bool) -> None: ...
    def set_mono_club_check(self, enabled: bool) -> None: ...
    def set_master_gain_db(self, gain_db: float) -> None: ...
    def set_vocal_pocket_thresholds_db(
        self,
        threshold_db: float,
        full_db: float,
    ) -> None: ...
    def seek(self, timeline_frame: int) -> None: ...
    @property
    def seek_generation(self) -> int: ...
    def push_lane_frames(self, lane_index: int, audio: NDArray[np.float32]) -> int: ...
    def swap_lane_ring_source(
        self,
        lane_index: int,
        prefill_audio: NDArray[np.float32],
        start_timeline_frame: int,
        is_offline_master: bool = True,
        expected_seek_generation: int | None = None,
    ) -> tuple[bool, int, int]: ...
    def lane_available_read(self, lane_index: int) -> int: ...
    def lane_available_write(self, lane_index: int) -> int: ...
    def lane_source_info(self, lane_index: int) -> LaneSourceInfoDict: ...
    def start_stream(
        self,
        device_index: int | None = None,
        frames_per_buffer: int = 256,
        suggested_latency: float | None = None,
    ) -> None: ...
    def stop_stream(self) -> None: ...
    @property
    def is_stream_active(self) -> bool: ...
    def render_callback_block(self, frames: int) -> NDArray[np.float32]: ...
    def start_headless_stream(
        self,
        frames_per_buffer: int = 256,
        realtime_pacing: bool = False,
        capture_output: bool = True,
    ) -> None: ...
    def stop_headless_stream(self) -> None: ...
    @property
    def is_headless_running(self) -> bool: ...
    def read_headless_capture(self, max_frames: int) -> NDArray[np.float32]: ...
    @property
    def sample_rate_hz(self) -> int: ...
    @property
    def ring_buffer_frames(self) -> int: ...
    @property
    def smoothing_ms(self) -> float: ...
    @property
    def smooth_samples(self) -> int: ...
    @property
    def max_lanes(self) -> int: ...
    def telemetry(self) -> TelemetryDict: ...
    def ring_layout_info(self) -> EngineRingLayoutDict: ...
