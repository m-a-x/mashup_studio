"""Type stubs for the compiled C++17 nanobind Signalsmith Stretch extension."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

SIGNALSMITH_STRETCH_VERSION: tuple[int, int, int]
BUILD_OPTIMIZED: bool
CXX_STANDARD: int
OPTIMIZATION_FLAG: str

class SignalsmithStretch:
    def __init__(self, seed: int | None = None) -> None: ...
    def preset_default(
        self,
        channels: int,
        sample_rate_hz: float,
        split_computation: bool = False,
    ) -> None: ...
    def preset_cheaper(
        self,
        channels: int,
        sample_rate_hz: float,
        split_computation: bool = True,
    ) -> None: ...
    def configure(
        self,
        channels: int,
        block_samples: int,
        interval_samples: int,
        split_computation: bool = False,
    ) -> None: ...
    def reset(self) -> None: ...
    @property
    def channels(self) -> int: ...
    @property
    def block_samples(self) -> int: ...
    @property
    def interval_samples(self) -> int: ...
    @property
    def split_computation(self) -> bool: ...
    @property
    def input_latency(self) -> int: ...
    @property
    def output_latency(self) -> int: ...
    @property
    def seek_length(self) -> int: ...
    def output_seek_length(self, playback_rate: float) -> int: ...
    def set_transpose_factor(
        self,
        multiplier: float,
        tonality_limit: float = 0.0,
    ) -> None: ...
    def set_transpose_semitones(
        self,
        semitones: float,
        tonality_limit: float = 0.0,
    ) -> None: ...
    def set_formant_factor(
        self,
        multiplier: float,
        compensate_pitch: bool = False,
    ) -> None: ...
    def set_formant_semitones(
        self,
        semitones: float,
        compensate_pitch: bool = False,
    ) -> None: ...
    def set_formant_base(self, base_freq: float = 0.0) -> None: ...
    def seek(
        self,
        audio: NDArray[np.float32],
        playback_rate: float = 1.0,
    ) -> None: ...
    def output_seek(self, audio: NDArray[np.float32]) -> None: ...
    def process(
        self,
        audio: NDArray[np.float32],
        output_frames: int,
    ) -> NDArray[np.float32]: ...
    def flush(
        self,
        output_frames: int,
        playback_rate: float = 0.0,
        squeeze_mono: bool = False,
    ) -> NDArray[np.float32]: ...

def stretch_offline(
    audio: NDArray[np.float32],
    sample_rate_hz: float,
    output_frames: int | None = None,
    time_map: Sequence[tuple[int, int]] | None = None,
    semitones: float = 0.0,
    tonality_limit_hz: float = 8000.0,
    formant_preserve: bool = True,
    formant_semitones: float = 0.0,
    formant_base_hz: float = 0.0,
    cheap_mode: bool = False,
    split_computation: bool = False,
    seed: int = 0,
) -> NDArray[np.float32]: ...
