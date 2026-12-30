"""Sample-exact time-stretching and pitch-shifting backed by Signalsmith Stretch (MIT).

Wraps the compiled C++17 ``mashup_studio._dsp_stretch`` nanobind extension and
implements the frozen :class:`mashup_studio.contracts.TimePitchStretcher` protocol.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from mashup_studio import _dsp_stretch
from mashup_studio.contracts import (
    DEFAULT_CONCERT_PITCH_HZ,
    DEFAULT_TONALITY_LIMIT_HZ,
    MAX_SEMITONE_INTERVAL,
    MIN_SEMITONE_INTERVAL,
    AudioProcessingError,
    ContractValidationError,
    PitchShiftSpec,
    StretchQualityMode,
    WarpAnchor,
    net_semitone_shift,
    tempo_duration_ratio,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def _prepare_audio_f32(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(audio)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(f"Expected floating-point audio array, got dtype {arr.dtype!r}.")
    if arr.ndim not in (1, 2):
        raise AudioProcessingError(
            f"Expected 1D (frames,) or 2D (frames, channels) audio array, got {arr.ndim}D."
        )
    if arr.ndim == 2 and arr.shape[1] < 1:
        raise AudioProcessingError("Audio channel count must be >= 1.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _require_sample_rate_int(sample_rate_hz: int) -> int:
    if isinstance(sample_rate_hz, bool):
        raise AudioProcessingError("sample_rate_hz must be an integer, not bool.")
    if not isinstance(sample_rate_hz, int):
        raise AudioProcessingError(
            f"sample_rate_hz must be an integer, got {type(sample_rate_hz).__name__}."
        )
    return sample_rate_hz


def _safe_net_semitone_shift(
    semitone_interval: int,
    source_tuning_hz: float,
    master_tuning_hz: float,
) -> float:
    """Compute net semitone shift via contract helper, avoiding ratio underflow/overflow."""
    try:
        total_semitones = net_semitone_shift(semitone_interval, source_tuning_hz, master_tuning_hz)
    except ContractValidationError as err:
        raise AudioProcessingError(str(err)) from err
    except ValueError:
        # master_tuning_hz / source_tuning_hz underflowed float64 to 0.0 despite both inputs
        # passing contract validation as finite strictly positive floats.
        return float(semitone_interval) + 12.0 * (
            math.log2(master_tuning_hz) - math.log2(source_tuning_hz)
        )

    if not math.isfinite(total_semitones):
        # master_tuning_hz / source_tuning_hz overflowed float64 to +inf.
        return float(semitone_interval) + 12.0 * (
            math.log2(master_tuning_hz) - math.log2(source_tuning_hz)
        )
    return total_semitones


def build_constant_tempo_time_map(
    input_frames: int,
    source_bpm: float,
    target_bpm: float,
) -> tuple[WarpAnchor, ...]:
    """Construct a monotonic two-anchor WarpAnchor map for a constant BPM change."""
    if isinstance(input_frames, bool) or not isinstance(input_frames, int) or input_frames < 0:
        raise AudioProcessingError(
            f"input_frames must be a non-negative integer, got {input_frames!r}."
        )
    try:
        duration_ratio = tempo_duration_ratio(source_bpm, target_bpm)
    except ContractValidationError as err:
        raise AudioProcessingError(str(err)) from err
    if input_frames == 0:
        return ()
    output_frames = max(1, round(input_frames * duration_ratio))
    return (
        WarpAnchor(source_frame=0, target_frame=0, pinned=True),
        WarpAnchor(source_frame=input_frames, target_frame=output_frames, pinned=True),
    )


_BOUNDARY_CENTS_EPS = 1e-11
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def pitch_shift_for_tuning(
    semitone_interval: int = 0,
    *,
    source_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
    master_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
    formant_preserve: bool = True,
    formant_base_hz: float = 0.0,
    tonality_limit_hz: float = DEFAULT_TONALITY_LIMIT_HZ,
) -> PitchShiftSpec:
    """Build a PitchShiftSpec combining note interval and micro-tuning alignment.

    Applies ``delta_s + 12 * log2(f_master / f_track)`` and folds micro-tuning
    deviations larger than ±100 cents into the integer semitone interval plus
    residual cents so the resulting PitchShiftSpec satisfies all contract bounds.

    Raises :class:`AudioProcessingError` if any parameter is invalid or the combined
    shift falls outside ``PitchShiftSpec``'s representable ``[-13.0, +13.0]`` range.
    """
    total_semitones = _safe_net_semitone_shift(
        semitone_interval, source_tuning_hz, master_tuning_hz
    )

    raw_cents = (total_semitones - float(semitone_interval)) * 100.0
    if -100.0 <= raw_cents <= 100.0:
        resolved_interval = semitone_interval
        resolved_cents = raw_cents
    else:
        resolved_interval = max(
            MIN_SEMITONE_INTERVAL,
            min(MAX_SEMITONE_INTERVAL, round(total_semitones)),
        )
        resolved_cents = (total_semitones - float(resolved_interval)) * 100.0
        # Snap sub-picocent IEEE-754 float64 rounding overshoot at exact +/-13.0 boundaries
        if 100.0 < resolved_cents <= 100.0 + _BOUNDARY_CENTS_EPS:
            resolved_cents = 100.0
        elif -100.0 - _BOUNDARY_CENTS_EPS <= resolved_cents < -100.0:
            resolved_cents = -100.0

    try:
        return PitchShiftSpec(
            semitone_interval=resolved_interval,
            micro_tuning_cents=resolved_cents,
            formant_preserve=formant_preserve,
            formant_base_hz=formant_base_hz,
            tonality_limit_hz=tonality_limit_hz,
        )
    except ContractValidationError as err:
        if resolved_cents < -100.0 or resolved_cents > 100.0:
            min_net = float(MIN_SEMITONE_INTERVAL) - 1.0
            max_net = float(MAX_SEMITONE_INTERVAL) + 1.0
            raise AudioProcessingError(
                f"Combined pitch shift ({total_semitones:+.4f} semitones from "
                f"semitone_interval={semitone_interval}, source_tuning_hz={source_tuning_hz}, "
                f"master_tuning_hz={master_tuning_hz}) exceeds PitchShiftSpec representable "
                f"range [{min_net:+.1f}, {max_net:+.1f}] semitones: {err}"
            ) from err
        raise AudioProcessingError(str(err)) from err


class SignalsmithStretcher:
    """Sample-exact constant-pitch tempo warper and formant-preserving pitch shifter.

    Implements :class:`mashup_studio.contracts.TimePitchStretcher`.
    """

    def __init__(
        self,
        *,
        quality_mode: StretchQualityMode = StretchQualityMode.OFFLINE_MASTER,
        split_computation: bool | None = None,
        formant_semitones: float = 0.0,
        seed: int = 0,
    ) -> None:
        if not isinstance(quality_mode, StretchQualityMode):
            raise AudioProcessingError(
                f"quality_mode must be a StretchQualityMode, got {quality_mode!r}."
            )
        if (
            isinstance(formant_semitones, bool)
            or not isinstance(formant_semitones, (int, float))
            or not math.isfinite(formant_semitones)
            or not (-96.0 <= float(formant_semitones) <= 96.0)
        ):
            raise AudioProcessingError(
                f"formant_semitones must be a finite number in [-96.0, 96.0], "
                f"got {formant_semitones!r}."
            )
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise AudioProcessingError(f"seed must be an integer, got {seed!r}.")
        if not (_INT64_MIN <= seed <= _INT64_MAX):
            raise AudioProcessingError(f"seed must fit in signed int64, got {seed!r}.")
        self._quality_mode = quality_mode
        self._cheap_mode = quality_mode is StretchQualityMode.LIVE_PREVIEW
        self._split_computation = (
            self._cheap_mode if split_computation is None else bool(split_computation)
        )
        self._formant_semitones = float(formant_semitones)
        self._seed = int(seed)

    @property
    def quality_mode(self) -> StretchQualityMode:
        return self._quality_mode

    @property
    def split_computation(self) -> bool:
        return self._split_computation

    @property
    def formant_semitones(self) -> float:
        return self._formant_semitones

    def process_offline(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        time_map: Sequence[WarpAnchor],
        pitch_shift: PitchShiftSpec,
    ) -> NDArray[np.float32]:
        """Stretch and pitch-shift audio offline with sample-zero outputSeek alignment."""
        sr_int = _require_sample_rate_int(sample_rate_hz)
        if not isinstance(pitch_shift, PitchShiftSpec):
            raise AudioProcessingError(
                f"pitch_shift must be a PitchShiftSpec, got {type(pitch_shift).__name__}."
            )
        try:
            anchors = tuple(time_map)
        except TypeError as err:
            raise AudioProcessingError("time_map must be a sequence of WarpAnchor items.") from err
        for idx, anchor in enumerate(anchors):
            if not isinstance(anchor, WarpAnchor):
                raise AudioProcessingError(
                    f"time_map[{idx}] must be a WarpAnchor, got {type(anchor).__name__}."
                )

        prepared = _prepare_audio_f32(audio)
        raw_map: list[tuple[int, int]] | None = (
            [(anchor.source_frame, anchor.target_frame) for anchor in anchors]
            if len(anchors) > 0
            else None
        )
        try:
            return _dsp_stretch.stretch_offline(
                prepared,
                sample_rate_hz=float(sr_int),
                output_frames=None,
                time_map=raw_map,
                semitones=pitch_shift.net_semitones,
                tonality_limit_hz=pitch_shift.tonality_limit_hz,
                formant_preserve=pitch_shift.formant_preserve,
                formant_semitones=self._formant_semitones,
                formant_base_hz=pitch_shift.formant_base_hz,
                cheap_mode=self._cheap_mode,
                split_computation=self._split_computation,
                seed=self._seed,
            )
        except (ValueError, RuntimeError, TypeError) as err:
            raise AudioProcessingError(f"Offline stretch failed: {err}") from err

    def process_constant_tempo(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        source_bpm: float,
        target_bpm: float,
        pitch_shift: PitchShiftSpec | None = None,
        semitone_interval: int | None = None,
        source_tuning_hz: float | None = None,
        master_tuning_hz: float | None = None,
        formant_preserve: bool | None = None,
        formant_base_hz: float | None = None,
        tonality_limit_hz: float | None = None,
    ) -> NDArray[np.float32]:
        """Stretch audio from source_bpm to target_bpm with optional pitch/micro-tuning shift."""
        sr_int = _require_sample_rate_int(sample_rate_hz)
        prepared = _prepare_audio_f32(audio)
        in_frames = int(prepared.shape[0])
        time_map = build_constant_tempo_time_map(in_frames, source_bpm, target_bpm)

        if pitch_shift is not None:
            conflicting = [
                name
                for name, value in (
                    ("semitone_interval", semitone_interval),
                    ("source_tuning_hz", source_tuning_hz),
                    ("master_tuning_hz", master_tuning_hz),
                    ("formant_preserve", formant_preserve),
                    ("formant_base_hz", formant_base_hz),
                    ("tonality_limit_hz", tonality_limit_hz),
                )
                if value is not None
            ]
            if conflicting:
                joined = ", ".join(conflicting)
                raise AudioProcessingError(
                    f"Cannot combine pitch_shift with individual pitch/tuning arguments: {joined}."
                )
            return self.process_offline(
                prepared,
                sr_int,
                time_map=time_map,
                pitch_shift=pitch_shift,
            )

        resolved_semitone = 0 if semitone_interval is None else semitone_interval
        resolved_source_tuning = (
            DEFAULT_CONCERT_PITCH_HZ if source_tuning_hz is None else source_tuning_hz
        )
        resolved_master_tuning = (
            DEFAULT_CONCERT_PITCH_HZ if master_tuning_hz is None else master_tuning_hz
        )
        resolved_formant_preserve = True if formant_preserve is None else formant_preserve
        resolved_formant_base = 0.0 if formant_base_hz is None else formant_base_hz
        resolved_tonality_limit = (
            DEFAULT_TONALITY_LIMIT_HZ if tonality_limit_hz is None else tonality_limit_hz
        )

        if not isinstance(resolved_formant_preserve, bool):
            raise AudioProcessingError(
                f"formant_preserve must be a bool, got {type(resolved_formant_preserve).__name__}."
            )
        if isinstance(resolved_formant_base, bool) or not isinstance(
            resolved_formant_base, (int, float)
        ):
            raise AudioProcessingError(
                f"formant_base_hz must be a finite number, got {resolved_formant_base!r}."
            )
        if isinstance(resolved_tonality_limit, bool) or not isinstance(
            resolved_tonality_limit, (int, float)
        ):
            raise AudioProcessingError(
                f"tonality_limit_hz must be a finite number, got {resolved_tonality_limit!r}."
            )

        applied_semitones = _safe_net_semitone_shift(
            resolved_semitone, resolved_source_tuning, resolved_master_tuning
        )

        raw_map: list[tuple[int, int]] | None = (
            [(anchor.source_frame, anchor.target_frame) for anchor in time_map]
            if len(time_map) > 0
            else None
        )
        try:
            return _dsp_stretch.stretch_offline(
                prepared,
                sample_rate_hz=float(sr_int),
                output_frames=None,
                time_map=raw_map,
                semitones=applied_semitones,
                tonality_limit_hz=float(resolved_tonality_limit),
                formant_preserve=resolved_formant_preserve,
                formant_semitones=self._formant_semitones,
                formant_base_hz=float(resolved_formant_base),
                cheap_mode=self._cheap_mode,
                split_computation=self._split_computation,
                seed=self._seed,
            )
        except (ValueError, RuntimeError, TypeError) as err:
            raise AudioProcessingError(f"Constant-tempo stretch failed: {err}") from err


__all__ = [
    "SignalsmithStretcher",
    "build_constant_tempo_time_map",
    "pitch_shift_for_tuning",
]
