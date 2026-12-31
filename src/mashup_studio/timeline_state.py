"""Pure deterministic timeline state, layout, EQ-RGB dimming, snapping, and warp engine.

Implements the non-GUI core of Phase 5 Step 2 under Licensing Track B with zero
``PySide6`` or ``wgpu`` imports so all viewport, lane layout, EQ isolator color
mapping, phrase-quantized magnetic snapping, beatgrid slip, elastic warp-anchor
math, and undo/redo history are deterministic and independently testable.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field, replace
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from mashup_studio.contracts import (
    DEFAULT_SAMPLE_RATE_HZ,
    MAX_GAIN_DB,
    MIN_GAIN_DB,
    SUPPORTED_PROJECT_SAMPLE_RATES,
    BeatGrid,
    BeatMarker,
    ContractValidationError,
    IsolatorSettings,
    MashupProjectManifest,
    MipmapLevelHeader,
    MipmapPyramidHeader,
    PhraseLabel,
    PhraseSegment,
    SourceTrackRef,
    StemClip,
    StemKind,
    TempoAutomationPoint,
    WarpAnchor,
)
from mashup_studio.phrase_align import (
    SUPPORTED_PHRASE_GRID_BARS,
    snap_frame_to_phrase_boundary,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


# ---------------------------------------------------------------------------
# Specification Constants & Visual Palettes
# ---------------------------------------------------------------------------

FOUR_STEM_ORDER: Final[tuple[StemKind, ...]] = (
    StemKind.DRUMS,
    StemKind.BASS,
    StemKind.OTHER,
    StemKind.VOCALS,
)

_CANONICAL_STEM_RANK: Final[Mapping[StemKind, int]] = MappingProxyType(
    {
        StemKind.DRUMS: 0,
        StemKind.BASS: 1,
        StemKind.OTHER: 2,
        StemKind.VOCALS: 3,
        StemKind.LEAD_VOCALS: 4,
        StemKind.BACKING_VOCALS: 5,
        StemKind.INSTRUMENTAL: 6,
        StemKind.GUITAR: 7,
        StemKind.KEYS: 8,
        StemKind.FULL_MIX: 9,
    }
)

MIN_FRAMES_PER_PIXEL: Final[float] = 1.0
MAX_FRAMES_PER_PIXEL: Final[float] = 262_144.0
DEFAULT_FRAMES_PER_PIXEL: Final[float] = 1_024.0
DEFAULT_SNAP_CAPTURE_RADIUS_PX: Final[float] = 14.0
DEFAULT_SNAP_RELEASE_HYSTERESIS_PX: Final[float] = 20.0
DEFAULT_UNDO_MAX_DEPTH: Final[int] = 200

OVERLAID_PORTER_DUFF_WEIGHT: Final[float] = 0.78
OVERLAID_MIN_LAYER_ALPHA: Final[float] = 0.32
MUTED_LAYER_ALPHA: Final[float] = 0.22
FULL_KILL_DB_THRESHOLD: Final[float] = -90.0

PHRASE_COLORS_RGBA: Final[Mapping[PhraseLabel, tuple[float, float, float, float]]] = (
    MappingProxyType(
        {
            PhraseLabel.INTRO: (0.20, 0.56, 0.78, 0.92),
            PhraseLabel.VERSE: (0.24, 0.66, 0.44, 0.92),
            PhraseLabel.CHORUS: (0.86, 0.34, 0.28, 0.94),
            PhraseLabel.BRIDGE: (0.68, 0.42, 0.82, 0.92),
            PhraseLabel.BREAKDOWN: (0.84, 0.60, 0.20, 0.92),
            PhraseLabel.DROP: (0.94, 0.24, 0.48, 0.96),
            PhraseLabel.INST: (0.28, 0.64, 0.68, 0.92),
            PhraseLabel.SOLO: (0.88, 0.48, 0.22, 0.92),
            PhraseLabel.OUTRO: (0.38, 0.46, 0.62, 0.92),
            PhraseLabel.START: (0.30, 0.34, 0.42, 0.85),
            PhraseLabel.END: (0.30, 0.34, 0.42, 0.85),
        }
    )
)

STEM_BADGE_COLORS_RGBA: Final[Mapping[StemKind, tuple[float, float, float, float]]] = (
    MappingProxyType(
        {
            StemKind.FULL_MIX: (0.62, 0.68, 0.78, 1.0),
            StemKind.DRUMS: (0.92, 0.34, 0.34, 1.0),
            StemKind.BASS: (0.95, 0.62, 0.22, 1.0),
            StemKind.OTHER: (0.28, 0.82, 0.54, 1.0),
            StemKind.VOCALS: (0.34, 0.64, 0.96, 1.0),
            StemKind.LEAD_VOCALS: (0.44, 0.72, 0.98, 1.0),
            StemKind.BACKING_VOCALS: (0.56, 0.52, 0.92, 1.0),
            StemKind.INSTRUMENTAL: (0.32, 0.76, 0.76, 1.0),
            StemKind.GUITAR: (0.84, 0.76, 0.28, 1.0),
            StemKind.KEYS: (0.76, 0.44, 0.86, 1.0),
        }
    )
)


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------


def _require_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(
            f"{field_name} must be an integer, got {type(value).__name__}."
        )
    return value


def _require_finite_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(
            f"{field_name} must be a finite float, got {type(value).__name__}."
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


def _llround(value: float) -> int:
    """Round half away from zero to match ``mixer._llround`` and C++ ``std::llround``."""
    if value >= 0.0:
        return math.floor(value + 0.5)
    return -math.floor(-value + 0.5)


def master_beat_to_timeline_frame(
    beat: float,
    *,
    sample_rate_hz: int,
    master_bpm: float,
    tempo_automation: Sequence[TempoAutomationPoint] = (),
) -> float:
    """Integrate master tempo automation to convert a master beat into a timeline sample frame."""
    target_beat = max(0.0, _require_finite_float(beat, "beat"))
    sr = float(_require_sample_rate(sample_rate_hz))
    bpm = max(1.0, _require_finite_float(master_bpm, "master_bpm"))
    if not tempo_automation:
        return target_beat * (60.0 / bpm) * sr
    elapsed_sec = 0.0
    cur_beat = 0.0
    cur_bpm = bpm
    for pt in tempo_automation:
        pt_beat = float(pt.position_beats)
        if pt_beat <= 0.0:
            cur_bpm = float(pt.bpm)
            continue
        if target_beat <= pt_beat:
            elapsed_sec += (target_beat - cur_beat) * (60.0 / cur_bpm)
            return elapsed_sec * sr
        elapsed_sec += (pt_beat - cur_beat) * (60.0 / cur_bpm)
        cur_beat = pt_beat
        cur_bpm = float(pt.bpm)
    elapsed_sec += (target_beat - cur_beat) * (60.0 / cur_bpm)
    return elapsed_sec * sr


def timeline_frames_to_master_beats(
    frame: float,
    *,
    sample_rate_hz: int,
    master_bpm: float,
    tempo_automation: Sequence[TempoAutomationPoint] = (),
) -> float:
    """Convert a timeline sample frame into master beat coordinates honoring tempo automation."""
    target_frame = max(0.0, _require_finite_float(frame, "frame"))
    sr = float(_require_sample_rate(sample_rate_hz))
    bpm = max(1.0, _require_finite_float(master_bpm, "master_bpm"))
    t_sec = target_frame / sr
    if not tempo_automation:
        return t_sec * (bpm / 60.0)
    cur_beat = 0.0
    cur_sec = 0.0
    cur_bpm = bpm
    for pt in tempo_automation:
        pt_beat = float(pt.position_beats)
        if pt_beat <= 0.0:
            cur_bpm = float(pt.bpm)
            continue
        seg_dt = (pt_beat - cur_beat) * (60.0 / cur_bpm)
        if t_sec <= cur_sec + seg_dt:
            return cur_beat + (t_sec - cur_sec) * (cur_bpm / 60.0)
        cur_sec += seg_dt
        cur_beat = pt_beat
        cur_bpm = float(pt.bpm)
    return cur_beat + (t_sec - cur_sec) * (cur_bpm / 60.0)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class LaneDisplayMode(StrEnum):
    """Per-track lane presentation mode on the waveform timeline."""

    COLLAPSED = "collapsed"
    EXPANDED_STACKED = "expanded_stacked"
    OVERLAID = "overlaid"

    def next_mode(self) -> LaneDisplayMode:
        """Cycle ``COLLAPSED -> EXPANDED_STACKED -> OVERLAID -> COLLAPSED``."""
        if self is LaneDisplayMode.COLLAPSED:
            return LaneDisplayMode.EXPANDED_STACKED
        if self is LaneDisplayMode.EXPANDED_STACKED:
            return LaneDisplayMode.OVERLAID
        return LaneDisplayMode.COLLAPSED


class TimelineInteractionMode(StrEnum):
    """Active pointer interaction state for the timeline widget."""

    IDLE = "idle"
    PANNING = "panning"
    DRAGGING_CLIP = "dragging_clip"
    DRAGGING_CLIP_IN = "dragging_clip_in"
    DRAGGING_CLIP_OUT = "dragging_clip_out"
    SLIPPING_BEATGRID = "slipping_beatgrid"
    DRAGGING_WARP_ANCHOR = "dragging_warp_anchor"
    SCRUBBING_PLAYHEAD = "scrubbing_playhead"


# ---------------------------------------------------------------------------
# 1. Clip Time-Map & Elastic Warp Math (Exact Parity with mixer._TimeMapEvaluator)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClipTimeMap:
    """Double-precision monotonic piecewise-linear clip warp evaluator.

    Matches ``mashup_studio.mixer._TimeMapEvaluator`` verbatim:
    - ``StemClip.time_map`` anchors are clip-relative: ``source_frame`` is offset
      from ``clip.source_in_frame`` in ``[0, clip_source_length]``, and
      ``target_frame`` is offset from ``clip.timeline_offset_frames``.
    - When the first anchor has ``source_frame > 0`` and ``target_frame > 0``,
      an implicit ``(0, 0)`` anchor is prepended.
    - When the first anchor is ``(0, >0)``, the prefix is leading silence before
      the stretched audio begins.
    - When the last anchor ends before ``clip_source_length``, the tail is
      extrapolated using the final segment slope (or 1.0 for a single anchor).
    """

    clip_source_length: int
    source_in_frame: int
    timeline_offset_frames: int
    leading_silence_frames: int
    source_origin: int
    total_output_frames: int
    stretched_output_frames: int
    is_identity: bool
    knot_source_frames: tuple[int, ...]
    knot_target_frames: tuple[int, ...]
    raw_anchors: tuple[WarpAnchor, ...]

    @classmethod
    def from_clip(cls, clip: StemClip) -> ClipTimeMap:
        """Build a validated ``ClipTimeMap`` matching ``mixer._TimeMapEvaluator``."""
        source_frames = clip.source_out_frame - clip.source_in_frame
        if source_frames <= 0:
            raise ContractValidationError(
                f"Clip {clip.clip_id!r} must have positive source length, got {source_frames}."
            )

        if not clip.time_map:
            return cls(
                clip_source_length=source_frames,
                source_in_frame=clip.source_in_frame,
                timeline_offset_frames=clip.timeline_offset_frames,
                leading_silence_frames=0,
                source_origin=0,
                total_output_frames=source_frames,
                stretched_output_frames=source_frames,
                is_identity=True,
                knot_source_frames=(0, source_frames),
                knot_target_frames=(0, source_frames),
                raw_anchors=(),
            )

        anchors: list[tuple[int, int]] = []
        prev_s = -1
        prev_t = -1
        for idx, anchor in enumerate(clip.time_map):
            s = anchor.source_frame
            t = anchor.target_frame
            if s > source_frames:
                raise ContractValidationError(
                    f"time_map[{idx}].source_frame ({s}) exceeds clip length ({source_frames})."
                )
            if s <= prev_s or t <= prev_t:
                raise ContractValidationError("time_map anchors must be strictly increasing.")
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
            raise ContractValidationError(
                "time_map must define a positive span between at least two anchors."
            )

        src_pts = tuple(s for s, _ in anchors)
        tgt_pts = tuple(t for _, t in anchors)
        is_identity = (
            leading_silence == 0
            and anchors[0][0] == 0
            and total_out == source_frames
            and all(s == t for s, t in anchors)
        )
        return cls(
            clip_source_length=source_frames,
            source_in_frame=clip.source_in_frame,
            timeline_offset_frames=clip.timeline_offset_frames,
            leading_silence_frames=leading_silence,
            source_origin=anchors[0][0],
            total_output_frames=total_out,
            stretched_output_frames=stretched_out,
            is_identity=is_identity,
            knot_source_frames=src_pts,
            knot_target_frames=tgt_pts,
            raw_anchors=clip.time_map,
        )

    @property
    def active_timeline_start_frame(self) -> int:
        """Timeline frame where audible waveform starts (after any leading silence)."""
        return self.timeline_offset_frames + self.knot_target_frames[0]

    @property
    def active_timeline_end_frame(self) -> int:
        """Timeline frame where warped clip playback terminates."""
        return self.timeline_offset_frames + self.total_output_frames

    def clip_source_to_target(self, clip_source_frame: float) -> float:
        """Map clip-relative source frame to clip-relative warped target frame."""
        s = _require_finite_float(clip_source_frame, "clip_source_frame")
        n = len(self.knot_source_frames)
        if n < 2:
            return float(self.knot_target_frames[0]) + (s - float(self.knot_source_frames[0]))
        if s <= float(self.knot_source_frames[0]):
            seg = 0
        elif s >= float(self.knot_source_frames[-1]):
            seg = n - 2
        else:
            idx = bisect.bisect_right(self.knot_source_frames, s) - 1
            seg = max(0, min(n - 2, idx))
        s_a = float(self.knot_source_frames[seg])
        s_b = float(self.knot_source_frames[seg + 1])
        t_a = float(self.knot_target_frames[seg])
        t_b = float(self.knot_target_frames[seg + 1])
        return t_a + (s - s_a) * ((t_b - t_a) / (s_b - s_a))

    def clip_target_to_source(self, clip_target_frame: float) -> float:
        """Exact analytical inverse of :meth:`clip_source_to_target`."""
        t = _require_finite_float(clip_target_frame, "clip_target_frame")
        n = len(self.knot_target_frames)
        if n < 2:
            return float(self.knot_source_frames[0]) + (t - float(self.knot_target_frames[0]))
        if t <= float(self.knot_target_frames[0]):
            seg = 0
        elif t >= float(self.knot_target_frames[-1]):
            seg = n - 2
        else:
            idx = bisect.bisect_right(self.knot_target_frames, t) - 1
            seg = max(0, min(n - 2, idx))
        s_a = float(self.knot_source_frames[seg])
        s_b = float(self.knot_source_frames[seg + 1])
        t_a = float(self.knot_target_frames[seg])
        t_b = float(self.knot_target_frames[seg + 1])
        return s_a + (t - t_a) * ((s_b - s_a) / (t_b - t_a))

    def source_to_timeline_frame(
        self,
        source_frame: float,
        *,
        clip_relative: bool = False,
    ) -> float:
        """Map a source frame to its master timeline frame."""
        src = _require_finite_float(source_frame, "source_frame")
        rel_src = src if clip_relative else (src - float(self.source_in_frame))
        return float(self.timeline_offset_frames) + self.clip_source_to_target(rel_src)

    def timeline_to_source_frame(
        self,
        timeline_frame: float,
        *,
        clip_relative: bool = False,
    ) -> float:
        """Map a master timeline frame back to its exact source frame."""
        tl = _require_finite_float(timeline_frame, "timeline_frame")
        rel_src = self.clip_target_to_source(tl - float(self.timeline_offset_frames))
        return rel_src if clip_relative else (rel_src + float(self.source_in_frame))

    def visible_knots_for_target_span(
        self,
        t_min: float,
        t_max: float,
    ) -> tuple[tuple[float, float], ...]:
        """Return clipped ``(clip_source, clip_target)`` knots spanning ``[t_min, t_max]``.

        Evaluating the boundary points in ``float64`` on CPU guarantees that uploaded
        WGSL ``f32`` deltas stay small (bounded by the visible window) even on hour-long
        segments exceeding ``2^24`` frames.
        """
        t_lo = max(float(self.knot_target_frames[0]), float(t_min))
        t_hi = min(float(self.knot_target_frames[-1]), float(t_max))
        if t_hi <= t_lo:
            s_lo = self.clip_target_to_source(t_lo)
            return ((s_lo, t_lo),)

        knots: list[tuple[float, float]] = [(self.clip_target_to_source(t_lo), t_lo)]
        start_idx = bisect.bisect_right(self.knot_target_frames, t_lo)
        end_idx = bisect.bisect_left(self.knot_target_frames, t_hi)
        for idx in range(start_idx, end_idx):
            s_i = float(self.knot_source_frames[idx])
            t_i = float(self.knot_target_frames[idx])
            if t_i > knots[-1][1] and s_i > knots[-1][0]:
                knots.append((s_i, t_i))
        s_hi = self.clip_target_to_source(t_hi)
        if t_hi > knots[-1][1] and s_hi > knots[-1][0]:
            knots.append((s_hi, t_hi))
        return tuple(knots)


def source_to_timeline_frame(
    clip: StemClip,
    source_frame: float,
    *,
    clip_relative: bool = False,
) -> float:
    """Map a track (or clip-relative) source frame through ``clip`` onto the master timeline."""
    return ClipTimeMap.from_clip(clip).source_to_timeline_frame(
        source_frame,
        clip_relative=clip_relative,
    )


def timeline_to_source_frame(
    clip: StemClip,
    timeline_frame: float,
    *,
    clip_relative: bool = False,
) -> float:
    """Map a master timeline frame through ``clip`` back to its exact source frame."""
    return ClipTimeMap.from_clip(clip).timeline_to_source_frame(
        timeline_frame,
        clip_relative=clip_relative,
    )


def pin_warp_anchor_in_clip(
    clip: StemClip,
    source_frame: int,
    target_frame: int | None = None,
    *,
    min_spacing_frames: int = 1,
) -> StemClip:
    """Insert a strictly monotonic clip-relative ``WarpAnchor`` into ``clip.time_map``."""
    s = _require_int(source_frame, "source_frame")
    spacing = _require_int(min_spacing_frames, "min_spacing_frames")
    if spacing < 1:
        raise ContractValidationError(f"min_spacing_frames must be >= 1, got {spacing}.")
    clip_len = clip.source_out_frame - clip.source_in_frame
    if not (0 <= s <= clip_len):
        raise ContractValidationError(
            f"Warp anchor source_frame ({s}) must be in clip-relative range [0, {clip_len}]."
        )

    existing = list(clip.time_map)
    existing_sources = [a.source_frame for a in existing]
    insert_idx = bisect.bisect_left(existing_sources, s)

    if insert_idx < len(existing) and existing[insert_idx].source_frame == s:
        raise ContractValidationError(f"A warp anchor already exists at source_frame={s}.")
    if insert_idx > 0 and (s - existing[insert_idx - 1].source_frame) < spacing:
        raise ContractValidationError(
            f"source_frame ({s}) must be at least {spacing} frames after previous anchor "
            f"({existing[insert_idx - 1].source_frame})."
        )
    if insert_idx < len(existing) and (existing[insert_idx].source_frame - s) < spacing:
        raise ContractValidationError(
            f"source_frame ({s}) must be at least {spacing} frames before next anchor "
            f"({existing[insert_idx].source_frame})."
        )

    lower_t = (
        (existing[insert_idx - 1].target_frame + spacing)
        if insert_idx > 0
        else (spacing if s > 0 else 0)
    )
    upper_t = (existing[insert_idx].target_frame - spacing) if insert_idx < len(existing) else None
    if upper_t is not None and lower_t > upper_t:
        raise ContractValidationError(
            "No monotonic target_frame slot available between adjacent warp anchors."
        )

    if target_frame is None:
        tmap = ClipTimeMap.from_clip(clip)
        t = _llround(tmap.clip_source_to_target(float(s)))
        t = max(lower_t, t)
        if upper_t is not None:
            t = min(upper_t, t)
    else:
        t = _require_int(target_frame, "target_frame")
        if t < lower_t:
            raise ContractValidationError(
                f"target_frame ({t}) violates strict monotonicity (must be >= {lower_t})."
            )
        if upper_t is not None and t > upper_t:
            raise ContractValidationError(
                f"target_frame ({t}) violates strict monotonicity (must be <= {upper_t})."
            )

    new_anchors = (
        *existing[:insert_idx],
        WarpAnchor(source_frame=s, target_frame=t, pinned=True),
        *existing[insert_idx:],
    )
    updated = replace(clip, time_map=new_anchors)
    # Validate complete time_map consistency against ClipTimeMap/mixer rules
    ClipTimeMap.from_clip(updated)
    return updated


def move_warp_anchor_in_clip(
    clip: StemClip,
    anchor_index: int,
    new_target_frame: int,
    *,
    clamp_to_neighbors: bool = True,
    min_spacing_frames: int = 1,
) -> StemClip:
    """Move an existing ``WarpAnchor`` while strictly enforcing monotonic target bounds."""
    idx = _require_int(anchor_index, "anchor_index")
    t_req = _require_int(new_target_frame, "new_target_frame")
    spacing = _require_int(min_spacing_frames, "min_spacing_frames")
    if spacing < 1:
        raise ContractValidationError(f"min_spacing_frames must be >= 1, got {spacing}.")
    anchors = clip.time_map
    if not (0 <= idx < len(anchors)):
        raise ContractValidationError(
            f"anchor_index ({idx}) out of range for clip with {len(anchors)} warp anchors."
        )

    anchor = anchors[idx]
    lower_t = (
        (anchors[idx - 1].target_frame + spacing)
        if idx > 0
        else (spacing if anchor.source_frame > 0 else 0)
    )
    upper_t = (anchors[idx + 1].target_frame - spacing) if idx + 1 < len(anchors) else None

    if clamp_to_neighbors:
        t_final = max(lower_t, t_req)
        if upper_t is not None:
            t_final = min(upper_t, t_final)
    else:
        if t_req < lower_t:
            raise ContractValidationError(
                f"new_target_frame ({t_req}) must be >= {lower_t} to preserve monotonicity."
            )
        if upper_t is not None and t_req > upper_t:
            raise ContractValidationError(
                f"new_target_frame ({t_req}) must be <= {upper_t} to preserve monotonicity."
            )
        t_final = t_req

    if anchor.target_frame == t_final and anchor.pinned:
        return clip

    updated_anchors = (
        *anchors[:idx],
        WarpAnchor(source_frame=anchor.source_frame, target_frame=t_final, pinned=True),
        *anchors[idx + 1 :],
    )
    updated = replace(clip, time_map=updated_anchors)
    ClipTimeMap.from_clip(updated)
    return updated


def remove_warp_anchor_in_clip(clip: StemClip, anchor_index: int) -> StemClip:
    """Remove an existing ``WarpAnchor`` at ``anchor_index`` from ``clip.time_map``."""
    idx = _require_int(anchor_index, "anchor_index")
    anchors = clip.time_map
    if not (0 <= idx < len(anchors)):
        raise ContractValidationError(
            f"anchor_index ({idx}) out of range for clip with {len(anchors)} warp anchors."
        )
    updated_anchors = (*anchors[:idx], *anchors[idx + 1 :])
    updated = replace(clip, time_map=updated_anchors)
    ClipTimeMap.from_clip(updated)
    return updated


def slip_beatgrid_offset(beat_grid: BeatGrid, slip_offset_frames: int) -> BeatGrid:
    """Update ``BeatGrid.slip_offset_frames`` losslessly without mutating ``beats``."""
    slip = _require_int(slip_offset_frames, "slip_offset_frames")
    if beat_grid.slip_offset_frames == slip:
        return beat_grid
    return replace(beat_grid, slip_offset_frames=slip)


def mapped_beat_timeline_frames(
    beat_grid: BeatGrid,
    clip: StemClip | None = None,
) -> tuple[tuple[float, BeatMarker], ...]:
    """Compute warped/slipped master timeline frame positions for every beat marker.

    Applies ``beat_grid.slip_offset_frames`` additively to ``beat.sample_frame`` and
    maps through ``clip``'s ``ClipTimeMap`` when supplied (otherwise direct frame position).
    """
    slip = beat_grid.slip_offset_frames
    if clip is None:
        return tuple((float(b.sample_frame + slip), b) for b in beat_grid.beats)
    tmap = ClipTimeMap.from_clip(clip)
    return tuple(
        (tmap.source_to_timeline_frame(float(b.sample_frame + slip)), b) for b in beat_grid.beats
    )


# ---------------------------------------------------------------------------
# 2. EQ-Linked RGB Shader Dimming & Overlaid Porter-Duff Weighting
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EqShaderMultipliers:
    """GPU RGB isolator multipliers, opacity, and amplitude scale for a waveform layer."""

    r_scale: float
    g_scale: float
    b_scale: float
    alpha: float
    gain_scale: float
    is_muted: bool

    def __post_init__(self) -> None:
        for name in ("r_scale", "g_scale", "b_scale", "alpha", "gain_scale"):
            val = _require_finite_float(getattr(self, name), name)
            if val < 0.0:
                raise ContractValidationError(f"{name} must be >= 0.0, got {val}.")
        if self.alpha > 1.0:
            raise ContractValidationError(f"alpha must be <= 1.0, got {self.alpha}.")


def _band_gain_scale(gain_db: float, killed: bool) -> float:
    if killed or gain_db <= FULL_KILL_DB_THRESHOLD:
        return 0.0
    if gain_db <= 0.0:
        return float(math.pow(10.0, gain_db / 20.0))
    return 1.0 + 0.5 * min(1.0, gain_db / MAX_GAIN_DB)


def _clip_gain_scale(gain_db: float) -> float:
    if gain_db <= FULL_KILL_DB_THRESHOLD:
        return 0.0
    if gain_db <= 0.0:
        return float(math.pow(10.0, gain_db / 20.0))
    return 1.0 + 0.25 * min(1.0, gain_db / MAX_GAIN_DB)


def overlaid_layer_alpha(layer_index: int, total_layers: int) -> float:
    """Compute decaying Porter-Duff alpha so N overlaid stems stay balanced without white mush.

    Uses ``alpha_k = max(0.32, c / (1 + k * c))`` with ``c = 0.78`` for multi-layer
    overlaid lanes, keeping every stem (back-to-front) clearly legible while guaranteeing
    a strict convex combination (total weight strictly <= 1.0).
    """
    idx = _require_int(layer_index, "layer_index")
    total = _require_int(total_layers, "total_layers")
    if total <= 1:
        return 1.0
    if not (0 <= idx < total):
        raise ContractValidationError(f"layer_index ({idx}) must be in [0, {total}).")
    c = OVERLAID_PORTER_DUFF_WEIGHT
    return float(max(OVERLAID_MIN_LAYER_ALPHA, min(1.0, c / (1.0 + float(idx) * c))))


def compute_eq_rgb_multipliers(
    isolator: IsolatorSettings,
    *,
    gain_db: float = 0.0,
    muted: bool = False,
    solo: bool = False,
    any_solo_active: bool = False,
    layer_alpha: float = 1.0,
) -> EqShaderMultipliers:
    """Map ``contracts.IsolatorSettings`` and clip mix state to GPU RGB dimming uniforms.

    - Low -> Red, Mid -> Green, High -> Blue.
    - ``low_kill`` / ``mid_kill`` / ``high_kill`` (or gain <= -90 dB) produce exact ``0.0``.
    - ``high_pass_enabled`` dims Red proportionally to ``high_pass_hz / low_crossover_hz``.
    - ``vocal_pocket_carve_db`` scales Green by ``10 ** (carve_db / 20)``.
    - Effectively muted clips remain visible as translucent ghosts (``alpha <= 0.22``).
    """
    g_db = _require_finite_float(gain_db, "gain_db")
    if not (MIN_GAIN_DB <= g_db <= MAX_GAIN_DB):
        raise ContractValidationError(
            f"gain_db must be in [{MIN_GAIN_DB}, {MAX_GAIN_DB}], got {g_db}."
        )
    alpha_base = _require_finite_float(layer_alpha, "layer_alpha")
    if not (0.0 <= alpha_base <= 1.0):
        raise ContractValidationError(f"layer_alpha must be in [0.0, 1.0], got {alpha_base}.")

    r_scale = _band_gain_scale(isolator.low_gain_db, isolator.low_kill)
    g_scale = _band_gain_scale(isolator.mid_gain_db, isolator.mid_kill)
    b_scale = _band_gain_scale(isolator.high_gain_db, isolator.high_kill)

    if isolator.high_pass_enabled and r_scale > 0.0:
        hpf_ratio = min(1.0, isolator.high_pass_hz / isolator.low_crossover_hz)
        hpf_atten = max(0.15, 1.0 - 0.65 * hpf_ratio)
        r_scale *= hpf_atten

    if isolator.vocal_pocket_carve_db < 0.0 and g_scale > 0.0:
        g_scale *= float(math.pow(10.0, isolator.vocal_pocket_carve_db / 20.0))

    effective_muted = bool(muted) or (bool(any_solo_active) and not bool(solo))
    final_alpha = min(alpha_base, MUTED_LAYER_ALPHA) if effective_muted else alpha_base
    return EqShaderMultipliers(
        r_scale=r_scale,
        g_scale=g_scale,
        b_scale=b_scale,
        alpha=final_alpha,
        gain_scale=_clip_gain_scale(g_db),
        is_muted=effective_muted,
    )


# ---------------------------------------------------------------------------
# 3. Viewport & Zoom/Pan/LOD Math
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TimelineViewport:
    """Immutable horizontal/vertical viewport state with cursor-anchored zoom & LOD."""

    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    start_frame: float = 0.0
    frames_per_pixel: float = DEFAULT_FRAMES_PER_PIXEL
    viewport_width_px: float = 1280.0
    viewport_height_px: float = 640.0
    timeline_left_px: float = 132.0
    scroll_y_px: float = 0.0
    max_timeline_frames: int = DEFAULT_SAMPLE_RATE_HZ * 300
    min_frames_per_pixel: float = MIN_FRAMES_PER_PIXEL
    max_frames_per_pixel: float = MAX_FRAMES_PER_PIXEL

    def __post_init__(self) -> None:
        _require_sample_rate(self.sample_rate_hz)
        start = _require_finite_float(self.start_frame, "start_frame")
        fpp = _require_finite_float(self.frames_per_pixel, "frames_per_pixel")
        vw = _require_finite_float(self.viewport_width_px, "viewport_width_px")
        vh = _require_finite_float(self.viewport_height_px, "viewport_height_px")
        tl_left = _require_finite_float(self.timeline_left_px, "timeline_left_px")
        sy = _require_finite_float(self.scroll_y_px, "scroll_y_px")
        max_tl = _require_int(self.max_timeline_frames, "max_timeline_frames")
        min_fpp = _require_finite_float(self.min_frames_per_pixel, "min_frames_per_pixel")
        max_fpp = _require_finite_float(self.max_frames_per_pixel, "max_frames_per_pixel")

        if start < 0.0:
            raise ContractValidationError(f"start_frame must be >= 0.0, got {start}.")
        if vw <= 0.0:
            raise ContractValidationError(f"viewport_width_px must be > 0.0, got {vw}.")
        if vh <= 0.0:
            raise ContractValidationError(f"viewport_height_px must be > 0.0, got {vh}.")
        if tl_left < 0.0:
            raise ContractValidationError(f"timeline_left_px must be >= 0.0, got {tl_left}.")
        if sy < 0.0:
            raise ContractValidationError(f"scroll_y_px must be >= 0.0, got {sy}.")
        if max_tl <= 0:
            raise ContractValidationError(f"max_timeline_frames must be > 0, got {max_tl}.")
        if not (0.0 < min_fpp <= max_fpp):
            raise ContractValidationError(
                f"Invalid zoom bounds: min_fpp={min_fpp}, max_fpp={max_fpp}."
            )
        if not (min_fpp <= fpp <= max_fpp):
            raise ContractValidationError(
                f"frames_per_pixel ({fpp}) must be in [{min_fpp}, {max_fpp}]."
            )

    @property
    def waveform_width_px(self) -> float:
        return max(1.0, self.viewport_width_px - self.timeline_left_px)

    @property
    def visible_frames(self) -> float:
        return self.waveform_width_px * self.frames_per_pixel

    @property
    def end_frame(self) -> float:
        return self.start_frame + self.visible_frames

    @property
    def max_start_frame(self) -> float:
        return max(0.0, float(self.max_timeline_frames) - self.visible_frames)

    def frame_to_x(self, frame: float) -> float:
        """Convert an audio frame index to a logical X pixel coordinate."""
        f = _require_finite_float(frame, "frame")
        return self.timeline_left_px + (f - self.start_frame) / self.frames_per_pixel

    def x_to_frame(self, x_px: float) -> float:
        """Convert a logical X pixel coordinate to a floating-point audio frame index."""
        x = _require_finite_float(x_px, "x_px")
        return self.start_frame + (x - self.timeline_left_px) * self.frames_per_pixel

    def clamped_start_frame(self, start_frame: float) -> float:
        return max(0.0, min(self.max_start_frame, start_frame))

    def zoom_at_pixel(self, x_px: float, zoom_factor: float) -> TimelineViewport:
        """Zoom horizontally keeping the audio frame under ``x_px`` stationary.

        ``zoom_factor < 1.0`` zooms in (fewer frames/pixel); ``zoom_factor > 1.0`` zooms out.
        """
        x = _require_finite_float(x_px, "x_px")
        zf = _require_finite_float(zoom_factor, "zoom_factor")
        if zf <= 0.0:
            raise ContractValidationError(f"zoom_factor must be > 0, got {zf}.")
        anchor_x = max(self.timeline_left_px, min(self.viewport_width_px, x))
        anchor_frame = self.x_to_frame(anchor_x)
        new_fpp = max(
            self.min_frames_per_pixel,
            min(self.max_frames_per_pixel, self.frames_per_pixel * zf),
        )
        new_visible = self.waveform_width_px * new_fpp
        new_max_start = max(0.0, float(self.max_timeline_frames) - new_visible)
        raw_start = anchor_frame - (anchor_x - self.timeline_left_px) * new_fpp
        new_start = max(0.0, min(new_max_start, raw_start))
        return replace(self, start_frame=new_start, frames_per_pixel=new_fpp)

    def pan_by_pixels(self, delta_x_px: float) -> TimelineViewport:
        """Pan horizontally; positive ``delta_x_px`` drags content right (earlier start)."""
        dx = _require_finite_float(delta_x_px, "delta_x_px")
        raw_start = self.start_frame - dx * self.frames_per_pixel
        return replace(self, start_frame=self.clamped_start_frame(raw_start))

    def pan_to_frame(self, start_frame: float) -> TimelineViewport:
        """Jump viewport start to ``start_frame``, clamped cleanly to timeline bounds."""
        sf = _require_finite_float(start_frame, "start_frame")
        return replace(self, start_frame=self.clamped_start_frame(sf))

    def with_size(
        self,
        width_px: float,
        height_px: float,
        *,
        timeline_left_px: float | None = None,
    ) -> TimelineViewport:
        """Update logical viewport dimensions and re-clamp ``start_frame``."""
        w = max(1.0, _require_finite_float(width_px, "width_px"))
        h = max(1.0, _require_finite_float(height_px, "height_px"))
        left = (
            self.timeline_left_px
            if timeline_left_px is None
            else max(0.0, _require_finite_float(timeline_left_px, "timeline_left_px"))
        )
        wf_w = max(1.0, w - left)
        new_max_start = max(0.0, float(self.max_timeline_frames) - wf_w * self.frames_per_pixel)
        return replace(
            self,
            viewport_width_px=w,
            viewport_height_px=h,
            timeline_left_px=left,
            start_frame=max(0.0, min(new_max_start, self.start_frame)),
        )

    def with_scroll_y(self, scroll_y_px: float, max_scroll_y_px: float) -> TimelineViewport:
        """Update vertical scroll offset clamped to ``[0.0, max_scroll_y_px]``."""
        sy = _require_finite_float(scroll_y_px, "scroll_y_px")
        max_sy = max(0.0, _require_finite_float(max_scroll_y_px, "max_scroll_y_px"))
        return replace(self, scroll_y_px=max(0.0, min(max_sy, sy)))

    def select_mipmap_level(self, header: MipmapPyramidHeader) -> MipmapLevelHeader:
        """Select optimal mipmap LOD level for the current ``frames_per_pixel``."""
        return header.select_level(self.frames_per_pixel)


# ---------------------------------------------------------------------------
# 4. Deterministic Lane Layout & Hit-Testing Geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TimelineLayoutConfig:
    """Logical-pixel geometry parameters for rulers, track headers, and stem lanes."""

    header_width_px: float = 132.0
    phrase_ruler_height_px: float = 28.0
    beat_ruler_height_px: float = 18.0
    collapsed_lane_height_px: float = 96.0
    expanded_track_header_height_px: float = 22.0
    expanded_sublane_height_px: float = 64.0
    overlaid_lane_height_px: float = 116.0
    track_gap_px: float = 8.0
    lane_gap_px: float = 3.0
    top_padding_px: float = 4.0
    bottom_padding_px: float = 12.0

    def __post_init__(self) -> None:
        if _require_finite_float(self.header_width_px, "header_width_px") < 0.0:
            raise ContractValidationError("header_width_px must be >= 0.0.")
        for name in (
            "phrase_ruler_height_px",
            "beat_ruler_height_px",
            "collapsed_lane_height_px",
            "expanded_track_header_height_px",
            "expanded_sublane_height_px",
            "overlaid_lane_height_px",
        ):
            if _require_finite_float(getattr(self, name), name) <= 0.0:
                raise ContractValidationError(f"{name} must be > 0.0.")
        for name in ("track_gap_px", "lane_gap_px", "top_padding_px", "bottom_padding_px"):
            if _require_finite_float(getattr(self, name), name) < 0.0:
                raise ContractValidationError(f"{name} must be >= 0.0.")

    @property
    def rulers_total_height_px(self) -> float:
        return self.phrase_ruler_height_px + self.beat_ruler_height_px


@dataclass(frozen=True, slots=True)
class Rect2D:
    """Axis-aligned logical-pixel rectangle."""

    x: float
    y: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    def contains_point(self, px: float, py: float) -> bool:
        return self.x <= px <= self.right and self.y <= py <= self.bottom


@dataclass(frozen=True, slots=True)
class LaneLayerItem:
    """Single clip layer inside a ``LaneRect`` (1 per clip; multiple in OVERLAID mode)."""

    clip: StemClip
    layer_index: int
    total_layers: int
    layer_alpha: float
    time_map: ClipTimeMap
    eq: EqShaderMultipliers


@dataclass(frozen=True, slots=True)
class LaneRect:
    """Deterministic layout geometry for one waveform lane (or expanded track header)."""

    track_id: str
    display_mode: LaneDisplayMode
    stem_kind: StemKind | None
    x: float
    y: float
    width: float
    height: float
    header_x: float
    header_width: float
    is_track_header: bool
    is_overlaid: bool
    layers: tuple[LaneLayerItem, ...]

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def clip_ids(self) -> tuple[str, ...]:
        return tuple(layer.clip.clip_id for layer in self.layers)

    @property
    def waveform_rect(self) -> Rect2D:
        return Rect2D(self.x, self.y, self.width, self.height)

    @property
    def header_rect(self) -> Rect2D:
        return Rect2D(self.header_x, self.y, self.header_width, self.height)

    def contains_point(self, px: float, py: float) -> bool:
        return self.waveform_rect.contains_point(px, py)

    def header_contains_point(self, px: float, py: float) -> bool:
        return self.header_width > 0.0 and self.header_rect.contains_point(px, py)


@dataclass(frozen=True, slots=True)
class WarpAnchorHit:
    """Hit-test result identifying a pinned ``WarpAnchor`` on screen."""

    clip_id: str
    track_id: str
    anchor_index: int
    anchor: WarpAnchor
    x_px: float
    y_px: float
    distance_px: float


@dataclass(frozen=True, slots=True)
class ClipEdgeHit:
    """Hit-test result identifying the left (``"in"``) or right (``"out"``) trim edge of a clip."""

    clip: StemClip
    edge: str  # "in" | "out"
    x_px: float
    distance_px: float


@dataclass(frozen=True, slots=True)
class PhraseBlockHit:
    """Hit-test result identifying a phrase block in the top phrase ruler."""

    phrase_index: int
    phrase: PhraseSegment
    timeline_start_frame: int
    timeline_end_frame: int


@dataclass(frozen=True, slots=True)
class LaneMixButtonHit:
    """Hit-test result identifying a direct-manipulation Mute/Solo pill on a lane header."""

    clip_id: str
    track_id: str
    action: str  # "mute" | "solo"
    clip_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.clip_ids:
            object.__setattr__(self, "clip_ids", (self.clip_id,))


@dataclass(frozen=True, slots=True)
class TimelineLayout:
    """Complete computed logical-pixel geometry for rulers, lanes, and vertical scroll bounds."""

    config: TimelineLayoutConfig
    phrase_ruler_rect: Rect2D
    beat_ruler_rect: Rect2D
    lanes: tuple[LaneRect, ...]
    content_height_px: float
    max_scroll_y_px: float

    def hit_test_ruler(self, px: float, py: float) -> bool:
        return self.phrase_ruler_rect.contains_point(px, py) or self.beat_ruler_rect.contains_point(
            px, py
        )

    @staticmethod
    def lane_mix_button_rects(lane: LaneRect) -> tuple[Rect2D, Rect2D] | None:
        """Return ``(mute_rect, solo_rect)`` inside ``lane``'s header gutter, or ``None``."""
        if (
            lane.is_track_header
            or not lane.layers
            or lane.header_width < 108.0
            or lane.height < 44.0
        ):
            return None
        btn_w = 17.0
        btn_h = 15.0
        btn_y = lane.bottom - btn_h - 5.0
        m_x = lane.header_x + lane.header_width - 56.0
        s_x = lane.header_x + lane.header_width - 36.0
        return (
            Rect2D(m_x, btn_y, btn_w, btn_h),
            Rect2D(s_x, btn_y, btn_w, btn_h),
        )

    def hit_test_lane_mix_button(
        self,
        px: float,
        py: float,
        *,
        viewport_height_px: float | None = None,
    ) -> LaneMixButtonHit | None:
        """Return a :class:`LaneMixButtonHit` when ``(px, py)`` hits a visible lane's M/S pill."""
        rulers_bottom = self.config.rulers_total_height_px
        if py < rulers_bottom:
            return None
        if viewport_height_px is not None and py > viewport_height_px:
            return None
        for lane in self.lanes:
            rects = self.lane_mix_button_rects(lane)
            if rects is None:
                continue
            m_rect, s_rect = rects
            if m_rect.y < rulers_bottom:
                continue
            if viewport_height_px is not None and m_rect.bottom > viewport_height_px:
                continue
            clip_ids = tuple(dict.fromkeys(layer.clip.clip_id for layer in lane.layers))
            primary_clip_id = clip_ids[0]
            if m_rect.contains_point(px, py):
                return LaneMixButtonHit(
                    clip_id=primary_clip_id,
                    track_id=lane.track_id,
                    action="mute",
                    clip_ids=clip_ids,
                )
            if s_rect.contains_point(px, py):
                return LaneMixButtonHit(
                    clip_id=primary_clip_id,
                    track_id=lane.track_id,
                    action="solo",
                    clip_ids=clip_ids,
                )
        return None

    def hit_test_collapse_toggle(self, px: float, py: float) -> str | None:
        """Return ``track_id`` if ``(px, py)`` hits a track's left-gutter collapse/expand header."""
        if py < self.config.rulers_total_height_px:
            return None
        for lane in self.lanes:
            if lane.header_contains_point(px, py) and (
                lane.is_track_header
                or lane.display_mode in (LaneDisplayMode.COLLAPSED, LaneDisplayMode.OVERLAID)
            ):
                return lane.track_id
        return None

    def hit_test_lane(self, px: float, py: float) -> LaneRect | None:
        """Return the waveform ``LaneRect`` containing ``(px, py)``, excluding rulers/headers."""
        if py < self.config.rulers_total_height_px:
            return None
        for lane in self.lanes:
            if not lane.is_track_header and lane.contains_point(px, py):
                return lane
        return None

    def hit_test_clip(self, px: float, py: float, viewport: TimelineViewport) -> StemClip | None:
        """Return the topmost ``StemClip`` whose warped span covers ``(px, py)``."""
        lane = self.hit_test_lane(px, py)
        if lane is None or not lane.layers:
            return None
        frame = viewport.x_to_frame(px)
        # Iterate topmost-first so overlaid front layers win click priority
        for layer in reversed(lane.layers):
            if (
                layer.time_map.active_timeline_start_frame
                <= frame
                <= layer.time_map.active_timeline_end_frame
            ):
                return layer.clip
        return None

    def hit_test_warp_anchor(
        self,
        px: float,
        py: float,
        viewport: TimelineViewport,
        *,
        radius_px: float = 10.0,
    ) -> WarpAnchorHit | None:
        """Return the closest visible ``WarpAnchor`` marker within ``radius_px``."""
        if py < self.config.rulers_total_height_px:
            return None
        best: WarpAnchorHit | None = None
        for lane in self.lanes:
            if (
                lane.is_track_header
                or not (lane.y <= py <= lane.bottom)
                or px < lane.x
                or px > lane.right
            ):
                continue
            marker_y = lane.y + min(14.0, lane.height * 0.25)
            for layer in reversed(lane.layers):
                clip = layer.clip
                for idx, anchor in enumerate(clip.time_map):
                    tl_frame = float(clip.timeline_offset_frames + anchor.target_frame)
                    ax = viewport.frame_to_x(tl_frame)
                    if ax < lane.x - radius_px or ax > lane.right + radius_px:
                        continue
                    dx = px - ax
                    dy = py - marker_y
                    # Allow grabbing either the diamond cap or directly along its vertical stem
                    stem_dist = abs(dx) if lane.y <= py <= lane.bottom else math.hypot(dx, dy)
                    cap_dist = math.hypot(dx, dy)
                    dist = min(cap_dist, stem_dist * 1.15)
                    if dist <= radius_px and (best is None or dist < best.distance_px):
                        best = WarpAnchorHit(
                            clip_id=clip.clip_id,
                            track_id=clip.track_id,
                            anchor_index=idx,
                            anchor=anchor,
                            x_px=ax,
                            y_px=marker_y,
                            distance_px=dist,
                        )
        return best

    def hit_test_clip_edge(
        self,
        px: float,
        py: float,
        viewport: TimelineViewport,
        *,
        edge_px: float = 7.0,
        min_clip_width_px: float = 24.0,
    ) -> ClipEdgeHit | None:
        """Return a :class:`ClipEdgeHit` if ``(px, py)`` sits on a clip's left/right trim edge."""
        lane = self.hit_test_lane(px, py)
        if lane is None or not lane.layers:
            return None
        for layer in reversed(lane.layers):
            x0 = viewport.frame_to_x(float(layer.time_map.active_timeline_start_frame))
            x1 = viewport.frame_to_x(float(layer.time_map.active_timeline_end_frame))
            if (x1 - x0) < min_clip_width_px:
                continue
            d_in = abs(px - x0)
            d_out = abs(px - x1)
            if d_in <= edge_px and d_in <= d_out:
                return ClipEdgeHit(clip=layer.clip, edge="in", x_px=x0, distance_px=d_in)
            if d_out <= edge_px:
                return ClipEdgeHit(clip=layer.clip, edge="out", x_px=x1, distance_px=d_out)
        return None

    def hit_test_phrase_block(
        self,
        px: float,
        py: float,
        viewport: TimelineViewport,
        ref_track: SourceTrackRef | None,
        *,
        ref_shift_frames: int = 0,
    ) -> PhraseBlockHit | None:
        """Return a :class:`PhraseBlockHit` when ``(px, py)`` lies inside a phrase ruler pill."""
        if ref_track is None or not ref_track.phrases:
            return None
        if not self.phrase_ruler_rect.contains_point(px, py):
            return None
        frame = viewport.x_to_frame(px)
        for idx, phrase in enumerate(ref_track.phrases):
            if phrase.end_frame + ref_shift_frames <= 0:
                continue
            tl_start = max(0, phrase.start_frame + ref_shift_frames)
            tl_end = max(tl_start + 1, phrase.end_frame + ref_shift_frames)
            if float(tl_start) <= frame <= float(tl_end):
                return PhraseBlockHit(
                    phrase_index=idx,
                    phrase=phrase,
                    timeline_start_frame=tl_start,
                    timeline_end_frame=tl_end,
                )
        return None


def _canonical_stem_sort_key(clip: StemClip) -> tuple[int, int, str]:
    return (_CANONICAL_STEM_RANK.get(clip.stem_kind, 99), clip.timeline_offset_frames, clip.clip_id)


def _make_lane_layers(
    clips: Sequence[StemClip],
    *,
    is_overlaid: bool,
    any_solo_active: bool,
) -> tuple[LaneLayerItem, ...]:
    n = len(clips)
    items: list[LaneLayerItem] = []
    for idx, clip in enumerate(clips):
        alpha = overlaid_layer_alpha(idx, n) if is_overlaid else 1.0
        tmap = ClipTimeMap.from_clip(clip)
        eq = compute_eq_rgb_multipliers(
            clip.isolator,
            gain_db=clip.gain_db,
            muted=clip.muted,
            solo=clip.solo,
            any_solo_active=any_solo_active,
            layer_alpha=alpha,
        )
        items.append(
            LaneLayerItem(
                clip=clip,
                layer_index=idx,
                total_layers=n,
                layer_alpha=alpha,
                time_map=tmap,
                eq=eq,
            )
        )
    return tuple(items)


def compute_timeline_layout(
    manifest: MashupProjectManifest,
    viewport: TimelineViewport,
    lane_modes: Mapping[str, LaneDisplayMode],
    config: TimelineLayoutConfig | None = None,
) -> TimelineLayout:
    """Compute deterministic logical-pixel rects for rulers and all track/stem lanes."""
    cfg = TimelineLayoutConfig() if config is None else config
    header_w = min(cfg.header_width_px, max(0.0, viewport.viewport_width_px - 1.0))
    wf_x = header_w
    wf_w = max(1.0, viewport.viewport_width_px - wf_x)

    phrase_rect = Rect2D(wf_x, 0.0, wf_w, cfg.phrase_ruler_height_px)
    beat_rect = Rect2D(wf_x, cfg.phrase_ruler_height_px, wf_w, cfg.beat_ruler_height_px)

    any_solo_active = any(clip.solo for clip in manifest.clips)
    clips_by_track: dict[str, list[StemClip]] = {t.track_id: [] for t in manifest.tracks}
    for clip in manifest.clips:
        clips_by_track.setdefault(clip.track_id, []).append(clip)

    # First pass computes un-scrolled vertical positions so max_scroll_y is exact
    raw_lanes: list[LaneRect] = []
    cursor_y = cfg.rulers_total_height_px + cfg.top_padding_px

    for track_idx, track in enumerate(manifest.tracks):
        if track_idx > 0:
            cursor_y += cfg.track_gap_px

        mode = lane_modes.get(track.track_id, LaneDisplayMode.COLLAPSED)
        track_clips = clips_by_track.get(track.track_id, [])
        full_mix_clips = [c for c in track_clips if c.stem_kind is StemKind.FULL_MIX]
        stem_clips = sorted(
            (c for c in track_clips if c.stem_kind is not StemKind.FULL_MIX),
            key=_canonical_stem_sort_key,
        )

        if mode is LaneDisplayMode.COLLAPSED:
            if full_mix_clips:
                layers = _make_lane_layers(
                    full_mix_clips,
                    is_overlaid=False,
                    any_solo_active=any_solo_active,
                )
                stem_kind: StemKind | None = StemKind.FULL_MIX
                is_overlaid = False
            elif stem_clips:
                is_overlaid = len(stem_clips) > 1
                layers = _make_lane_layers(
                    stem_clips,
                    is_overlaid=is_overlaid,
                    any_solo_active=any_solo_active,
                )
                stem_kind = None if is_overlaid else stem_clips[0].stem_kind
            else:
                layers = ()
                stem_kind = StemKind.FULL_MIX
                is_overlaid = False

            raw_lanes.append(
                LaneRect(
                    track_id=track.track_id,
                    display_mode=mode,
                    stem_kind=stem_kind,
                    x=wf_x,
                    y=cursor_y,
                    width=wf_w,
                    height=cfg.collapsed_lane_height_px,
                    header_x=0.0,
                    header_width=header_w,
                    is_track_header=False,
                    is_overlaid=is_overlaid,
                    layers=layers,
                )
            )
            cursor_y += cfg.collapsed_lane_height_px

        elif mode is LaneDisplayMode.OVERLAID:
            active_clips = stem_clips if stem_clips else full_mix_clips
            is_overlaid = len(active_clips) > 1
            layers = _make_lane_layers(
                active_clips,
                is_overlaid=is_overlaid,
                any_solo_active=any_solo_active,
            )
            raw_lanes.append(
                LaneRect(
                    track_id=track.track_id,
                    display_mode=mode,
                    stem_kind=None
                    if is_overlaid
                    else (active_clips[0].stem_kind if active_clips else None),
                    x=wf_x,
                    y=cursor_y,
                    width=wf_w,
                    height=cfg.overlaid_lane_height_px,
                    header_x=0.0,
                    header_width=header_w,
                    is_track_header=False,
                    is_overlaid=is_overlaid,
                    layers=layers,
                )
            )
            cursor_y += cfg.overlaid_lane_height_px

        else:  # LaneDisplayMode.EXPANDED_STACKED
            raw_lanes.append(
                LaneRect(
                    track_id=track.track_id,
                    display_mode=mode,
                    stem_kind=None,
                    x=wf_x,
                    y=cursor_y,
                    width=wf_w,
                    height=cfg.expanded_track_header_height_px,
                    header_x=0.0,
                    header_width=header_w,
                    is_track_header=True,
                    is_overlaid=False,
                    layers=(),
                )
            )
            cursor_y += cfg.expanded_track_header_height_px + cfg.lane_gap_px

            sublane_specs: list[tuple[StemKind, list[StemClip]]] = []
            if not stem_clips and full_mix_clips:
                sublane_specs.append((StemKind.FULL_MIX, full_mix_clips))

            by_kind: dict[StemKind, list[StemClip]] = {}
            for clip in stem_clips:
                by_kind.setdefault(clip.stem_kind, []).append(clip)

            is_compact_stem_partition = bool(by_kind) and (
                (
                    StemKind.INSTRUMENTAL in by_kind
                    and StemKind.DRUMS not in by_kind
                    and StemKind.BASS not in by_kind
                    and StemKind.OTHER not in by_kind
                )
                or set(by_kind.keys()).issubset({StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS})
            )
            if is_compact_stem_partition:
                for kind in sorted(by_kind.keys(), key=lambda k: _CANONICAL_STEM_RANK.get(k, 99)):
                    sublane_specs.append((kind, by_kind[kind]))
            else:
                for kind in FOUR_STEM_ORDER:
                    sublane_specs.append((kind, by_kind.pop(kind, [])))
                for extra_kind in sorted(
                    by_kind.keys(), key=lambda k: _CANONICAL_STEM_RANK.get(k, 99)
                ):
                    sublane_specs.append((extra_kind, by_kind[extra_kind]))

            for sub_idx, (kind, sub_clips) in enumerate(sublane_specs):
                if sub_idx > 0:
                    cursor_y += cfg.lane_gap_px
                layers = _make_lane_layers(
                    sub_clips,
                    is_overlaid=False,
                    any_solo_active=any_solo_active,
                )
                raw_lanes.append(
                    LaneRect(
                        track_id=track.track_id,
                        display_mode=mode,
                        stem_kind=kind,
                        x=wf_x,
                        y=cursor_y,
                        width=wf_w,
                        height=cfg.expanded_sublane_height_px,
                        header_x=0.0,
                        header_width=header_w,
                        is_track_header=False,
                        is_overlaid=False,
                        layers=layers,
                    )
                )
                cursor_y += cfg.expanded_sublane_height_px

    content_height_px = cursor_y + cfg.bottom_padding_px
    max_scroll_y = max(0.0, content_height_px - viewport.viewport_height_px)
    scroll_y = max(0.0, min(max_scroll_y, viewport.scroll_y_px))

    shifted_lanes = (
        tuple(replace(lane, y=lane.y - scroll_y) for lane in raw_lanes)
        if scroll_y > 0.0
        else tuple(raw_lanes)
    )
    return TimelineLayout(
        config=cfg,
        phrase_ruler_rect=phrase_rect,
        beat_ruler_rect=beat_rect,
        lanes=shifted_lanes,
        content_height_px=content_height_px,
        max_scroll_y_px=max_scroll_y,
    )


# ---------------------------------------------------------------------------
# 5. Phrase-Quantized Magnetic Snapping with Zoom-Scaled Radius & Hysteresis
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MagneticSnapConfig:
    """Configuration for 4-/8-/16-bar ``allin1`` phrase-quantized magnetic snapping."""

    enabled: bool = True
    phrase_bars: int = 8
    capture_radius_px: float = DEFAULT_SNAP_CAPTURE_RADIUS_PX
    release_hysteresis_px: float = DEFAULT_SNAP_RELEASE_HYSTERESIS_PX
    snap_to_bar1_downbeats: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.phrase_bars, bool) or self.phrase_bars not in SUPPORTED_PHRASE_GRID_BARS:
            raise ContractValidationError(
                f"phrase_bars must be one of {SUPPORTED_PHRASE_GRID_BARS}, "
                f"got {self.phrase_bars!r}."
            )
        cap = _require_finite_float(self.capture_radius_px, "capture_radius_px")
        rel = _require_finite_float(self.release_hysteresis_px, "release_hysteresis_px")
        if cap < 0.0:
            raise ContractValidationError(f"capture_radius_px must be >= 0.0, got {cap}.")
        if rel < cap:
            raise ContractValidationError(
                f"release_hysteresis_px ({rel}) must be >= capture_radius_px ({cap})."
            )


@dataclass(frozen=True, slots=True)
class ActiveSnapGuide:
    """Active magnetic snap target metadata rendered as a vertical guide line on GPU."""

    frame: int
    bar_index: int
    phrase_label: PhraseLabel | None
    distance_frames: int
    is_snapped: bool


def _extrapolated_phrase_candidates(
    raw_frame: int,
    beat_grid: BeatGrid,
    phrases: Sequence[PhraseSegment],
    *,
    phrase_bars: int,
    ref_shift_frames: int,
    snap_to_bar1_downbeats: bool,
) -> list[tuple[int, int, PhraseLabel | None, int]]:
    """Return ``(timeline_frame, bar_index, phrase_label, priority)`` candidates near ``raw_frame``.

    Priority: 0 = explicit ``PhraseSegment`` start, 1 = ``phrase_bars`` grid boundary or
    phrase end, 2 = regular Bar-1 downbeat.
    """
    candidates: dict[int, tuple[int, PhraseLabel | None, int]] = {}

    def _add(frame: int, bar_idx: int, label: PhraseLabel | None, prio: int) -> None:
        if frame < 0:
            return
        prev = candidates.get(frame)
        if prev is None or prio < prev[2]:
            candidates[frame] = (bar_idx, label, prio)

    for phrase in phrases:
        _add(phrase.start_frame + ref_shift_frames, phrase.start_bar, phrase.label, 0)
        _add(phrase.end_frame + ref_shift_frames, phrase.end_bar, phrase.label, 1)

    downbeats = beat_grid.downbeats
    bar_frames = (
        (60.0 / beat_grid.nominal_bpm)
        * float(beat_grid.beats_per_bar)
        * float(beat_grid.sample_rate_hz)
    )

    if downbeats:
        base_bar = downbeats[0].bar_index
        for db in downbeats:
            tl_f = db.sample_frame + ref_shift_frames
            if (db.bar_index - base_bar) % phrase_bars == 0:
                _add(tl_f, db.bar_index, None, 1)
            elif snap_to_bar1_downbeats:
                _add(tl_f, db.bar_index, None, 2)

        # Extrapolate virtual phrase/bar boundaries past beat_grid.total_frames
        last_db = downbeats[-1]
        last_tl = last_db.sample_frame + ref_shift_frames
        if raw_frame > last_tl and bar_frames > 1.0:
            est_bars = max(0, int((raw_frame - last_tl) / bar_frames))
            for delta_bars in range(max(1, est_bars - phrase_bars), est_bars + phrase_bars + 2):
                bar_idx = last_db.bar_index + delta_bars
                tl_f = last_tl + _llround(delta_bars * bar_frames)
                if (bar_idx - base_bar) % phrase_bars == 0:
                    _add(tl_f, bar_idx, None, 1)
                elif snap_to_bar1_downbeats:
                    _add(tl_f, bar_idx, None, 2)
    else:
        origin_tl = beat_grid.first_downbeat_frame + ref_shift_frames
        _add(max(0, origin_tl), 0, None, 1)
        if bar_frames > 1.0:
            est_bars = max(0, int((raw_frame - origin_tl) / bar_frames))
            for bar_idx in range(max(0, est_bars - phrase_bars), est_bars + phrase_bars + 2):
                tl_f = origin_tl + _llround(bar_idx * bar_frames)
                if bar_idx % phrase_bars == 0:
                    _add(tl_f, bar_idx, None, 1)
                elif snap_to_bar1_downbeats:
                    _add(tl_f, bar_idx, None, 2)

    return [(f, bar_i, lbl, prio) for f, (bar_i, lbl, prio) in candidates.items()]


def snap_timeline_frame(
    raw_frame: int,
    beat_grid: BeatGrid | None,
    phrases: Sequence[PhraseSegment],
    viewport: TimelineViewport,
    config: MagneticSnapConfig,
    *,
    ref_clip_offset_frames: int = 0,
    fine_nudge: bool = False,
    previous_snap_guide: ActiveSnapGuide | None = None,
) -> tuple[int, ActiveSnapGuide | None]:
    """Magnetically snap a timeline frame to 4-/8-/16-bar phrases and downbeats.

    Delegates in-range queries directly to ``phrase_align.snap_frame_to_phrase_boundary``,
    guards out-of-range / slipped offsets cleanly with virtual bar extrapolation, scales
    capture/release radii dynamically with ``viewport.frames_per_pixel``, and supports
    ``fine_nudge=True`` (Alt key) for millisecond groove-pocket nudging.
    """
    target = max(0, _require_int(raw_frame, "raw_frame"))
    if beat_grid is None or not config.enabled or fine_nudge:
        return (target, None)

    capture_frames = max(1, _llround(config.capture_radius_px * viewport.frames_per_pixel))
    release_frames = max(
        capture_frames,
        _llround(config.release_hysteresis_px * viewport.frames_per_pixel),
    )

    # Hysteresis latch: stay locked to previous snap target until dragging beyond release radius
    if (
        previous_snap_guide is not None
        and previous_snap_guide.is_snapped
        and abs(target - previous_snap_guide.frame) <= release_frames
    ):
        latched = replace(
            previous_snap_guide,
            distance_frames=abs(target - previous_snap_guide.frame),
        )
        return (latched.frame, latched)

    ref_shift = _require_int(ref_clip_offset_frames, "ref_clip_offset_frames") + (
        beat_grid.slip_offset_frames
    )
    local_frame = target - ref_shift

    # Primary path: delegate directly to phrase_align.snap_frame_to_phrase_boundary when in bounds
    if 0 <= local_frame <= beat_grid.total_frames:
        res = snap_frame_to_phrase_boundary(
            local_frame,
            beat_grid,
            phrases,
            phrase_bars=config.phrase_bars,
            magnetic_radius_frames=capture_frames,
            bypass_snap=False,
        )
        if res.snapped:
            snapped_tl = res.snapped_frame + ref_shift
            if snapped_tl >= 0:
                guide = ActiveSnapGuide(
                    frame=snapped_tl,
                    bar_index=res.bar_index,
                    phrase_label=res.phrase_label,
                    distance_frames=abs(snapped_tl - target),
                    is_snapped=True,
                )
                return (snapped_tl, guide)

        # Optional fallback to regular Bar-1 downbeats within capture radius
        if config.snap_to_bar1_downbeats and beat_grid.downbeats:
            best_db = min(
                beat_grid.downbeats,
                key=lambda db: abs((db.sample_frame + ref_shift) - target),
            )
            db_tl = best_db.sample_frame + ref_shift
            dist = abs(db_tl - target)
            if db_tl >= 0 and dist <= capture_frames:
                guide = ActiveSnapGuide(
                    frame=db_tl,
                    bar_index=best_db.bar_index,
                    phrase_label=None,
                    distance_frames=dist,
                    is_snapped=True,
                )
                return (db_tl, guide)
        return (target, None)

    # Extended/slipped path: target lies outside [ref_shift, ref_shift + beat_grid.total_frames]
    candidates = _extrapolated_phrase_candidates(
        target,
        beat_grid,
        phrases,
        phrase_bars=config.phrase_bars,
        ref_shift_frames=ref_shift,
        snap_to_bar1_downbeats=config.snap_to_bar1_downbeats,
    )
    in_radius = [c for c in candidates if abs(c[0] - target) <= capture_frames]
    if not in_radius:
        return (target, None)
    best_frame, best_bar, best_label, _prio = min(
        in_radius,
        key=lambda c: (c[3], abs(c[0] - target), c[0]),
    )
    guide = ActiveSnapGuide(
        frame=best_frame,
        bar_index=best_bar,
        phrase_label=best_label,
        distance_frames=abs(best_frame - target),
        is_snapped=True,
    )
    return (best_frame, guide)


# ---------------------------------------------------------------------------
# 6. Immutable Undo/Redo Stack & Timeline Controller with Dirty-Path Tracking
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TimelineDocumentSnapshot:
    """Immutable snapshot of editable timeline document state for exact undo/redo."""

    manifest: MashupProjectManifest
    lane_modes: tuple[tuple[str, LaneDisplayMode], ...]

    @classmethod
    def capture(
        cls,
        manifest: MashupProjectManifest,
        lane_modes: Mapping[str, LaneDisplayMode],
    ) -> TimelineDocumentSnapshot:
        ordered = tuple(sorted((k, v) for k, v in lane_modes.items()))
        return cls(manifest=manifest, lane_modes=ordered)

    def lane_modes_dict(self) -> dict[str, LaneDisplayMode]:
        return dict(self.lane_modes)


@dataclass(frozen=True, slots=True)
class _UndoEntry:
    description: str
    before: TimelineDocumentSnapshot
    after: TimelineDocumentSnapshot


class TimelineUndoStack:
    """Bounded undo/redo history with transaction coalescing for pointer/knob drags."""

    def __init__(self, *, max_depth: int = DEFAULT_UNDO_MAX_DEPTH) -> None:
        depth = _require_int(max_depth, "max_depth")
        if depth < 1:
            raise ContractValidationError(f"max_depth must be >= 1, got {depth}.")
        self._max_depth = depth
        self._undo: list[_UndoEntry] = []
        self._redo: list[_UndoEntry] = []
        self._txn_description: str | None = None
        self._txn_before: TimelineDocumentSnapshot | None = None

    @property
    def max_depth(self) -> int:
        return self._max_depth

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_count(self) -> int:
        return len(self._undo)

    @property
    def redo_count(self) -> int:
        return len(self._redo)

    @property
    def in_transaction(self) -> bool:
        return self._txn_before is not None

    @property
    def undo_description(self) -> str | None:
        return self._undo[-1].description if self._undo else None

    @property
    def redo_description(self) -> str | None:
        return self._redo[-1].description if self._redo else None

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
        self._txn_description = None
        self._txn_before = None

    def push(
        self,
        description: str,
        before: TimelineDocumentSnapshot,
        after: TimelineDocumentSnapshot,
    ) -> bool:
        """Record a discrete change if ``after != before`` (deferred during a transaction)."""
        if before == after:
            return False
        if self._txn_before is not None:
            return True
        self._undo.append(_UndoEntry(description=description, before=before, after=after))
        if len(self._undo) > self._max_depth:
            del self._undo[0]
        self._redo.clear()
        return True

    def begin_transaction(self, description: str, before: TimelineDocumentSnapshot) -> None:
        """Begin a coalesced edit transaction (e.g. mouse drag or EQ knob drag)."""
        if self._txn_before is not None:
            raise ContractValidationError("An undo transaction is already active.")
        self._txn_description = description
        self._txn_before = before

    def commit_transaction(self, after: TimelineDocumentSnapshot) -> bool:
        """Finalize an active transaction into a single undo entry if state changed."""
        if self._txn_before is None or self._txn_description is None:
            return False
        before = self._txn_before
        desc = self._txn_description
        self._txn_before = None
        self._txn_description = None
        if before == after:
            return False
        self._undo.append(_UndoEntry(description=desc, before=before, after=after))
        if len(self._undo) > self._max_depth:
            del self._undo[0]
        self._redo.clear()
        return True

    def cancel_transaction(self) -> TimelineDocumentSnapshot | None:
        """Abort an active transaction and return its pre-transaction snapshot to restore."""
        if self._txn_before is None:
            return None
        before = self._txn_before
        self._txn_before = None
        self._txn_description = None
        return before

    def undo(self) -> TimelineDocumentSnapshot | None:
        """Pop the most recent edit and return the snapshot to restore."""
        if not self._undo:
            return None
        entry = self._undo.pop()
        self._redo.append(entry)
        return entry.before

    def redo(self) -> TimelineDocumentSnapshot | None:
        """Re-apply the most recently undone edit and return the snapshot to restore."""
        if not self._redo:
            return None
        entry = self._redo.pop()
        self._undo.append(entry)
        return entry.after


@dataclass(slots=True)
class TimelineDirtyFlags:
    """Separates expensive mipmap/bucket storage uploads from cheap uniform/overlay redraws."""

    buckets_dirty: bool = True
    uniforms_dirty: bool = True

    def mark_buckets(self) -> None:
        self.buckets_dirty = True
        self.uniforms_dirty = True

    def mark_uniforms(self) -> None:
        self.uniforms_dirty = True

    def clear(self) -> None:
        self.buckets_dirty = False
        self.uniforms_dirty = False


@dataclass(slots=True)
class TimelineState:
    """Complete mutable view-model snapshot consumed by the GPU renderer and Qt widget."""

    manifest: MashupProjectManifest
    viewport: TimelineViewport = field(default_factory=TimelineViewport)
    layout_config: TimelineLayoutConfig = field(default_factory=TimelineLayoutConfig)
    snap_config: MagneticSnapConfig = field(default_factory=MagneticSnapConfig)
    lane_modes: dict[str, LaneDisplayMode] = field(default_factory=dict)
    playhead_frame: int = 0
    selected_clip_id: str | None = None
    selected_warp_anchor: tuple[str, int] | None = None  # (clip_id, anchor_index)
    hovered_warp_anchor: tuple[str, int] | None = None  # (clip_id, anchor_index)
    hovered_clip_id: str | None = None
    hovered_clip_edge: tuple[str, str] | None = None  # (clip_id, "in" | "out")
    hovered_phrase_index: int | None = None
    hovered_lane_mix_button: tuple[str, str] | None = None  # (clip_id, "mute" | "solo")
    loop_enabled: bool = False
    loop_start_frame: int = 0
    loop_end_frame: int = 0
    active_snap_guide: ActiveSnapGuide | None = None
    reference_track_id: str | None = None
    interaction_mode: TimelineInteractionMode = TimelineInteractionMode.IDLE

    def __post_init__(self) -> None:
        if self.viewport.sample_rate_hz != self.manifest.sample_rate_hz:
            self.viewport = replace(self.viewport, sample_rate_hz=self.manifest.sample_rate_hz)
        if self.viewport.timeline_left_px != self.layout_config.header_width_px:
            self.viewport = self.viewport.with_size(
                self.viewport.viewport_width_px,
                self.viewport.viewport_height_px,
                timeline_left_px=self.layout_config.header_width_px,
            )
        self.playhead_frame = max(0, _require_int(self.playhead_frame, "playhead_frame"))
        for track in self.manifest.tracks:
            self.lane_modes.setdefault(track.track_id, LaneDisplayMode.COLLAPSED)
        self.sync_max_timeline_frames()

    def track_by_id(self, track_id: str) -> SourceTrackRef | None:
        for track in self.manifest.tracks:
            if track.track_id == track_id:
                return track
        return None

    def clip_by_id(self, clip_id: str) -> StemClip | None:
        for clip in self.manifest.clips:
            if clip.clip_id == clip_id:
                return clip
        return None

    def reference_track(self) -> SourceTrackRef | None:
        """Return the active reference track supplying beatgrid and phrase boundaries."""
        if self.reference_track_id is not None:
            ref = self.track_by_id(self.reference_track_id)
            if ref is not None:
                return ref
        for track in self.manifest.tracks:
            if track.beat_grid is not None or track.phrases:
                return track
        return self.manifest.tracks[0] if self.manifest.tracks else None

    def reference_clip_offset_frames(
        self,
        ref_track_id: str,
        *,
        exclude_clip_id: str | None = None,
    ) -> int:
        """Return the earliest clip timeline offset for ``ref_track_id`` (or 0 if none)."""
        offsets = [
            c.timeline_offset_frames
            for c in self.manifest.clips
            if c.track_id == ref_track_id and c.clip_id != exclude_clip_id
        ]
        return min(offsets) if offsets else 0

    def compute_layout(self) -> TimelineLayout:
        return compute_timeline_layout(
            self.manifest,
            self.viewport,
            self.lane_modes,
            self.layout_config,
        )

    def sync_max_timeline_frames(self) -> None:
        """Expand ``viewport.max_timeline_frames`` to cover all tracks/clips plus headroom."""
        max_end = self.manifest.sample_rate_hz * 60
        for track in self.manifest.tracks:
            max_end = max(max_end, track.duration_frames)
        for clip in self.manifest.clips:
            tmap = ClipTimeMap.from_clip(clip)
            max_end = max(max_end, tmap.active_timeline_end_frame)
        padded = max_end + self.manifest.sample_rate_hz * 16
        if padded != self.viewport.max_timeline_frames:
            new_max_start = max(0.0, float(padded) - self.viewport.visible_frames)
            self.viewport = replace(
                self.viewport,
                max_timeline_frames=padded,
                start_frame=min(self.viewport.start_frame, new_max_start),
            )


class TimelineController:
    """High-level deterministic timeline controller integrating undo/redo and dirty flags."""

    def __init__(
        self,
        state: TimelineState,
        *,
        undo_max_depth: int = DEFAULT_UNDO_MAX_DEPTH,
    ) -> None:
        self._state = state
        self._undo = TimelineUndoStack(max_depth=undo_max_depth)
        self._dirty = TimelineDirtyFlags(buckets_dirty=True, uniforms_dirty=True)
        self._bucket_revision: int = 1
        self._uniform_revision: int = 1

    @property
    def state(self) -> TimelineState:
        return self._state

    @property
    def manifest(self) -> MashupProjectManifest:
        return self._state.manifest

    @property
    def viewport(self) -> TimelineViewport:
        return self._state.viewport

    @property
    def undo_stack(self) -> TimelineUndoStack:
        return self._undo

    @property
    def dirty(self) -> TimelineDirtyFlags:
        return self._dirty

    @property
    def bucket_revision(self) -> int:
        return self._bucket_revision

    @property
    def uniform_revision(self) -> int:
        return self._uniform_revision

    def _mark_buckets_dirty(self) -> None:
        self._dirty.mark_buckets()
        self._bucket_revision += 1
        self._uniform_revision += 1

    def _mark_uniforms_dirty(self) -> None:
        self._dirty.mark_uniforms()
        self._uniform_revision += 1

    def _snapshot(self) -> TimelineDocumentSnapshot:
        return TimelineDocumentSnapshot.capture(self._state.manifest, self._state.lane_modes)

    def _apply_snapshot(self, snapshot: TimelineDocumentSnapshot) -> None:
        self._state.manifest = snapshot.manifest
        self._state.lane_modes = snapshot.lane_modes_dict()
        for track in self._state.manifest.tracks:
            self._state.lane_modes.setdefault(track.track_id, LaneDisplayMode.COLLAPSED)
        if (
            self._state.selected_clip_id is not None
            and self._state.clip_by_id(self._state.selected_clip_id) is None
        ):
            self._state.selected_clip_id = None
        self._validate_selected_warp_anchor()
        self._state.sync_max_timeline_frames()
        layout = self._state.compute_layout()
        self._state.viewport = self._state.viewport.with_scroll_y(
            self._state.viewport.scroll_y_px,
            layout.max_scroll_y_px,
        )
        self._validate_transient_hover_state(layout=layout)
        self._mark_buckets_dirty()

    def _validate_selected_warp_anchor(self) -> None:
        for attr in ("selected_warp_anchor", "hovered_warp_anchor"):
            val = getattr(self._state, attr)
            if val is None:
                continue
            clip_id, idx = val
            clip = self._state.clip_by_id(clip_id)
            if clip is None or not (0 <= idx < len(clip.time_map)):
                setattr(self._state, attr, None)

    def _validate_transient_hover_state(
        self,
        *,
        layout: TimelineLayout | None = None,
        clear_all: bool = False,
    ) -> None:
        """Clear or revalidate transient hover targets after manifest/snapshot mutations."""
        if clear_all:
            self._state.hovered_lane_mix_button = None
            self._state.hovered_clip_id = None
            self._state.hovered_clip_edge = None
            self._state.hovered_phrase_index = None
            self._state.hovered_warp_anchor = None
            return
        if (
            self._state.hovered_clip_id is not None
            and self._state.clip_by_id(self._state.hovered_clip_id) is None
        ):
            self._state.hovered_clip_id = None
        if self._state.hovered_clip_edge is not None:
            edge_cid, _edge_kind = self._state.hovered_clip_edge
            if self._state.clip_by_id(edge_cid) is None:
                self._state.hovered_clip_edge = None
        if self._state.hovered_lane_mix_button is not None:
            mix_cid, _action = self._state.hovered_lane_mix_button
            if self._state.clip_by_id(mix_cid) is None or (
                layout is not None
                and not any(
                    lane.layers
                    and lane.layers[0].clip.clip_id == mix_cid
                    and layout.lane_mix_button_rects(lane) is not None
                    for lane in layout.lanes
                )
            ):
                self._state.hovered_lane_mix_button = None
        if self._state.hovered_phrase_index is not None:
            ref_track = self._state.reference_track()
            phrase_count = len(ref_track.phrases) if ref_track is not None else 0
            if not (0 <= self._state.hovered_phrase_index < phrase_count):
                self._state.hovered_phrase_index = None

    def _replace_clip(self, updated_clip: StemClip) -> MashupProjectManifest:
        clips = tuple(
            updated_clip if c.clip_id == updated_clip.clip_id else c
            for c in self._state.manifest.clips
        )
        return replace(self._state.manifest, clips=clips)

    def _replace_track(self, updated_track: SourceTrackRef) -> MashupProjectManifest:
        tracks = tuple(
            updated_track if t.track_id == updated_track.track_id else t
            for t in self._state.manifest.tracks
        )
        return replace(self._state.manifest, tracks=tracks)

    # -- Transactions & Undo/Redo --

    def begin_transaction(self, description: str) -> None:
        self._undo.begin_transaction(description, self._snapshot())

    def commit_transaction(self) -> bool:
        return self._undo.commit_transaction(self._snapshot())

    def cancel_transaction(self) -> bool:
        before = self._undo.cancel_transaction()
        if before is None:
            return False
        self._state.active_snap_guide = None
        self._apply_snapshot(before)
        return True

    def undo(self) -> bool:
        if self._undo.in_transaction:
            self.cancel_transaction()
            return True
        target = self._undo.undo()
        if target is None:
            return False
        self._state.active_snap_guide = None
        self._apply_snapshot(target)
        return True

    def redo(self) -> bool:
        if self._undo.in_transaction:
            return False
        target = self._undo.redo()
        if target is None:
            return False
        self._state.active_snap_guide = None
        self._apply_snapshot(target)
        return True

    # -- Manifest & Viewport Operations --

    def set_manifest(
        self,
        manifest: MashupProjectManifest,
        *,
        reset_undo: bool = False,
        record_undo: bool = False,
        description: str = "Update manifest",
    ) -> None:
        before = self._snapshot()
        self._state.manifest = manifest
        valid_ids = {t.track_id for t in manifest.tracks}
        self._state.lane_modes = {
            t.track_id: self._state.lane_modes.get(t.track_id, LaneDisplayMode.COLLAPSED)
            for t in manifest.tracks
            if t.track_id in valid_ids
        }
        if self._state.viewport.sample_rate_hz != manifest.sample_rate_hz:
            self._state.viewport = replace(
                self._state.viewport,
                sample_rate_hz=manifest.sample_rate_hz,
            )
        self._state.sync_max_timeline_frames()
        target_scroll_y = 0.0 if reset_undo else self._state.viewport.scroll_y_px
        layout = self._state.compute_layout()
        self._state.viewport = self._state.viewport.with_scroll_y(
            target_scroll_y,
            layout.max_scroll_y_px,
        )
        if (
            self._state.selected_clip_id is not None
            and self._state.clip_by_id(self._state.selected_clip_id) is None
        ):
            self._state.selected_clip_id = None
        self._validate_selected_warp_anchor()
        self._validate_transient_hover_state(layout=layout, clear_all=reset_undo)
        if reset_undo:
            self._undo.clear()
        elif record_undo:
            self._undo.push(description, before, self._snapshot())
        self._mark_buckets_dirty()

    def set_viewport_size(self, width_px: float, height_px: float) -> None:
        w = max(1.0, float(width_px))
        h = max(1.0, float(height_px))
        cur = self._state.viewport
        if math.isclose(cur.viewport_width_px, w, abs_tol=1e-6) and math.isclose(
            cur.viewport_height_px, h, abs_tol=1e-6
        ):
            return
        self._state.viewport = cur.with_size(
            w,
            h,
            timeline_left_px=self._state.layout_config.header_width_px,
        )
        layout = self._state.compute_layout()
        self._state.viewport = self._state.viewport.with_scroll_y(
            self._state.viewport.scroll_y_px,
            layout.max_scroll_y_px,
        )
        self._mark_buckets_dirty()

    def zoom_at_pixel(self, x_px: float, zoom_factor: float) -> TimelineViewport:
        updated = self._state.viewport.zoom_at_pixel(x_px, zoom_factor)
        if updated != self._state.viewport:
            self._state.viewport = updated
            self._mark_buckets_dirty()
        return self._state.viewport

    def pan_by_pixels(self, delta_x_px: float) -> TimelineViewport:
        updated = self._state.viewport.pan_by_pixels(delta_x_px)
        if updated != self._state.viewport:
            self._state.viewport = updated
            self._mark_buckets_dirty()
        return self._state.viewport

    def pan_to_frame(self, start_frame: float) -> TimelineViewport:
        """Jump viewport start directly to ``start_frame`` (clamped to timeline bounds)."""
        updated = self._state.viewport.pan_to_frame(start_frame)
        if updated != self._state.viewport:
            self._state.viewport = updated
            self._mark_buckets_dirty()
        return self._state.viewport

    def set_viewport_range(self, start_frame: float, end_frame: float) -> TimelineViewport:
        """Frame ``[start_frame, end_frame]`` inside the waveform viewport cleanly."""
        s = max(0.0, _require_finite_float(start_frame, "start_frame"))
        e = max(s + 1.0, _require_finite_float(end_frame, "end_frame"))
        vp = self._state.viewport
        req_fpp = (e - s) / vp.waveform_width_px
        clamped_fpp = max(vp.min_frames_per_pixel, min(vp.max_frames_per_pixel, req_fpp))
        new_vis = vp.waveform_width_px * clamped_fpp
        max_start = max(0.0, float(vp.max_timeline_frames) - new_vis)
        clamped_start = max(0.0, min(max_start, s))
        updated = replace(vp, start_frame=clamped_start, frames_per_pixel=clamped_fpp)
        if updated != vp:
            self._state.viewport = updated
            self._mark_buckets_dirty()
        return self._state.viewport

    def scroll_y_by_pixels(self, delta_y_px: float) -> TimelineViewport:
        layout = self._state.compute_layout()
        updated = self._state.viewport.with_scroll_y(
            self._state.viewport.scroll_y_px + delta_y_px,
            layout.max_scroll_y_px,
        )
        if updated != self._state.viewport:
            self._state.viewport = updated
            # Vertical scroll changes lane Y uniforms/rects only, not mipmap bucket slices!
            self._mark_uniforms_dirty()
        return self._state.viewport

    def set_scroll_y(self, scroll_y_px: float) -> TimelineViewport:
        layout = self._state.compute_layout()
        updated = self._state.viewport.with_scroll_y(scroll_y_px, layout.max_scroll_y_px)
        if updated != self._state.viewport:
            self._state.viewport = updated
            self._mark_uniforms_dirty()
        return self._state.viewport

    def zoom_to_fit(self) -> TimelineViewport:
        """Fit full project span into the current logical waveform width."""
        max_end = 0
        for track in self._state.manifest.tracks:
            max_end = max(max_end, track.duration_frames)
        for clip in self._state.manifest.clips:
            max_end = max(max_end, ClipTimeMap.from_clip(clip).active_timeline_end_frame)
        if max_end <= 0:
            max_end = self._state.manifest.sample_rate_hz * 60
        fpp = max(
            self._state.viewport.min_frames_per_pixel,
            min(
                self._state.viewport.max_frames_per_pixel,
                float(max_end) / self._state.viewport.waveform_width_px,
            ),
        )
        updated = replace(self._state.viewport, start_frame=0.0, frames_per_pixel=fpp)
        if updated != self._state.viewport:
            self._state.viewport = updated
            self._mark_buckets_dirty()
        return self._state.viewport

    # -- Fast-Path Playhead, Selection, & Live EQ Updates (ZERO Bucket Re-Upload!) --

    def set_playhead_frame(self, frame: int) -> int:
        """Update playhead position on the fast uniform/overlay path (no bucket upload)."""
        clamped = max(0, _require_int(frame, "frame"))
        if clamped != self._state.playhead_frame:
            self._state.playhead_frame = clamped
            self._mark_uniforms_dirty()
        return self._state.playhead_frame

    def set_selected_clip(self, clip_id: str | None) -> None:
        if clip_id is not None and self._state.clip_by_id(clip_id) is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        if self._state.selected_clip_id != clip_id:
            self._state.selected_clip_id = clip_id
            self._mark_uniforms_dirty()

    def set_hovered_warp_anchor(self, target: tuple[str, int] | None) -> None:
        if self._state.hovered_warp_anchor != target:
            self._state.hovered_warp_anchor = target
            self._mark_uniforms_dirty()

    def set_hovered_clip(self, clip_id: str | None) -> None:
        if self._state.hovered_clip_id != clip_id:
            self._state.hovered_clip_id = clip_id
            self._mark_uniforms_dirty()

    def set_hovered_clip_edge(self, edge: tuple[str, str] | None) -> None:
        if self._state.hovered_clip_edge != edge:
            self._state.hovered_clip_edge = edge
            self._mark_uniforms_dirty()

    def set_hovered_phrase_index(self, phrase_index: int | None) -> None:
        if self._state.hovered_phrase_index != phrase_index:
            self._state.hovered_phrase_index = phrase_index
            self._mark_uniforms_dirty()

    def set_hovered_lane_mix_button(self, target: tuple[str, str] | None) -> None:
        if self._state.hovered_lane_mix_button != target:
            self._state.hovered_lane_mix_button = target
            self._mark_uniforms_dirty()

    def set_loop_region(
        self,
        start_frame: int,
        end_frame: int,
        *,
        enabled: bool = True,
    ) -> tuple[bool, int, int]:
        """Configure playback loop brace ``[start_frame, end_frame]`` on the fast uniform path."""
        s = max(0, _require_int(start_frame, "start_frame"))
        e = max(0, _require_int(end_frame, "end_frame"))
        if e <= s:
            s, e = 0, 0
            en = False
        else:
            en = bool(enabled)
        if (
            self._state.loop_enabled != en
            or self._state.loop_start_frame != s
            or self._state.loop_end_frame != e
        ):
            self._state.loop_enabled = en
            self._state.loop_start_frame = s
            self._state.loop_end_frame = e
            self._mark_uniforms_dirty()
        return (self._state.loop_enabled, self._state.loop_start_frame, self._state.loop_end_frame)

    def set_loop_enabled(self, enabled: bool) -> bool:
        """Toggle playback loop brace (auto-initializes an 8-bar default loop if unset)."""
        flag = bool(enabled)
        if flag and self._state.loop_end_frame <= self._state.loop_start_frame:
            sr = self._state.manifest.sample_rate_hz
            bpm = max(1.0, self._state.manifest.master_bpm)
            eight_bars = round((60.0 / bpm) * 32.0 * float(sr))
            start = max(0, self._state.playhead_frame)
            ref = self._state.reference_track()
            if ref is not None and ref.phrases:
                ref_shift = self._state.reference_clip_offset_frames(ref.track_id) + (
                    ref.beat_grid.slip_offset_frames if ref.beat_grid is not None else 0
                )
                visible_phrases = [p for p in ref.phrases if (p.end_frame + ref_shift) > 0]
                if visible_phrases:
                    matched = next(
                        (
                            p
                            for p in visible_phrases
                            if (p.start_frame + ref_shift) <= start < (p.end_frame + ref_shift)
                        ),
                        visible_phrases[0],
                    )
                    s = max(0, matched.start_frame + ref_shift)
                    e = max(s + 1, matched.end_frame + ref_shift)
                else:
                    s = start
                    e = start + max(sr, eight_bars)
            else:
                s = start
                e = start + max(sr, eight_bars)
            self._state.loop_start_frame = s
            self._state.loop_end_frame = e
        if self._state.loop_enabled != flag:
            self._state.loop_enabled = flag
            self._mark_uniforms_dirty()
        return self._state.loop_enabled

    def set_selected_warp_anchor(self, target: tuple[str, int] | None) -> None:
        if self._state.selected_warp_anchor != target:
            self._state.selected_warp_anchor = target
            self._mark_uniforms_dirty()

    def set_active_snap_guide(self, guide: ActiveSnapGuide | None) -> None:
        if self._state.active_snap_guide != guide:
            self._state.active_snap_guide = guide
            self._mark_uniforms_dirty()

    def set_snap_config(self, config: MagneticSnapConfig) -> None:
        self._state.snap_config = config
        self._mark_uniforms_dirty()

    def set_clip_isolator(
        self,
        clip_id: str,
        isolator: IsolatorSettings,
        *,
        record_undo: bool = True,
    ) -> StemClip:
        """Update a clip's 3-band EQ isolator on the fast uniform path (no bucket upload)."""
        clip = self._state.clip_by_id(clip_id)
        if clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        if clip.isolator == isolator:
            return clip
        before = self._snapshot()
        updated_clip = replace(clip, isolator=isolator)
        self._state.manifest = self._replace_clip(updated_clip)
        if record_undo:
            self._undo.push(f"EQ isolator ({clip_id})", before, self._snapshot())
        self._mark_uniforms_dirty()
        return updated_clip

    def set_clip_mix_state(
        self,
        clip_id: str,
        *,
        gain_db: float | None = None,
        muted: bool | None = None,
        solo: bool | None = None,
        record_undo: bool = True,
    ) -> StemClip:
        """Update a clip's gain, mute, or solo state on the fast uniform path."""
        clip = self._state.clip_by_id(clip_id)
        if clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        new_gain = clip.gain_db if gain_db is None else float(gain_db)
        new_muted = clip.muted if muted is None else bool(muted)
        new_solo = clip.solo if solo is None else bool(solo)
        if new_gain == clip.gain_db and new_muted == clip.muted and new_solo == clip.solo:
            return clip
        before = self._snapshot()
        updated_clip = replace(clip, gain_db=new_gain, muted=new_muted, solo=new_solo)
        self._state.manifest = self._replace_clip(updated_clip)
        if record_undo:
            self._undo.push(f"Mix state ({clip_id})", before, self._snapshot())
        self._mark_uniforms_dirty()
        return updated_clip

    # -- Lane Mode, Arrangement, Snapping, Beatgrid Slip, & Warp Anchors --

    def set_track_lane_mode(
        self,
        track_id: str,
        mode: LaneDisplayMode,
        *,
        record_undo: bool = True,
    ) -> LaneDisplayMode:
        if self._state.track_by_id(track_id) is None:
            raise ContractValidationError(f"Unknown track_id: {track_id!r}.")
        cur = self._state.lane_modes.get(track_id, LaneDisplayMode.COLLAPSED)
        if cur is mode:
            return mode
        before = self._snapshot()
        self._state.lane_modes[track_id] = mode
        if record_undo:
            self._undo.push(f"Lane mode {mode.value} ({track_id})", before, self._snapshot())
        layout = self._state.compute_layout()
        self._state.viewport = self._state.viewport.with_scroll_y(
            self._state.viewport.scroll_y_px,
            layout.max_scroll_y_px,
        )
        self._mark_buckets_dirty()
        return mode

    def cycle_track_lane_mode(
        self,
        track_id: str,
        *,
        record_undo: bool = True,
    ) -> LaneDisplayMode:
        cur = self._state.lane_modes.get(track_id, LaneDisplayMode.COLLAPSED)
        return self.set_track_lane_mode(track_id, cur.next_mode(), record_undo=record_undo)

    def move_clip(
        self,
        clip_id: str,
        raw_timeline_offset_frames: int,
        *,
        fine_nudge: bool = False,
        record_undo: bool = True,
    ) -> tuple[StemClip, ActiveSnapGuide | None]:
        """Move a clip with optional phrase-quantized magnetic snapping (Alt bypasses)."""
        clip = self._state.clip_by_id(clip_id)
        if clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        raw_offset = max(0, _require_int(raw_timeline_offset_frames, "raw_timeline_offset_frames"))

        ref_track = self._state.reference_track()
        ref_grid = ref_track.beat_grid if ref_track is not None else None
        ref_phrases = ref_track.phrases if ref_track is not None else ()
        ref_offset = (
            self._state.reference_clip_offset_frames(
                ref_track.track_id,
                exclude_clip_id=clip.clip_id if ref_track.track_id == clip.track_id else None,
            )
            if ref_track is not None
            else 0
        )

        snapped_frame, guide = snap_timeline_frame(
            raw_offset,
            ref_grid,
            ref_phrases,
            self._state.viewport,
            self._state.snap_config,
            ref_clip_offset_frames=ref_offset,
            fine_nudge=fine_nudge,
            previous_snap_guide=self._state.active_snap_guide,
        )
        self._state.active_snap_guide = guide

        if snapped_frame == clip.timeline_offset_frames:
            self._mark_uniforms_dirty()
            return (clip, guide)

        before = self._snapshot()
        updated_clip = replace(clip, timeline_offset_frames=snapped_frame)
        self._state.manifest = self._replace_clip(updated_clip)
        self._state.sync_max_timeline_frames()
        if record_undo:
            self._undo.push(f"Move clip ({clip_id})", before, self._snapshot())
        self._mark_buckets_dirty()
        return (updated_clip, guide)

    def set_beatgrid_slip(
        self,
        track_id: str,
        slip_offset_frames: int,
        *,
        record_undo: bool = True,
    ) -> BeatGrid:
        """Set a track's whole-grid slip offset (fast uniform/overlay path)."""
        track = self._state.track_by_id(track_id)
        if track is None:
            raise ContractValidationError(f"Unknown track_id: {track_id!r}.")
        if track.beat_grid is None:
            raise ContractValidationError(f"Track {track_id!r} has no BeatGrid to slip.")
        new_grid = slip_beatgrid_offset(track.beat_grid, slip_offset_frames)
        if new_grid == track.beat_grid:
            return new_grid
        before = self._snapshot()
        updated_track = replace(track, beat_grid=new_grid)
        self._state.manifest = self._replace_track(updated_track)
        if record_undo:
            self._undo.push(f"Slip beatgrid ({track_id})", before, self._snapshot())
        self._mark_uniforms_dirty()
        return new_grid

    def slip_beatgrid(
        self,
        track_id: str,
        delta_frames: int,
        *,
        record_undo: bool = True,
    ) -> BeatGrid:
        """Shift a track's beatgrid by ``delta_frames`` relative to its current slip offset."""
        track = self._state.track_by_id(track_id)
        if track is None or track.beat_grid is None:
            raise ContractValidationError(f"Track {track_id!r} has no BeatGrid to slip.")
        delta = _require_int(delta_frames, "delta_frames")
        return self.set_beatgrid_slip(
            track_id,
            track.beat_grid.slip_offset_frames + delta,
            record_undo=record_undo,
        )

    def pin_warp_anchor(
        self,
        clip_id: str,
        source_frame: int,
        target_frame: int | None = None,
        *,
        min_spacing_frames: int = 1,
        record_undo: bool = True,
    ) -> StemClip:
        """Pin a new strictly monotonic clip-relative ``WarpAnchor`` on ``clip_id``."""
        clip = self._state.clip_by_id(clip_id)
        if clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        before = self._snapshot()
        updated_clip = pin_warp_anchor_in_clip(
            clip,
            source_frame,
            target_frame,
            min_spacing_frames=min_spacing_frames,
        )
        self._state.manifest = self._replace_clip(updated_clip)
        self._state.sync_max_timeline_frames()
        # Select newly pinned anchor
        new_idx = next(
            i for i, a in enumerate(updated_clip.time_map) if a.source_frame == source_frame
        )
        self._state.selected_warp_anchor = (clip_id, new_idx)
        if record_undo:
            self._undo.push(f"Pin warp anchor ({clip_id})", before, self._snapshot())
        self._mark_buckets_dirty()
        return updated_clip

    def move_warp_anchor(
        self,
        clip_id: str,
        anchor_index: int,
        new_target_frame: int,
        *,
        clamp_to_neighbors: bool = True,
        min_spacing_frames: int = 1,
        record_undo: bool = True,
    ) -> StemClip:
        """Drag an existing ``WarpAnchor`` with strict neighbor monotonicity enforcement."""
        clip = self._state.clip_by_id(clip_id)
        if clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        updated_clip = move_warp_anchor_in_clip(
            clip,
            anchor_index,
            new_target_frame,
            clamp_to_neighbors=clamp_to_neighbors,
            min_spacing_frames=min_spacing_frames,
        )
        if updated_clip == clip:
            return clip
        before = self._snapshot()
        self._state.manifest = self._replace_clip(updated_clip)
        self._state.sync_max_timeline_frames()
        if record_undo:
            self._undo.push(f"Move warp anchor ({clip_id})", before, self._snapshot())
        self._mark_buckets_dirty()
        return updated_clip

    def remove_warp_anchor(
        self,
        clip_id: str,
        anchor_index: int,
        *,
        record_undo: bool = True,
    ) -> StemClip:
        """Delete an existing ``WarpAnchor`` from ``clip_id``."""
        clip = self._state.clip_by_id(clip_id)
        if clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        before = self._snapshot()
        updated_clip = remove_warp_anchor_in_clip(clip, anchor_index)
        self._state.manifest = self._replace_clip(updated_clip)
        self._state.sync_max_timeline_frames()
        if (
            self._state.selected_clip_id is not None
            and self._state.clip_by_id(self._state.selected_clip_id) is None
        ):
            self._state.selected_clip_id = None
        self._validate_selected_warp_anchor()
        if record_undo:
            self._undo.push(f"Remove warp anchor ({clip_id})", before, self._snapshot())
        self._mark_buckets_dirty()
        return updated_clip

    def remove_clip(
        self,
        clip_id: str,
        *,
        record_undo: bool = True,
    ) -> StemClip:
        """Remove a clip from the timeline manifest cleanly (undoable)."""
        clip = self._state.clip_by_id(clip_id)
        if clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        before = self._snapshot()
        remaining = tuple(c for c in self._state.manifest.clips if c.clip_id != clip_id)
        self._state.manifest = replace(self._state.manifest, clips=remaining)
        if self._state.selected_clip_id == clip_id:
            self._state.selected_clip_id = remaining[0].clip_id if remaining else None
        self._validate_selected_warp_anchor()
        self._state.sync_max_timeline_frames()
        layout = self._state.compute_layout()
        self._state.viewport = self._state.viewport.with_scroll_y(
            self._state.viewport.scroll_y_px,
            layout.max_scroll_y_px,
        )
        self._validate_transient_hover_state(layout=layout)
        if record_undo:
            self._undo.push(f"Remove clip ({clip_id})", before, self._snapshot())
        self._mark_buckets_dirty()
        return clip

    def duplicate_clip(
        self,
        clip_id: str,
        *,
        timeline_offset_frames: int | None = None,
        record_undo: bool = True,
    ) -> StemClip:
        """Duplicate ``clip_id`` onto the timeline immediately after its warped end."""
        clip = self._state.clip_by_id(clip_id)
        if clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        existing_ids = {c.clip_id for c in self._state.manifest.clips}
        base = f"{clip.clip_id}-copy"
        candidate = base
        counter = 2
        while candidate in existing_ids:
            candidate = f"{base}-{counter}"
            counter += 1

        if timeline_offset_frames is None:
            tmap = ClipTimeMap.from_clip(clip)
            next_offset = max(0, int(tmap.active_timeline_end_frame))
        else:
            next_offset = max(0, _require_int(timeline_offset_frames, "timeline_offset_frames"))

        before = self._snapshot()
        cloned = replace(
            clip,
            clip_id=candidate,
            timeline_offset_frames=next_offset,
        )
        self._state.manifest = replace(
            self._state.manifest,
            clips=(*self._state.manifest.clips, cloned),
        )
        self._state.selected_clip_id = cloned.clip_id
        self._state.selected_warp_anchor = None
        self._state.sync_max_timeline_frames()
        if record_undo:
            self._undo.push(f"Duplicate clip ({clip_id})", before, self._snapshot())
        self._mark_buckets_dirty()
        return cloned

    @staticmethod
    def _prune_collinear_unpinned_tail(
        anchors: list[WarpAnchor],
        end_s: int,
        end_t: int,
    ) -> None:
        """Drop trailing unpinned collinear boundary anchors before appending ``(end_s, end_t)``."""
        while anchors and (not anchors[-1].pinned) and anchors[-1].source_frame < end_s:
            cand = anchors[-1]
            if len(anchors) >= 2:
                prev_s = float(anchors[-2].source_frame)
                prev_t = float(anchors[-2].target_frame)
            elif cand.source_frame > 0 and cand.target_frame > 0:
                prev_s = 0.0
                prev_t = 0.0
            else:
                break
            denom = float(end_s) - prev_s
            if denom <= 0.0:
                break
            interp_t = prev_t + (float(cand.source_frame) - prev_s) * (
                (float(end_t) - prev_t) / denom
            )
            if abs(interp_t - float(cand.target_frame)) <= 1.0:
                anchors.pop()
            else:
                break

    @staticmethod
    def _prune_collinear_unpinned_head(
        anchors: list[WarpAnchor],
        start_s: int = 0,
        start_t: int = 0,
    ) -> None:
        """Drop leading unpinned collinear boundary anchors after ``(start_s, start_t)``."""
        while len(anchors) >= 2 and (not anchors[0].pinned):
            cand = anchors[0]
            nxt = anchors[1]
            denom = float(nxt.source_frame - start_s)
            if denom <= 0.0:
                break
            interp_t = float(start_t) + (float(cand.source_frame - start_s)) * (
                float(nxt.target_frame - start_t) / denom
            )
            if abs(interp_t - float(cand.target_frame)) <= 1.0:
                anchors.pop(0)
            else:
                break

    def trim_clip_in(
        self,
        clip_id: str,
        raw_timeline_start_frame: int,
        *,
        fine_nudge: bool = False,
        min_clip_frames: int = 256,
        record_undo: bool = True,
        base_clip: StemClip | None = None,
    ) -> tuple[StemClip, ActiveSnapGuide | None]:
        """Non-destructively trim a clip's left (in) edge while keeping audio timeline-locked."""
        live_clip = self._state.clip_by_id(clip_id)
        if live_clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        clip = live_clip if base_clip is None else base_clip
        if clip.clip_id != clip_id:
            raise ContractValidationError(
                f"base_clip.clip_id ({clip.clip_id!r}) must match clip_id ({clip_id!r})."
            )
        min_len = max(1, _require_int(min_clip_frames, "min_clip_frames"))
        raw_start = max(0, _require_int(raw_timeline_start_frame, "raw_timeline_start_frame"))

        ref_track = self._state.reference_track()
        ref_grid = ref_track.beat_grid if ref_track is not None else None
        ref_phrases = ref_track.phrases if ref_track is not None else ()
        ref_offset = (
            self._state.reference_clip_offset_frames(
                ref_track.track_id,
                exclude_clip_id=clip.clip_id if ref_track.track_id == clip.track_id else None,
            )
            if ref_track is not None
            else 0
        )
        snapped_start, guide = snap_timeline_frame(
            raw_start,
            ref_grid,
            ref_phrases,
            self._state.viewport,
            self._state.snap_config,
            ref_clip_offset_frames=ref_offset,
            fine_nudge=fine_nudge,
            previous_snap_guide=self._state.active_snap_guide,
        )
        self._state.active_snap_guide = guide

        curr_len = clip.source_out_frame - clip.source_in_frame
        effective_min = min(min_len, curr_len)
        max_in = max(0, clip.source_out_frame - effective_min)

        tmap = ClipTimeMap.from_clip(clip)
        if not clip.time_map:
            delta = snapped_start - clip.timeline_offset_frames
            desired_in = clip.source_in_frame + delta
            clamped_in = max(0, min(max_in, desired_in))
            applied_delta = clamped_in - clip.source_in_frame
            new_offset = clip.timeline_offset_frames + applied_delta
            if new_offset < 0:
                shift_fix = -new_offset
                new_offset = 0
                clamped_in = min(max_in, clamped_in + shift_fix)
            updated = replace(
                clip,
                source_in_frame=clamped_in,
                timeline_offset_frames=new_offset,
            )
        else:
            abs_src = _llround(
                tmap.timeline_to_source_frame(float(snapped_start), clip_relative=False)
            )
            min_in = 0
            if tmap.source_to_timeline_frame(0.0, clip_relative=False) < 0.0:
                min_in = max(
                    0,
                    math.ceil(tmap.timeline_to_source_frame(0.0, clip_relative=False)),
                )
            while (
                min_in < max_in
                and _llround(tmap.source_to_timeline_frame(float(min_in), clip_relative=False)) < 0
            ):
                min_in += 1
            if min_in >= clip.source_out_frame:
                updated = clip
            else:
                clamped_in = max(min_in, min(max_in, abs_src))
                delta_src = clamped_in - clip.source_in_frame
                new_tl_start = max(
                    0,
                    _llround(tmap.source_to_timeline_frame(float(clamped_in), clip_relative=False)),
                )
                delta_tgt = new_tl_start - clip.timeline_offset_frames
                new_len = clip.source_out_frame - clamped_in

                if (
                    clamped_in == clip.source_in_frame
                    and new_tl_start == clip.timeline_offset_frames
                ):
                    updated = clip
                else:
                    start_pinned = False
                    rebased: list[WarpAnchor] = []
                    for a in clip.time_map:
                        ns = a.source_frame - delta_src
                        nt = a.target_frame - delta_tgt
                        if ns == 0 and nt == 0:
                            start_pinned = a.pinned
                        elif 0 < ns <= new_len and nt > 0:
                            rebased.append(
                                WarpAnchor(source_frame=ns, target_frame=nt, pinned=a.pinned)
                            )
                    if not rebased or rebased[-1].source_frame < new_len:
                        old_len = float(clip.source_out_frame - clip.source_in_frame)
                        end_t = max(
                            (rebased[-1].target_frame + 1) if rebased else 1,
                            _llround(tmap.clip_source_to_target(old_len)) - delta_tgt,
                        )
                        self._prune_collinear_unpinned_tail(rebased, new_len, end_t)
                        end_t = max((rebased[-1].target_frame + 1) if rebased else 1, end_t)
                        rebased.append(
                            WarpAnchor(source_frame=new_len, target_frame=end_t, pinned=False)
                        )
                    self._prune_collinear_unpinned_head(rebased, 0, 0)
                    new_time_map = (
                        WarpAnchor(source_frame=0, target_frame=0, pinned=start_pinned),
                        *rebased,
                    )
                    updated = replace(
                        clip,
                        source_in_frame=clamped_in,
                        timeline_offset_frames=new_tl_start,
                        time_map=new_time_map,
                    )
                    ClipTimeMap.from_clip(updated)

        if updated == live_clip:
            self._mark_uniforms_dirty()
            return (live_clip, guide)

        before = self._snapshot()
        self._state.manifest = self._replace_clip(updated)
        self._state.sync_max_timeline_frames()
        self._validate_selected_warp_anchor()
        if record_undo:
            self._undo.push(f"Trim clip in ({clip_id})", before, self._snapshot())
        self._mark_buckets_dirty()
        return (updated, guide)

    def trim_clip_out(
        self,
        clip_id: str,
        raw_timeline_end_frame: int,
        *,
        fine_nudge: bool = False,
        min_clip_frames: int = 256,
        record_undo: bool = True,
        base_clip: StemClip | None = None,
    ) -> tuple[StemClip, ActiveSnapGuide | None]:
        """Non-destructively trim a clip's right (out) edge within track bounds."""
        live_clip = self._state.clip_by_id(clip_id)
        if live_clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")
        clip = live_clip if base_clip is None else base_clip
        if clip.clip_id != clip_id:
            raise ContractValidationError(
                f"base_clip.clip_id ({clip.clip_id!r}) must match clip_id ({clip_id!r})."
            )
        track = self._state.track_by_id(clip.track_id)
        max_source_out = track.duration_frames if track is not None else clip.source_out_frame
        min_len = max(1, _require_int(min_clip_frames, "min_clip_frames"))
        raw_end = max(0, _require_int(raw_timeline_end_frame, "raw_timeline_end_frame"))

        ref_track = self._state.reference_track()
        ref_grid = ref_track.beat_grid if ref_track is not None else None
        ref_phrases = ref_track.phrases if ref_track is not None else ()
        ref_offset = (
            self._state.reference_clip_offset_frames(
                ref_track.track_id,
                exclude_clip_id=clip.clip_id if ref_track.track_id == clip.track_id else None,
            )
            if ref_track is not None
            else 0
        )
        snapped_end, guide = snap_timeline_frame(
            raw_end,
            ref_grid,
            ref_phrases,
            self._state.viewport,
            self._state.snap_config,
            ref_clip_offset_frames=ref_offset,
            fine_nudge=fine_nudge,
            previous_snap_guide=self._state.active_snap_guide,
        )
        self._state.active_snap_guide = guide

        curr_len = clip.source_out_frame - clip.source_in_frame
        effective_min = min(min_len, curr_len)
        tmap = ClipTimeMap.from_clip(clip)
        min_out = min(max_source_out, clip.source_in_frame + effective_min)

        if not clip.time_map:
            desired_len = snapped_end - clip.timeline_offset_frames
            clamped_out = max(min_out, min(max_source_out, clip.source_in_frame + desired_len))
            updated = replace(clip, source_out_frame=clamped_out)
        else:
            abs_src = _llround(
                tmap.timeline_to_source_frame(float(snapped_end), clip_relative=False)
            )
            min_out_warped = min_out
            if tmap.source_origin > 0:
                min_out_warped = min(
                    max_source_out,
                    max(min_out, clip.source_in_frame + tmap.source_origin + 1),
                )
            clamped_out = max(min_out_warped, min(max_source_out, abs_src))
            new_len = clamped_out - clip.source_in_frame

            if clamped_out == clip.source_out_frame:
                updated = clip
            else:
                kept = [a for a in clip.time_map if a.source_frame <= new_len]
                if not kept or kept[-1].source_frame < new_len:
                    end_t = max(
                        (kept[-1].target_frame + 1) if kept else 1,
                        _llround(tmap.clip_source_to_target(float(new_len))),
                    )
                    self._prune_collinear_unpinned_tail(kept, new_len, end_t)
                    end_t = max((kept[-1].target_frame + 1) if kept else 1, end_t)
                    kept.append(WarpAnchor(source_frame=new_len, target_frame=end_t, pinned=False))
                if not kept or (kept[0].source_frame > 0 and kept[0].target_frame > 0):
                    kept.insert(0, WarpAnchor(source_frame=0, target_frame=0, pinned=False))
                new_time_map = tuple(kept)
                updated = replace(clip, source_out_frame=clamped_out, time_map=new_time_map)
                ClipTimeMap.from_clip(updated)

        if updated == live_clip:
            self._mark_uniforms_dirty()
            return (live_clip, guide)

        before = self._snapshot()
        self._state.manifest = self._replace_clip(updated)
        self._state.sync_max_timeline_frames()
        self._validate_selected_warp_anchor()
        if record_undo:
            self._undo.push(f"Trim clip out ({clip_id})", before, self._snapshot())
        self._mark_buckets_dirty()
        return (updated, guide)


__all__ = [
    "DEFAULT_FRAMES_PER_PIXEL",
    "DEFAULT_SNAP_CAPTURE_RADIUS_PX",
    "DEFAULT_SNAP_RELEASE_HYSTERESIS_PX",
    "DEFAULT_UNDO_MAX_DEPTH",
    "FOUR_STEM_ORDER",
    "FULL_KILL_DB_THRESHOLD",
    "MAX_FRAMES_PER_PIXEL",
    "MIN_FRAMES_PER_PIXEL",
    "MUTED_LAYER_ALPHA",
    "OVERLAID_MIN_LAYER_ALPHA",
    "OVERLAID_PORTER_DUFF_WEIGHT",
    "PHRASE_COLORS_RGBA",
    "STEM_BADGE_COLORS_RGBA",
    "ActiveSnapGuide",
    "ClipEdgeHit",
    "ClipTimeMap",
    "EqShaderMultipliers",
    "LaneDisplayMode",
    "LaneLayerItem",
    "LaneMixButtonHit",
    "LaneRect",
    "MagneticSnapConfig",
    "PhraseBlockHit",
    "Rect2D",
    "TimelineController",
    "TimelineDirtyFlags",
    "TimelineDocumentSnapshot",
    "TimelineInteractionMode",
    "TimelineLayout",
    "TimelineLayoutConfig",
    "TimelineState",
    "TimelineUndoStack",
    "TimelineViewport",
    "WarpAnchorHit",
    "compute_eq_rgb_multipliers",
    "compute_timeline_layout",
    "mapped_beat_timeline_frames",
    "master_beat_to_timeline_frame",
    "move_warp_anchor_in_clip",
    "overlaid_layer_alpha",
    "pin_warp_anchor_in_clip",
    "remove_warp_anchor_in_clip",
    "slip_beatgrid_offset",
    "snap_timeline_frame",
    "source_to_timeline_frame",
    "timeline_frames_to_master_beats",
    "timeline_to_source_frame",
]
