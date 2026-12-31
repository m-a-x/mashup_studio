"""Virtualized PySide6 Model/View data models and Harmonic Match ViewModel.

Implements Phase 5 Step 3 data-model layer under Licensing Track B (``PySide6`` LGPLv3,
stdlib, and internal ``mashup_studio`` modules only):

- :class:`TrackLibraryTableModel` & :class:`TrackLibraryFilterProxyModel`: true Qt
  Model/View virtualization over 5,000+ ``TrackAnalysisRecord`` rows backed by
  :class:`mashup_studio.storage.TrackAnalysisStore`, with O(1) visible-cell lookup,
  fast text/BPM (including 0.5x/2x half/double-time)/Camelot compatibility filtering,
  numeric sorting, and native drag-and-drop MIME serialization.
- :class:`HarmonicMatchBadgeState` & :class:`HarmonicMatchViewModel`: wraps
  :func:`mashup_studio.mir_harmony.solve_camelot_transposition` with A440 micro-tuning
  compensation (including semitone carry for extreme detuning), 3 vocal safety tiers,
  mandatory formant locking at ``>= 3 st``, and atomic Split-Transposition manifest
  construction across vocal and pitched companion stems.
- :class:`ModelCatalogTableModel` & :class:`ExcludedModelsTableModel`: Track-B model
  catalog and read-only non-commercial exclusion audit models wrapping
  :class:`mashup_studio.model_manager.ModelManager` with zero network I/O on open.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING, Final

from PySide6 import QtCore, QtGui

from mashup_studio.contracts import (
    DEFAULT_CONCERT_PITCH_HZ,
    MAX_BPM,
    MAX_SEMITONE_INTERVAL,
    MIN_BPM,
    MIN_SEMITONE_INTERVAL,
    CamelotKey,
    ContractValidationError,
    MashupProjectManifest,
    ModelLicenseTier,
    PitchShiftSpec,
    SourceTrackRef,
    StemClip,
    StemKind,
    VocalShiftTier,
    tuning_offset_cents,
)
from mashup_studio.mir_harmony import (
    CamelotTranspositionSolution,
    KeyNotationView,
    SplitTranspositionPlan,
    format_key_notations,
    solve_camelot_transposition,
)
from mashup_studio.model_manager import (
    ModelCatalogEntry,
    ModelManager,
    ModelVerificationResult,
)
from mashup_studio.storage import TrackAnalysisRecord, TrackAnalysisStore

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants & Stem Classifications
# ---------------------------------------------------------------------------

TRACK_MIME_TYPE: Final[str] = "application/x-mashup-studio-track"

VOCAL_STEM_KINDS: Final[frozenset[StemKind]] = frozenset(
    {
        StemKind.VOCALS,
        StemKind.LEAD_VOCALS,
        StemKind.BACKING_VOCALS,
    }
)

PITCHED_COMPANION_STEM_KINDS: Final[frozenset[StemKind]] = frozenset(
    {
        StemKind.INSTRUMENTAL,
        StemKind.FULL_MIX,
        StemKind.BASS,
        StemKind.OTHER,
        StemKind.GUITAR,
        StemKind.KEYS,
    }
)

_INVALID_INDEX: Final[QtCore.QModelIndex] = QtCore.QModelIndex()

# Dark studio semantic foreground brushes for Qt Model/View cells
_COLOR_COMPATIBLE: Final[QtGui.QColor] = QtGui.QColor("#34D399")
_COLOR_INCOMPATIBLE: Final[QtGui.QColor] = QtGui.QColor("#94A3B8")
_COLOR_NEUTRAL: Final[QtGui.QColor] = QtGui.QColor("#CBD5E1")
_COLOR_VERIFIED: Final[QtGui.QColor] = QtGui.QColor("#34D399")
_COLOR_INSTALLED: Final[QtGui.QColor] = QtGui.QColor("#38BDF8")
_COLOR_CORRUPTED: Final[QtGui.QColor] = QtGui.QColor("#F87171")
_COLOR_WARNING: Final[QtGui.QColor] = QtGui.QColor("#FBBF24")
_COLOR_EXCLUDED: Final[QtGui.QColor] = QtGui.QColor("#F87171")


# ---------------------------------------------------------------------------
# Drag-and-Drop MIME Payload Encoding / Decoding
# ---------------------------------------------------------------------------


def encode_track_mime_payload(tracks: Sequence[SourceTrackRef]) -> bytes:
    """Encode selected library tracks into UTF-8 JSON bytes for Qt drag-and-drop."""
    items: list[dict[str, object]] = []
    seen_digests: set[str] = set()
    for track in tracks:
        if track.audio_sha256 in seen_digests:
            continue
        seen_digests.add(track.audio_sha256)
        items.append(
            {
                "track_id": track.track_id,
                "audio_sha256": track.audio_sha256,
                "original_filename": track.original_filename,
                "duration_frames": track.duration_frames,
                "sample_rate_hz": track.sample_rate_hz,
                "nominal_bpm": (
                    track.beat_grid.nominal_bpm if track.beat_grid is not None else None
                ),
                "camelot_code": (
                    track.key_analysis.camelot.code if track.key_analysis is not None else None
                ),
            }
        )
    return json.dumps({"version": 1, "tracks": items}, separators=(",", ":")).encode("utf-8")


def decode_track_mime_payload(
    payload: bytes | bytearray | memoryview,
) -> tuple[dict[str, object], ...]:
    """Decode and validate a ``TRACK_MIME_TYPE`` JSON payload into track metadata dicts."""
    try:
        raw_text = bytes(payload).decode("utf-8")
        parsed = json.loads(raw_text)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, TypeError, ValueError):
        return ()
    if not isinstance(parsed, dict):
        return ()
    raw_tracks = parsed.get("tracks")
    if not isinstance(raw_tracks, list):
        return ()
    results: list[dict[str, object]] = []
    for item in raw_tracks:
        if (
            isinstance(item, dict)
            and isinstance(item.get("audio_sha256"), str)
            and isinstance(item.get("track_id"), str)
        ):
            results.append(item)
    return tuple(results)


# ---------------------------------------------------------------------------
# Micro-Tuning Decomposition & Harmonic Match ViewModel
# ---------------------------------------------------------------------------


def decompose_semitone_and_micro_tuning(
    semitone_interval: int,
    source_tuning_hz: float,
    master_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
) -> tuple[int, float]:
    """Combine integer semitone shift with A440 micro-tuning compensation safely.

    For a 432 Hz source aligned to 440 Hz master, compensation is ``+31.77`` cents
    (matching :func:`mashup_studio.contracts.net_semitone_shift`). When extreme
    detuning (``KeyAnalysis`` permits ``[400, 480] Hz``, up to ``+-315`` cents) exceeds
    ``PitchShiftSpec.micro_tuning_cents`` bounds ``[-100, +100]``, whole semitones are
    carried into ``semitone_interval`` clamped to ``[-12, +12]`` and residual cents
    clamped to ``[-100.0, +100.0]``.
    """
    if isinstance(semitone_interval, bool) or not isinstance(semitone_interval, int):
        raise ContractValidationError(
            f"semitone_interval must be an int, got {type(semitone_interval).__name__}."
        )
    if source_tuning_hz <= 0.0 or master_tuning_hz <= 0.0:
        raise ContractValidationError("Tuning frequencies must be strictly positive.")

    raw_comp_cents = 1200.0 * math.log2(master_tuning_hz / source_tuning_hz)
    if abs(raw_comp_cents) <= 100.0:
        clamped_st = max(MIN_SEMITONE_INTERVAL, min(MAX_SEMITONE_INTERVAL, semitone_interval))
        cents = round(raw_comp_cents, 4)
        cents = 0.0 if abs(cents) < 1e-6 else max(-100.0, min(100.0, cents))
        return (clamped_st, cents)

    total_semitones = float(semitone_interval) + (raw_comp_cents / 100.0)
    carried_int = round(total_semitones)
    clamped_st = max(MIN_SEMITONE_INTERVAL, min(MAX_SEMITONE_INTERVAL, carried_int))
    rem_cents = round((total_semitones - float(clamped_st)) * 100.0, 4)
    rem_cents = 0.0 if abs(rem_cents) < 1e-6 else max(-100.0, min(100.0, rem_cents))
    return (clamped_st, rem_cents)


def _musical_semitone_interval(
    pitch: PitchShiftSpec,
    source_tuning_hz: float,
    master_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
) -> int:
    """Recover musical semitone transposition after subtracting carried A440 micro-tuning."""
    comp_cents = 1200.0 * math.log2(master_tuning_hz / source_tuning_hz)
    if abs(comp_cents) <= 100.0:
        return pitch.semitone_interval
    expected_rem = ((comp_cents / 100.0) - round(comp_cents / 100.0)) * 100.0
    delta_mod = ((pitch.micro_tuning_cents - expected_rem + 50.0) % 100.0) - 50.0
    if abs(delta_mod) <= 0.01:
        return round(pitch.net_semitones - (comp_cents / 100.0))
    return pitch.semitone_interval


@dataclass(frozen=True, slots=True)
class HarmonicMatchBadgeState:
    """Immutable view-model snapshot driving the Harmonic Match Assistant badge & controls."""

    has_keys: bool
    selected_clip_id: str | None
    selected_is_vocal: bool
    source_key: CamelotKey | None
    target_key: CamelotKey | None
    source_notation: KeyNotationView | None
    target_notation: KeyNotationView | None
    source_tuning_hz: float
    target_tuning_hz: float
    master_tuning_hz: float
    source_detuning_cents: float
    micro_tuning_compensation_cents: float
    current_semitone_shift: int
    current_micro_tuning_cents: float
    current_applied_semitones: float
    current_landed_key: CamelotKey | None
    current_landed_notation: KeyNotationView | None
    current_tier: VocalShiftTier
    current_formant_preserve: bool
    current_formant_lock_mandatory: bool
    is_currently_compatible: bool
    solution: CamelotTranspositionSolution | None
    recommended_compatible_shift: int
    recommended_compatible_key: CamelotKey | None
    exact_shift: int
    exact_tier: VocalShiftTier
    split_plan: SplitTranspositionPlan | None
    split_vocal_clip_id: str | None
    split_companion_clip_ids: tuple[str, ...]
    can_apply_split: bool
    badge_level: str  # "optimal" | "caution" | "split" | "unassigned"
    badge_title: str
    badge_summary: str
    is_unpitched: bool = False
    split_vocal_source_key: CamelotKey | None = None
    split_companion_source_key: CamelotKey | None = None


class HarmonicMatchViewModel:
    """Pure harmonic transposition view-model wrapping ``mir_harmony`` & ``contracts``."""

    @staticmethod
    def find_split_targets(
        manifest: MashupProjectManifest,
        selected_clip_id: str | None,
    ) -> tuple[StemClip | None, tuple[StemClip, ...]]:
        """Resolve ``(vocal_clip, pitched_companion_clips)`` for Split-Transposition.

        Always protects vocals from large shifts and excludes unpitched ``DRUMS`` from
        both ``vocal_clip`` and ``companions``: if the user selected an instrumental
        clip while a vocal clip exists on another track, assigns the vocal shift to the
        vocal clip and the instrumental shift to pitched companion clips.
        """
        if not manifest.clips:
            return (None, ())

        selected: StemClip | None = None
        if selected_clip_id is not None:
            for clip in manifest.clips:
                if clip.clip_id == selected_clip_id:
                    selected = clip
                    break

        if selected is None:
            selected = next(
                (c for c in manifest.clips if c.stem_kind in VOCAL_STEM_KINDS),
                next(
                    (c for c in manifest.clips if c.stem_kind is not StemKind.DRUMS),
                    None,
                ),
            )
            if selected is None:
                return (None, ())

        vocal_clip: StemClip | None
        if selected.stem_kind in VOCAL_STEM_KINDS:
            vocal_clip = selected
        else:
            # Prefer an actual vocal clip on another track so vocals NEVER take the large shift
            other_vocal = next(
                (
                    c
                    for c in manifest.clips
                    if c.track_id != selected.track_id and c.stem_kind in VOCAL_STEM_KINDS
                ),
                None,
            )
            if other_vocal is not None:
                vocal_clip = other_vocal
            elif selected.stem_kind is StemKind.DRUMS:
                # Never select unpitched DRUMS as vocal_clip; fall back to a pitched clip
                vocal_clip = next(
                    (c for c in manifest.clips if c.stem_kind in VOCAL_STEM_KINDS),
                    next(
                        (c for c in manifest.clips if c.stem_kind in PITCHED_COMPANION_STEM_KINDS),
                        None,
                    ),
                )
            else:
                vocal_clip = selected

        if vocal_clip is None:
            return (None, ())

        companions = tuple(
            c
            for c in manifest.clips
            if c.track_id != vocal_clip.track_id and c.stem_kind in PITCHED_COMPANION_STEM_KINDS
        )
        return (vocal_clip, companions)

    @staticmethod
    def compute_state(
        source_key: CamelotKey | None,
        target_key: CamelotKey | None,
        *,
        selected_clip_id: str | None = None,
        selected_is_vocal: bool = True,
        selected_is_unpitched: bool = False,
        source_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
        target_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
        master_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
        current_pitch_shift: PitchShiftSpec | None = None,
        split_solution: CamelotTranspositionSolution | None = None,
        split_vocal_clip_id: str | None = None,
        split_companion_clip_ids: tuple[str, ...] = (),
        split_already_locked: bool = False,
        split_vocal_source_key: CamelotKey | None = None,
        split_companion_source_key: CamelotKey | None = None,
    ) -> HarmonicMatchBadgeState:
        """Compute an immutable :class:`HarmonicMatchBadgeState` from keys & tuning."""
        pitch = PitchShiftSpec() if current_pitch_shift is None else current_pitch_shift
        detuning_cents = tuning_offset_cents(source_tuning_hz, DEFAULT_CONCERT_PITCH_HZ)
        comp_cents = 1200.0 * math.log2(master_tuning_hz / source_tuning_hz)
        musical_shift = _musical_semitone_interval(pitch, source_tuning_hz, master_tuning_hz)
        cur_tier = CamelotKey.classify_vocal_shift(musical_shift)
        cur_formant_mandatory = selected_is_vocal and (
            abs(musical_shift) >= 3 or abs(pitch.semitone_interval) >= 3
        )

        if selected_is_unpitched or source_key is None or target_key is None:
            eff_src_key = None if selected_is_unpitched else source_key
            src_not = format_key_notations(eff_src_key) if eff_src_key is not None else None
            tgt_not = format_key_notations(target_key) if target_key is not None else None
            landed = eff_src_key.transpose(musical_shift) if eff_src_key else None
            landed_not = format_key_notations(landed) if landed is not None else None
            title = "UNPITCHED · DRUMS" if selected_is_unpitched else "HARMONIC MATCH · NO KEY"
            summary = (
                "Percussive drums stem is unpitched and excluded from harmonic transposition."
                if selected_is_unpitched
                else "Select a key-analyzed clip and master key to compute harmonic match."
            )
            return HarmonicMatchBadgeState(
                has_keys=False,
                selected_clip_id=selected_clip_id,
                selected_is_vocal=False if selected_is_unpitched else selected_is_vocal,
                source_key=eff_src_key,
                target_key=target_key,
                source_notation=src_not,
                target_notation=tgt_not,
                source_tuning_hz=source_tuning_hz,
                target_tuning_hz=target_tuning_hz,
                master_tuning_hz=master_tuning_hz,
                source_detuning_cents=detuning_cents,
                micro_tuning_compensation_cents=comp_cents,
                current_semitone_shift=musical_shift,
                current_micro_tuning_cents=pitch.micro_tuning_cents,
                current_applied_semitones=pitch.net_semitones,
                current_landed_key=landed,
                current_landed_notation=landed_not,
                current_tier=cur_tier,
                current_formant_preserve=pitch.formant_preserve,
                current_formant_lock_mandatory=False
                if selected_is_unpitched
                else cur_formant_mandatory,
                is_currently_compatible=False,
                solution=None,
                recommended_compatible_shift=0,
                recommended_compatible_key=None,
                exact_shift=0,
                exact_tier=VocalShiftTier.OPTIMAL,
                split_plan=None,
                split_vocal_clip_id=None if selected_is_unpitched else split_vocal_clip_id,
                split_companion_clip_ids=() if selected_is_unpitched else split_companion_clip_ids,
                can_apply_split=False,
                badge_level="unassigned",
                badge_title=title,
                badge_summary=summary,
                is_unpitched=selected_is_unpitched,
                split_vocal_source_key=None,
                split_companion_source_key=None,
            )

        solution = solve_camelot_transposition(
            source_key,
            target_key,
            source_tuning_hz=source_tuning_hz,
            target_tuning_hz=target_tuning_hz,
            master_tuning_hz=master_tuning_hz,
            allow_relative_neighbor=False,
        )
        src_not = format_key_notations(source_key)
        tgt_not = format_key_notations(target_key)
        landed = source_key.transpose(musical_shift)
        landed_not = format_key_notations(landed)

        # Match CamelotKey.is_harmonically_compatible() & TrackLibraryFilterProxyModel:
        # exact/relative match (same number) or +/-1 neighbor on the SAME Camelot ring only.
        is_compatible = landed.is_harmonically_compatible(target_key)

        eff_split_solution = solution if split_solution is None else split_solution
        split_plan = eff_split_solution.split_plan
        can_split = (
            not split_already_locked
            and split_plan is not None
            and split_vocal_clip_id is not None
            and len(split_companion_clip_ids) > 0
        )
        resolved_split_v_src = split_vocal_source_key
        resolved_split_c_src = split_companion_source_key
        if split_plan is not None:
            if resolved_split_v_src is None:
                resolved_split_v_src = split_plan.vocal_landed_key.transpose(
                    -split_plan.vocal_semitone_shift
                )
            if resolved_split_c_src is None:
                resolved_split_c_src = split_plan.instrumental_landed_key.transpose(
                    -split_plan.instrumental_semitone_shift
                )

        # Determine badge visual tier:
        # - Non-vocal instrumental clips already matched to target show OPTIMAL (no vocal warning)
        # - Vocal clips already matched classify by their applied vocal shift tier
        # - Unmatched clips classify by the exact shift required to reach the target key
        if is_compatible:
            if not selected_is_vocal:
                badge_level = "optimal"
                badge_title = (
                    f"OPTIMAL · Instrumental Matched {landed.code} ({musical_shift:+d} st)"
                )
                badge_summary = (
                    f"Instrumental {src_not.camelot} ({src_not.canonical_name}) shifted "
                    f"{musical_shift:+d} st \u2192 {landed_not.camelot} "
                    f"({landed_not.canonical_name}) locked to {tgt_not.camelot}."
                )
            else:
                display_tier = cur_tier
                if display_tier is VocalShiftTier.OPTIMAL:
                    badge_level = "optimal"
                    badge_title = f"OPTIMAL (0..±2 st · Matched {landed.code})"
                    badge_summary = (
                        f"{src_not.camelot} ({src_not.canonical_name}) shifted "
                        f"{musical_shift:+d} st \u2192 {landed_not.camelot} "
                        f"({landed_not.canonical_name}) matches {tgt_not.camelot}."
                    )
                elif display_tier is VocalShiftTier.CAUTION:
                    badge_level = "caution"
                    badge_title = "CAUTION (±3 st · Formant Lock Mandatory)"
                    badge_summary = (
                        f"Applied {musical_shift:+d} st to reach {landed_not.camelot}; "
                        "keep Formant Preserve locked ON to prevent vocal timbre shift."
                    )
                else:
                    badge_level = "split"
                    badge_title = "SPLIT-TRANSPOSITION RECOMMENDED (±4..±6 st)"
                    badge_summary = (
                        f"Applied {musical_shift:+d} st exceeds vocal safe range; "
                        "use Split-Transposition or Compatible Zone (0..±2 st)."
                    )
        else:
            display_tier = solution.exact_vocal_tier
            rec = solution.recommended_compatible_option
            if display_tier is VocalShiftTier.OPTIMAL:
                badge_level = "optimal"
                badge_title = (
                    f"OPTIMAL ({solution.exact_semitone_shift:+d} st to {target_key.code})"
                )
                badge_summary = (
                    f"Exact match {solution.exact_semitone_shift:+d} st \u2192 "
                    f"{solution.exact_landed_key.code} "
                    f"({solution.exact_landed_key.canonical_name}); "
                    f"compatible {rec.semitone_shift:+d} st \u2192 {rec.landed_key.code}."
                )
            elif display_tier is VocalShiftTier.CAUTION:
                badge_level = "caution"
                badge_title = "CAUTION (±3 st · Formant Lock Mandatory)"
                if rec.semitone_shift == solution.exact_semitone_shift:
                    badge_summary = (
                        f"Relative match requires {solution.exact_semitone_shift:+d} st "
                        f"\u2192 {rec.landed_key.code}; keep Formant Lock ON to preserve timbre."
                    )
                else:
                    badge_summary = (
                        f"Exact {solution.exact_semitone_shift:+d} st requires mandatory formant "
                        f"lock; compatible neighbor needs {rec.semitone_shift:+d} st "
                        f"\u2192 {rec.landed_key.code}."
                    )
            else:
                badge_level = "split"
                badge_title = "SPLIT-TRANSPOSITION (±4..±6 st)"
                if split_plan is not None:
                    if rec.semitone_shift == solution.exact_semitone_shift:
                        badge_summary = (
                            f"Exact {solution.exact_semitone_shift:+d} st degrades vocals. "
                            f"Split: Voc {split_plan.vocal_semitone_shift:+d} st / "
                            f"Inst {split_plan.instrumental_semitone_shift:+d} st \u2192 "
                            f"{split_plan.vocal_landed_key.code}."
                        )
                    else:
                        badge_summary = (
                            f"Exact {solution.exact_semitone_shift:+d} st degrades vocals. "
                            f"Split: Voc {split_plan.vocal_semitone_shift:+d} st / "
                            f"Inst {split_plan.instrumental_semitone_shift:+d} st \u2192 "
                            f"{split_plan.vocal_landed_key.code}, or Compatible "
                            f"{rec.semitone_shift:+d} st \u2192 {rec.landed_key.code}."
                        )
                elif rec.semitone_shift == solution.exact_semitone_shift:
                    badge_summary = (
                        f"Exact {solution.exact_semitone_shift:+d} st degrades vocals; "
                        f"relative match requires {rec.semitone_shift:+d} st "
                        f"\u2192 {rec.landed_key.code}."
                    )
                else:
                    badge_summary = (
                        f"Exact {solution.exact_semitone_shift:+d} st degrades vocals; "
                        f"compatible neighbor needs {rec.semitone_shift:+d} st "
                        f"\u2192 {rec.landed_key.code}."
                    )

        return HarmonicMatchBadgeState(
            has_keys=True,
            selected_clip_id=selected_clip_id,
            selected_is_vocal=selected_is_vocal,
            source_key=source_key,
            target_key=target_key,
            source_notation=src_not,
            target_notation=tgt_not,
            source_tuning_hz=source_tuning_hz,
            target_tuning_hz=target_tuning_hz,
            master_tuning_hz=master_tuning_hz,
            source_detuning_cents=detuning_cents,
            micro_tuning_compensation_cents=comp_cents,
            current_semitone_shift=musical_shift,
            current_micro_tuning_cents=pitch.micro_tuning_cents,
            current_applied_semitones=pitch.net_semitones,
            current_landed_key=landed,
            current_landed_notation=landed_not,
            current_tier=cur_tier,
            current_formant_preserve=pitch.formant_preserve,
            current_formant_lock_mandatory=cur_formant_mandatory,
            is_currently_compatible=is_compatible,
            solution=solution,
            recommended_compatible_shift=solution.recommended_compatible_option.semitone_shift,
            recommended_compatible_key=solution.recommended_compatible_option.landed_key,
            exact_shift=solution.exact_semitone_shift,
            exact_tier=solution.exact_vocal_tier,
            split_plan=split_plan,
            split_vocal_clip_id=split_vocal_clip_id,
            split_companion_clip_ids=split_companion_clip_ids,
            can_apply_split=can_split,
            badge_level=badge_level,
            badge_title=badge_title,
            badge_summary=badge_summary,
            is_unpitched=False,
            split_vocal_source_key=resolved_split_v_src,
            split_companion_source_key=resolved_split_c_src,
        )

    @classmethod
    def compute_for_manifest(
        cls,
        manifest: MashupProjectManifest,
        selected_clip_id: str | None,
    ) -> HarmonicMatchBadgeState:
        """Compute :class:`HarmonicMatchBadgeState` directly from a project manifest."""
        tracks_by_id = {t.track_id: t for t in manifest.tracks}
        selected_clip: StemClip | None = None
        if selected_clip_id is not None:
            for clip in manifest.clips:
                if clip.clip_id == selected_clip_id:
                    selected_clip = clip
                    break

        if selected_clip is None:
            return cls.compute_state(
                None,
                manifest.master_key,
                selected_clip_id=None,
                selected_is_vocal=False,
                master_tuning_hz=manifest.concert_pitch_hz,
            )

        if selected_clip.stem_kind is StemKind.DRUMS:
            return cls.compute_state(
                None,
                manifest.master_key,
                selected_clip_id=selected_clip.clip_id,
                selected_is_vocal=False,
                selected_is_unpitched=True,
                master_tuning_hz=manifest.concert_pitch_hz,
                current_pitch_shift=selected_clip.pitch_shift,
            )

        track = tracks_by_id.get(selected_clip.track_id)
        src_key = (
            track.key_analysis.camelot
            if track is not None and track.key_analysis is not None
            else None
        )
        src_tuning = (
            track.key_analysis.tuning_frequency_hz
            if track is not None and track.key_analysis is not None
            else DEFAULT_CONCERT_PITCH_HZ
        )
        is_vocal = selected_clip.stem_kind in VOCAL_STEM_KINDS

        # Resolve Split-Transposition targets & actual companion key (never blind master_key!)
        split_vocal_clip, split_companions = cls.find_split_targets(manifest, selected_clip.clip_id)
        split_solution: CamelotTranspositionSolution | None = None
        split_vocal_id = split_vocal_clip.clip_id if split_vocal_clip is not None else None
        split_comp_ids = tuple(c.clip_id for c in split_companions)
        split_v_src_key: CamelotKey | None = None
        split_c_src_key: CamelotKey | None = None

        split_already_locked = False
        if split_vocal_clip is not None and split_companions:
            v_track = tracks_by_id.get(split_vocal_clip.track_id)
            c_track = tracks_by_id.get(split_companions[0].track_id)
            v_key = (
                v_track.key_analysis.camelot
                if v_track is not None and v_track.key_analysis is not None
                else None
            )
            c_key = (
                c_track.key_analysis.camelot
                if c_track is not None and c_track.key_analysis is not None
                else manifest.master_key
            )
            v_tuning = (
                v_track.key_analysis.tuning_frequency_hz
                if v_track is not None and v_track.key_analysis is not None
                else DEFAULT_CONCERT_PITCH_HZ
            )
            c_tuning = (
                c_track.key_analysis.tuning_frequency_hz
                if c_track is not None and c_track.key_analysis is not None
                else manifest.concert_pitch_hz
            )
            if v_key is not None and c_key is not None:
                split_v_src_key = v_key
                split_c_src_key = c_key
                split_solution = solve_camelot_transposition(
                    v_key,
                    c_key,
                    source_tuning_hz=v_tuning,
                    target_tuning_hz=c_tuning,
                    master_tuning_hz=manifest.concert_pitch_hz,
                    allow_relative_neighbor=False,
                )
                v_musical = _musical_semitone_interval(
                    split_vocal_clip.pitch_shift,
                    v_tuning,
                    manifest.concert_pitch_hz,
                )
                v_landed_now = v_key.transpose(v_musical)
                all_comp_locked = True
                for comp_clip in split_companions:
                    comp_t = tracks_by_id.get(comp_clip.track_id)
                    comp_k = (
                        comp_t.key_analysis.camelot
                        if comp_t is not None and comp_t.key_analysis is not None
                        else manifest.master_key
                    )
                    comp_tuning = (
                        comp_t.key_analysis.tuning_frequency_hz
                        if comp_t is not None and comp_t.key_analysis is not None
                        else manifest.concert_pitch_hz
                    )
                    if comp_k is None:
                        all_comp_locked = False
                        break
                    comp_musical = _musical_semitone_interval(
                        comp_clip.pitch_shift,
                        comp_tuning,
                        manifest.concert_pitch_hz,
                    )
                    comp_landed_now = comp_k.transpose(comp_musical)
                    if comp_landed_now.number != v_landed_now.number:
                        all_comp_locked = False
                        break
                split_already_locked = all_comp_locked

        target_key = manifest.master_key
        if target_key is None and split_companions:
            c_track = tracks_by_id.get(split_companions[0].track_id)
            if c_track is not None and c_track.key_analysis is not None:
                target_key = c_track.key_analysis.camelot

        return cls.compute_state(
            src_key,
            target_key,
            selected_clip_id=selected_clip.clip_id,
            selected_is_vocal=is_vocal,
            source_tuning_hz=src_tuning,
            target_tuning_hz=manifest.concert_pitch_hz,
            master_tuning_hz=manifest.concert_pitch_hz,
            current_pitch_shift=selected_clip.pitch_shift,
            split_solution=split_solution,
            split_vocal_clip_id=split_vocal_id,
            split_companion_clip_ids=split_comp_ids,
            split_already_locked=split_already_locked,
            split_vocal_source_key=split_v_src_key,
            split_companion_source_key=split_c_src_key,
        )

    @staticmethod
    def build_clip_pitch_manifest(
        manifest: MashupProjectManifest,
        clip_id: str,
        semitone_interval: int,
        *,
        formant_preserve: bool | None = None,
        apply_micro_tuning: bool = True,
    ) -> MashupProjectManifest:
        """Build an updated manifest transposing ``clip_id`` safely with formant/tuning rules."""
        tracks_by_id = {t.track_id: t for t in manifest.tracks}
        target_clip: StemClip | None = None
        for clip in manifest.clips:
            if clip.clip_id == clip_id:
                target_clip = clip
                break
        if target_clip is None:
            raise ContractValidationError(f"Unknown clip_id: {clip_id!r}.")

        track = tracks_by_id.get(target_clip.track_id)
        src_tuning = (
            track.key_analysis.tuning_frequency_hz
            if track is not None and track.key_analysis is not None
            else DEFAULT_CONCERT_PITCH_HZ
        )
        if apply_micro_tuning:
            resolved_st, resolved_cents = decompose_semitone_and_micro_tuning(
                semitone_interval, src_tuning, manifest.concert_pitch_hz
            )
        else:
            resolved_st = max(
                MIN_SEMITONE_INTERVAL, min(MAX_SEMITONE_INTERVAL, int(semitone_interval))
            )
            resolved_cents = target_clip.pitch_shift.micro_tuning_cents

        is_vocal = target_clip.stem_kind in VOCAL_STEM_KINDS
        eff_formant = (
            target_clip.pitch_shift.formant_preserve
            if formant_preserve is None
            else bool(formant_preserve)
        )
        if is_vocal and (abs(semitone_interval) >= 3 or abs(resolved_st) >= 3):
            eff_formant = True

        new_pitch = PitchShiftSpec(
            semitone_interval=resolved_st,
            micro_tuning_cents=resolved_cents,
            formant_preserve=eff_formant,
            formant_base_hz=target_clip.pitch_shift.formant_base_hz,
            tonality_limit_hz=target_clip.pitch_shift.tonality_limit_hz,
        )
        updated_clip = replace(target_clip, pitch_shift=new_pitch)
        new_clips = tuple(updated_clip if c.clip_id == clip_id else c for c in manifest.clips)
        return replace(manifest, clips=new_clips)

    @classmethod
    def build_split_transposition_manifest(
        cls,
        manifest: MashupProjectManifest,
        selected_clip_id: str | None,
        *,
        plan_index: int = 0,
        apply_micro_tuning: bool = True,
    ) -> tuple[MashupProjectManifest, SplitTranspositionPlan]:
        """Atomically apply Split-Transposition to vocal + pitched companion clips & master key.

        Solves directly between the vocal track's source key and the companion track's
        source key (falling back to ``manifest.master_key`` only when the companion lacks
        ``key_analysis``), verifies exact shared Camelot lock, keeps vocals within
        ``VocalShiftTier.OPTIMAL`` with ``formant_preserve=True``, shifts pitched companion
        stems (skipping ``DRUMS`` and companion vocals), and updates ``manifest.master_key``
        in one atomic manifest replacement.
        """
        vocal_clip, companions = cls.find_split_targets(manifest, selected_clip_id)
        if vocal_clip is None or not companions:
            raise ContractValidationError(
                "Split-Transposition requires both a vocal/source clip and at least one "
                "pitched companion clip on another track."
            )

        tracks_by_id = {t.track_id: t for t in manifest.tracks}
        v_track = tracks_by_id.get(vocal_clip.track_id)
        if v_track is None or v_track.key_analysis is None:
            raise ContractValidationError(
                f"Track {vocal_clip.track_id!r} has no key_analysis for Split-Transposition."
            )

        # Resolve companion source key from the companion track (fallback to master_key)
        primary_comp_track = tracks_by_id.get(companions[0].track_id)
        comp_source_key = (
            primary_comp_track.key_analysis.camelot
            if primary_comp_track is not None and primary_comp_track.key_analysis is not None
            else manifest.master_key
        )
        if comp_source_key is None:
            raise ContractValidationError(
                "Companion track has no key_analysis and manifest.master_key is unset."
            )

        v_tuning = v_track.key_analysis.tuning_frequency_hz
        c_tuning = (
            primary_comp_track.key_analysis.tuning_frequency_hz
            if primary_comp_track is not None and primary_comp_track.key_analysis is not None
            else manifest.concert_pitch_hz
        )

        solution = solve_camelot_transposition(
            v_track.key_analysis.camelot,
            comp_source_key,
            source_tuning_hz=v_tuning,
            target_tuning_hz=c_tuning,
            master_tuning_hz=manifest.concert_pitch_hz,
            allow_relative_neighbor=False,
        )
        if not solution.split_plans:
            raise ContractValidationError(
                f"Split-Transposition is not required for {v_track.key_analysis.camelot.code} "
                f"-> {comp_source_key.code} (exact shift {solution.exact_semitone_shift:+d} st)."
            )

        clamped_plan_idx = max(0, min(len(solution.split_plans) - 1, plan_index))
        plan = solution.split_plans[clamped_plan_idx]

        # Safety invariant check: vocal and companion landed keys MUST share the exact Camelot slot
        if (
            v_track.key_analysis.camelot.transpose(plan.vocal_semitone_shift).number
            != comp_source_key.transpose(plan.instrumental_semitone_shift).number
        ):
            raise ContractValidationError(
                "Split-Transposition plan failed shared Camelot lock verification."
            )

        companion_ids = {c.clip_id for c in companions}
        # Also include any sibling vocal clips on the same vocal track if selected is vocal
        vocal_ids = {vocal_clip.clip_id}
        if vocal_clip.stem_kind in VOCAL_STEM_KINDS:
            for c in manifest.clips:
                if c.track_id == vocal_clip.track_id and c.stem_kind in VOCAL_STEM_KINDS:
                    vocal_ids.add(c.clip_id)

        updated_clips: list[StemClip] = []
        for clip in manifest.clips:
            if clip.clip_id in vocal_ids:
                if apply_micro_tuning:
                    v_st, v_cents = decompose_semitone_and_micro_tuning(
                        plan.vocal_semitone_shift, v_tuning, manifest.concert_pitch_hz
                    )
                else:
                    v_st = plan.vocal_semitone_shift
                    v_cents = clip.pitch_shift.micro_tuning_cents
                updated_clips.append(
                    replace(
                        clip,
                        pitch_shift=PitchShiftSpec(
                            semitone_interval=v_st,
                            micro_tuning_cents=v_cents,
                            formant_preserve=True,
                            formant_base_hz=clip.pitch_shift.formant_base_hz,
                            tonality_limit_hz=clip.pitch_shift.tonality_limit_hz,
                        ),
                    )
                )
            elif clip.clip_id in companion_ids:
                c_track = tracks_by_id.get(clip.track_id)
                clip_c_tuning = (
                    c_track.key_analysis.tuning_frequency_hz
                    if c_track is not None and c_track.key_analysis is not None
                    else manifest.concert_pitch_hz
                )
                # Compute per-track shift so 3+ track mashups with distinct source keys
                # all lock cleanly onto plan.instrumental_landed_key without key clashes.
                if (
                    c_track is not None
                    and c_track.key_analysis is not None
                    and primary_comp_track is not None
                    and c_track.track_id != primary_comp_track.track_id
                ):
                    target_comp_shift = c_track.key_analysis.camelot.semitones_to(
                        plan.instrumental_landed_key
                    )
                else:
                    target_comp_shift = plan.instrumental_semitone_shift
                if apply_micro_tuning:
                    c_st, c_cents = decompose_semitone_and_micro_tuning(
                        target_comp_shift,
                        clip_c_tuning,
                        manifest.concert_pitch_hz,
                    )
                else:
                    c_st = target_comp_shift
                    c_cents = clip.pitch_shift.micro_tuning_cents
                updated_clips.append(
                    replace(
                        clip,
                        pitch_shift=PitchShiftSpec(
                            semitone_interval=c_st,
                            micro_tuning_cents=c_cents,
                            formant_preserve=clip.pitch_shift.formant_preserve,
                            formant_base_hz=clip.pitch_shift.formant_base_hz,
                            tonality_limit_hz=clip.pitch_shift.tonality_limit_hz,
                        ),
                    )
                )
            else:
                updated_clips.append(clip)

        updated_manifest = replace(
            manifest,
            master_key=plan.instrumental_landed_key,
            clips=tuple(updated_clips),
        )
        return (updated_manifest, plan)


# ---------------------------------------------------------------------------
# Virtualized Track Library Table Model & Filter Proxy (5,000+ Tracks O(1))
# ---------------------------------------------------------------------------


class TrackLibraryColumn(IntEnum):
    """Columns displayed in the virtualized Track Library ``QTableView``."""

    TITLE = 0
    BPM = 1
    CAMELOT = 2
    OPEN_KEY = 3
    KEY = 4
    TUNING = 5
    DURATION = 6
    LUFS = 7
    PHRASES = 8


class TrackLibraryRole(IntEnum):
    """Custom Qt item data roles exposed by :class:`TrackLibraryTableModel`."""

    RECORD = int(QtCore.Qt.ItemDataRole.UserRole) + 1
    TRACK = int(QtCore.Qt.ItemDataRole.UserRole) + 2
    SORT = int(QtCore.Qt.ItemDataRole.UserRole) + 3
    SHA256 = int(QtCore.Qt.ItemDataRole.UserRole) + 4
    CAMELOT_KEY = int(QtCore.Qt.ItemDataRole.UserRole) + 5


_TRACK_LIBRARY_HEADERS: Final[tuple[str, ...]] = (
    "Track",
    "BPM",
    "Camelot",
    "Open Key",
    "Key",
    "Tuning",
    "Duration",
    "LUFS",
    "Phrases",
)


@dataclass(frozen=True, slots=True)
class _IndexedTrackRow:
    """Pre-formatted row entry enabling sub-microsecond O(1) cell & filter access."""

    record: TrackAnalysisRecord
    track: SourceTrackRef
    title_text: str
    bpm_value: float | None
    bpm_text: str
    camelot: CamelotKey | None
    camelot_text: str
    camelot_sort: tuple[int, int] | None
    open_key_text: str
    open_key_sort: tuple[int, int] | None
    key_text: str
    tuning_cents: float | None
    tuning_text: str
    duration_seconds: float
    duration_text: str
    lufs_value: float
    lufs_text: str
    phrase_count: int
    phrases_text: str
    search_blob_lower: str


def _format_duration_mm_ss(seconds: float) -> str:
    total = max(0, round(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _build_indexed_row(item: TrackAnalysisRecord | SourceTrackRef) -> _IndexedTrackRow:
    if isinstance(item, TrackAnalysisRecord):
        record = item
        track = item.track
    else:
        track = item
        record = TrackAnalysisRecord(track=item, created_at_utc="", updated_at_utc="")

    bpm_val = track.beat_grid.nominal_bpm if track.beat_grid is not None else None
    bpm_text = f"{bpm_val:.1f}" if bpm_val is not None else "—"

    enharmonic_terms: list[str] = []
    if track.key_analysis is not None:
        cam = track.key_analysis.camelot
        cam_text = cam.code
        cam_sort: tuple[int, int] | None = (cam.number, 0 if cam.ring.value == "A" else 1)
        open_text = cam.open_key
        open_num = ((cam.number - 8) % 12) + 1
        open_sort: tuple[int, int] | None = (open_num, 0 if cam.ring.value == "A" else 1)
        key_text = track.key_analysis.standard_name
        notations = format_key_notations(cam)
        for alias in notations.enharmonic_aliases:
            enharmonic_terms.append(alias)
            if alias.endswith(" minor"):
                enharmonic_terms.append(alias.removesuffix(" minor") + "m")
            elif alias.endswith(" major"):
                enharmonic_terms.append(alias.removesuffix(" major"))
        detuning = track.key_analysis.detuning_cents
        tuning_hz = track.key_analysis.tuning_frequency_hz
        tuning_text = f"{tuning_hz:.1f} Hz ({detuning:+.1f}c)"
    else:
        cam = None
        cam_text = "—"
        cam_sort = None
        open_text = "—"
        open_sort = None
        key_text = "—"
        detuning = None
        tuning_text = "—"

    dur_s = float(track.duration_frames) / float(track.sample_rate_hz)
    dur_text = _format_duration_mm_ss(dur_s)
    lufs_text = "-∞" if not math.isfinite(track.integrated_lufs) else f"{track.integrated_lufs:.1f}"
    p_count = len(track.phrases)
    p_text = str(p_count)

    search_parts = [
        track.original_filename,
        track.track_id,
        cam_text,
        open_text,
        key_text,
        *enharmonic_terms,
        bpm_text,
    ]
    search_blob = " ".join(search_parts).lower()

    return _IndexedTrackRow(
        record=record,
        track=track,
        title_text=track.original_filename,
        bpm_value=bpm_val,
        bpm_text=bpm_text,
        camelot=cam,
        camelot_text=cam_text,
        camelot_sort=cam_sort,
        open_key_text=open_text,
        open_key_sort=open_sort,
        key_text=key_text,
        tuning_cents=detuning,
        tuning_text=tuning_text,
        duration_seconds=dur_s,
        duration_text=dur_text,
        lufs_value=track.integrated_lufs,
        lufs_text=lufs_text,
        phrase_count=p_count,
        phrases_text=p_text,
        search_blob_lower=search_blob,
    )


class TrackLibraryTableModel(QtCore.QAbstractTableModel):
    """Virtualized Qt table model over multi-thousand-track DJ libraries."""

    @staticmethod
    def _dedupe_indexed_rows(
        records: Sequence[TrackAnalysisRecord | SourceTrackRef],
    ) -> tuple[list[_IndexedTrackRow], dict[str, int]]:
        rows: list[_IndexedTrackRow] = []
        sha_to_row: dict[str, int] = {}
        for item in records:
            indexed = _build_indexed_row(item)
            sha = indexed.track.audio_sha256
            existing = sha_to_row.get(sha)
            if existing is not None:
                rows[existing] = indexed
            else:
                sha_to_row[sha] = len(rows)
                rows.append(indexed)
        return (rows, sha_to_row)

    def __init__(
        self,
        records: Sequence[TrackAnalysisRecord | SourceTrackRef] = (),
        *,
        master_key: CamelotKey | None = None,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._rows, self._sha_to_row = self._dedupe_indexed_rows(records)
        self._master_key: CamelotKey | None = master_key

    # -- Public Data & Store Management API --

    @property
    def master_key(self) -> CamelotKey | None:
        return self._master_key

    def set_master_key(self, master_key: CamelotKey | None) -> None:
        """Update active master key to highlight compatible Camelot cells (zero model reset)."""
        if self._master_key == master_key:
            return
        self._master_key = master_key
        if self._rows:
            top_left = self.index(0, int(TrackLibraryColumn.CAMELOT))
            bottom_right = self.index(len(self._rows) - 1, int(TrackLibraryColumn.CAMELOT))
            self.dataChanged.emit(
                top_left,
                bottom_right,
                [
                    int(QtCore.Qt.ItemDataRole.ForegroundRole),
                    int(QtCore.Qt.ItemDataRole.ToolTipRole),
                ],
            )

    def set_records(self, records: Sequence[TrackAnalysisRecord | SourceTrackRef]) -> int:
        """Bulk-replace all tracks using a single model reset."""
        indexed, sha_to_row = self._dedupe_indexed_rows(records)
        self.beginResetModel()
        self._rows = indexed
        self._sha_to_row = sha_to_row
        self.endResetModel()
        return len(self._rows)

    def load_from_store(self, store: TrackAnalysisStore) -> int:
        """Load all persisted tracks from ``TrackAnalysisStore`` using its public API."""
        tracks = store.list_tracks()
        return self.set_records(tracks)

    def upsert_record(self, item: TrackAnalysisRecord | SourceTrackRef) -> int:
        """Insert or update a single track without resetting the full table model."""
        indexed = _build_indexed_row(item)
        sha = indexed.track.audio_sha256
        existing_row = self._sha_to_row.get(sha)
        if existing_row is not None:
            self._rows[existing_row] = indexed
            left = self.index(existing_row, 0)
            right = self.index(existing_row, len(_TRACK_LIBRARY_HEADERS) - 1)
            self.dataChanged.emit(left, right)
            return existing_row

        insert_pos = len(self._rows)
        self.beginInsertRows(_INVALID_INDEX, insert_pos, insert_pos)
        self._rows.append(indexed)
        self._sha_to_row[sha] = insert_pos
        self.endInsertRows()
        return insert_pos

    def remove_by_sha256(self, audio_sha256: str) -> bool:
        """Remove a single track by SHA-256 without resetting the full table model."""
        row_idx = self._sha_to_row.get(audio_sha256)
        if row_idx is None:
            return False
        self.beginRemoveRows(_INVALID_INDEX, row_idx, row_idx)
        del self._rows[row_idx]
        del self._sha_to_row[audio_sha256]
        for idx in range(row_idx, len(self._rows)):
            self._sha_to_row[self._rows[idx].track.audio_sha256] = idx
        self.endRemoveRows()
        return True

    def indexed_row(self, row: int) -> _IndexedTrackRow | None:
        """O(1) internal row accessor used by :class:`TrackLibraryFilterProxyModel`."""
        if 0 <= row < len(self._rows):
            return self._rows[row]
        return None

    def record_at(self, row: int) -> TrackAnalysisRecord | None:
        if 0 <= row < len(self._rows):
            return self._rows[row].record
        return None

    def track_at(self, row: int) -> SourceTrackRef | None:
        if 0 <= row < len(self._rows):
            return self._rows[row].track
        return None

    def track_by_sha256(self, audio_sha256: str) -> SourceTrackRef | None:
        idx = self._sha_to_row.get(audio_sha256)
        if idx is None:
            return None
        return self._rows[idx].track

    # -- Qt QAbstractTableModel Overrides --

    def rowCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex = _INVALID_INDEX,
    ) -> int:
        if parent.isValid():
            return 0
        return len(self._rows)

    def columnCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex = _INVALID_INDEX,
    ) -> int:
        if parent.isValid():
            return 0
        return len(_TRACK_LIBRARY_HEADERS)

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = int(QtCore.Qt.ItemDataRole.DisplayRole),
    ) -> object:
        if role == int(QtCore.Qt.ItemDataRole.DisplayRole):
            if orientation == QtCore.Qt.Orientation.Horizontal:
                if 0 <= section < len(_TRACK_LIBRARY_HEADERS):
                    return _TRACK_LIBRARY_HEADERS[section]
            else:
                return str(section + 1)
        return None

    def data(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        role: int = int(QtCore.Qt.ItemDataRole.DisplayRole),
    ) -> object:
        if not index.isValid():
            return None
        row_idx = index.row()
        col_idx = index.column()
        if not (0 <= row_idx < len(self._rows)) or not (0 <= col_idx < len(_TRACK_LIBRARY_HEADERS)):
            return None

        item = self._rows[row_idx]

        if role == int(QtCore.Qt.ItemDataRole.DisplayRole):
            if col_idx == TrackLibraryColumn.TITLE:
                return item.title_text
            if col_idx == TrackLibraryColumn.BPM:
                return item.bpm_text
            if col_idx == TrackLibraryColumn.CAMELOT:
                return item.camelot_text
            if col_idx == TrackLibraryColumn.OPEN_KEY:
                return item.open_key_text
            if col_idx == TrackLibraryColumn.KEY:
                return item.key_text
            if col_idx == TrackLibraryColumn.TUNING:
                return item.tuning_text
            if col_idx == TrackLibraryColumn.DURATION:
                return item.duration_text
            if col_idx == TrackLibraryColumn.LUFS:
                return item.lufs_text
            if col_idx == TrackLibraryColumn.PHRASES:
                return item.phrases_text
            return None

        if role == int(TrackLibraryRole.SORT):
            if col_idx == TrackLibraryColumn.TITLE:
                return item.title_text.lower()
            if col_idx == TrackLibraryColumn.BPM:
                return item.bpm_value
            if col_idx == TrackLibraryColumn.CAMELOT:
                return item.camelot_sort
            if col_idx == TrackLibraryColumn.OPEN_KEY:
                return item.open_key_sort
            if col_idx == TrackLibraryColumn.KEY:
                return item.key_text.lower()
            if col_idx == TrackLibraryColumn.TUNING:
                return item.tuning_cents
            if col_idx == TrackLibraryColumn.DURATION:
                return item.duration_seconds
            if col_idx == TrackLibraryColumn.LUFS:
                return item.lufs_value
            if col_idx == TrackLibraryColumn.PHRASES:
                return item.phrase_count
            return None

        if role == int(TrackLibraryRole.RECORD):
            return item.record
        if role == int(TrackLibraryRole.TRACK):
            return item.track
        if role == int(TrackLibraryRole.SHA256):
            return item.track.audio_sha256
        if role == int(TrackLibraryRole.CAMELOT_KEY):
            return item.camelot

        if role == int(QtCore.Qt.ItemDataRole.FontRole):
            if col_idx == TrackLibraryColumn.CAMELOT:
                font = QtGui.QFont()
                font.setBold(True)
                return font
            return None

        if role == int(QtCore.Qt.ItemDataRole.TextAlignmentRole):
            if col_idx in (
                TrackLibraryColumn.BPM,
                TrackLibraryColumn.CAMELOT,
                TrackLibraryColumn.OPEN_KEY,
                TrackLibraryColumn.DURATION,
                TrackLibraryColumn.LUFS,
                TrackLibraryColumn.PHRASES,
            ):
                return int(QtCore.Qt.AlignmentFlag.AlignCenter)
            return int(QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft)

        if role == int(QtCore.Qt.ItemDataRole.ForegroundRole):
            if col_idx == TrackLibraryColumn.CAMELOT and item.camelot is not None:
                if self._master_key is not None:
                    return (
                        QtGui.QBrush(_COLOR_COMPATIBLE)
                        if item.camelot.is_harmonically_compatible(self._master_key)
                        else QtGui.QBrush(_COLOR_INCOMPATIBLE)
                    )
                return QtGui.QBrush(_COLOR_NEUTRAL)
            return None

        if role == int(QtCore.Qt.ItemDataRole.ToolTipRole):
            compat = ""
            if item.camelot is not None and self._master_key is not None:
                status = (
                    "Compatible"
                    if item.camelot.is_harmonically_compatible(self._master_key)
                    else "Transpose needed"
                )
                compat = f" | vs Master {self._master_key.code}: {status}"
            return (
                f"{item.title_text}\n"
                f"BPM: {item.bpm_text} | Key: {item.camelot_text} "
                f"({item.key_text}, {item.open_key_text})\n"
                f"Tuning: {item.tuning_text} | LUFS: {item.lufs_text}{compat}"
            )

        return None

    def flags(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtCore.Qt.ItemFlag:
        base = super().flags(index)
        if index.isValid():
            return base | QtCore.Qt.ItemFlag.ItemIsDragEnabled
        return base

    def supportedDragActions(self) -> QtCore.Qt.DropAction:
        return QtCore.Qt.DropAction.CopyAction

    def mimeTypes(self) -> list[str]:
        return [TRACK_MIME_TYPE]

    def mimeData(self, indexes: Sequence[QtCore.QModelIndex]) -> QtCore.QMimeData:
        """Serialize unique selected rows into ``TRACK_MIME_TYPE`` drag payload."""
        mime = QtCore.QMimeData()
        seen_rows: set[int] = set()
        tracks: list[SourceTrackRef] = []
        for idx in indexes:
            if not idx.isValid():
                continue
            r = idx.row()
            if r in seen_rows or not (0 <= r < len(self._rows)):
                continue
            seen_rows.add(r)
            tracks.append(self._rows[r].track)
        if tracks:
            payload = encode_track_mime_payload(tracks)
            mime.setData(TRACK_MIME_TYPE, QtCore.QByteArray(payload))
            mime.setText("\n".join(t.original_filename for t in tracks))
        return mime


class TrackLibraryFilterProxyModel(QtCore.QSortFilterProxyModel):
    """High-speed virtualized filter & numeric sort proxy over :class:`TrackLibraryTableModel`."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._text_query: str = ""
        self._text_query_lower: str = ""
        self._min_bpm: float | None = None
        self._max_bpm: float | None = None
        self._include_half_double_bpm: bool = False
        self._master_key: CamelotKey | None = None
        self._compatible_only: bool = False
        self.setSortRole(int(TrackLibraryRole.SORT))
        self.setDynamicSortFilter(True)

    # -- Properties --

    @property
    def text_query(self) -> str:
        return self._text_query

    @property
    def min_bpm(self) -> float | None:
        return self._min_bpm

    @property
    def max_bpm(self) -> float | None:
        return self._max_bpm

    @property
    def include_half_double_bpm(self) -> bool:
        return self._include_half_double_bpm

    @property
    def master_key(self) -> CamelotKey | None:
        return self._master_key

    @property
    def compatible_only(self) -> bool:
        return self._compatible_only

    def _apply_row_filter_change(self, mutator: object) -> None:
        # PySide6 6.12+: prefer beginFilterChange/endFilterChange(Direction.Rows)
        if callable(mutator):
            begin_fn = getattr(self, "beginFilterChange", None)
            end_fn = getattr(self, "endFilterChange", None)
            direction_cls = getattr(QtCore.QSortFilterProxyModel, "Direction", None)
            if callable(begin_fn) and callable(end_fn) and direction_cls is not None:
                begin_fn()
                mutator()
                end_fn(direction_cls.Rows)
                return
            mutator()
            self.invalidateFilter()

    def set_filters(
        self,
        *,
        text_query: str | None = None,
        min_bpm: float | None = None,
        max_bpm: float | None = None,
        include_half_double_bpm: bool | None = None,
        master_key: CamelotKey | None = None,
        update_master_key: bool = False,
        compatible_only: bool | None = None,
        update_bpm_bounds: bool = False,
    ) -> None:
        """Atomically update multiple filter fields with at most one proxy invalidation."""
        next_query = self._text_query if text_query is None else text_query.strip()
        next_min = min_bpm if update_bpm_bounds else self._min_bpm
        next_max = max_bpm if update_bpm_bounds else self._max_bpm
        next_hd = (
            self._include_half_double_bpm
            if include_half_double_bpm is None
            else bool(include_half_double_bpm)
        )
        next_key = master_key if update_master_key else self._master_key
        next_compat = self._compatible_only if compatible_only is None else bool(compatible_only)

        # Normalize full/unset BPM bounds so tracks without BeatGrid stay visible
        if next_min is not None and next_min <= MIN_BPM:
            next_min = None
        if next_max is not None and next_max >= MAX_BPM:
            next_max = None

        text_changed = next_query.lower() != self._text_query_lower
        bpm_changed = (
            next_min != self._min_bpm
            or next_max != self._max_bpm
            or (
                next_hd != self._include_half_double_bpm
                and (next_min is not None or next_max is not None)
            )
        )
        compat_changed = next_compat != self._compatible_only
        key_changed = next_key != self._master_key
        needs_invalidate = (
            text_changed or bpm_changed or compat_changed or (key_changed and next_compat)
        )

        if not needs_invalidate:
            self._text_query = next_query
            self._include_half_double_bpm = next_hd
            self._master_key = next_key
            return

        def _commit() -> None:
            self._text_query = next_query
            self._text_query_lower = next_query.lower()
            self._min_bpm = next_min
            self._max_bpm = next_max
            self._include_half_double_bpm = next_hd
            self._master_key = next_key
            self._compatible_only = next_compat

        self._apply_row_filter_change(_commit)

    def set_text_query(self, query: str) -> None:
        self.set_filters(text_query=query)

    def set_bpm_range(
        self,
        min_bpm: float | None,
        max_bpm: float | None,
        *,
        include_half_double_bpm: bool | None = None,
    ) -> None:
        self.set_filters(
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            include_half_double_bpm=include_half_double_bpm,
            update_bpm_bounds=True,
        )

    def set_include_half_double_bpm(self, enabled: bool) -> None:
        self.set_filters(include_half_double_bpm=enabled)

    def set_master_key(self, master_key: CamelotKey | None) -> None:
        self.set_filters(master_key=master_key, update_master_key=True)

    def set_compatible_only(self, enabled: bool) -> None:
        self.set_filters(compatible_only=enabled)

    # -- Qt Filter & Sort Overrides --

    def filterAcceptsRow(
        self,
        source_row: int,
        source_parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> bool:
        del source_parent
        src = self.sourceModel()
        if not isinstance(src, TrackLibraryTableModel):
            return True
        row = src.indexed_row(source_row)
        if row is None:
            return False

        # 1. Text query substring check
        if self._text_query_lower and self._text_query_lower not in row.search_blob_lower:
            return False

        # 2. BPM range filter (with optional 0.5x / 2x octave match)
        if self._min_bpm is not None or self._max_bpm is not None:
            bpm = row.bpm_value
            if bpm is None:
                return False
            lo = MIN_BPM if self._min_bpm is None else self._min_bpm
            hi = MAX_BPM if self._max_bpm is None else self._max_bpm
            if lo > hi:
                return False
            in_range = lo <= bpm <= hi
            if not in_range and self._include_half_double_bpm:
                in_range = (lo <= bpm * 2.0 <= hi) or (lo <= bpm * 0.5 <= hi)
            if not in_range:
                return False

        # 3. Camelot harmonic compatibility filter against active master key
        if self._compatible_only and self._master_key is not None:
            if row.camelot is None:
                return False
            if not row.camelot.is_harmonically_compatible(self._master_key):
                return False

        return True

    def lessThan(
        self,
        source_left: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        source_right: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> bool:
        src: QtCore.QAbstractItemModel | None = self.sourceModel()
        if src is None:
            return False
        left_val = src.data(source_left, int(TrackLibraryRole.SORT))
        right_val = src.data(source_right, int(TrackLibraryRole.SORT))
        if left_val is None and right_val is None:
            return False
        if left_val is None:
            return False
        if right_val is None:
            return True
        if isinstance(left_val, (int, float)) and isinstance(right_val, (int, float)):
            return float(left_val) < float(right_val)
        if isinstance(left_val, tuple) and isinstance(right_val, tuple):
            return bool(left_val < right_val)
        return str(left_val) < str(right_val)


# ---------------------------------------------------------------------------
# Model Manager Catalog & Excluded Audit Qt Table Models
# ---------------------------------------------------------------------------


class ModelStatusKind(StrEnum):
    """Local installation & SHA-256 verification state for a managed model row."""

    NOT_INSTALLED = "not_installed"
    INSTALLED_UNVERIFIED = "installed_unverified"
    VERIFIED_OK = "verified_ok"
    CORRUPTED = "corrupted"


class ModelCatalogColumn(IntEnum):
    """Columns displayed in the Track-B Model Manager catalog table."""

    NAME = 0
    TASK = 1
    LICENSE_TIER = 2
    SIZE_MB = 3
    STATUS = 4
    SHA256 = 5
    ATTRIBUTION = 6
    RUNTIME = 7


class ModelCatalogRole(IntEnum):
    """Custom Qt roles exposed by :class:`ModelCatalogTableModel`."""

    ENTRY = int(QtCore.Qt.ItemDataRole.UserRole) + 1
    MODEL_ID = int(QtCore.Qt.ItemDataRole.UserRole) + 2
    STATUS_KIND = int(QtCore.Qt.ItemDataRole.UserRole) + 3
    VERIFICATION_RESULT = int(QtCore.Qt.ItemDataRole.UserRole) + 4


_MODEL_CATALOG_HEADERS: Final[tuple[str, ...]] = (
    "Model",
    "Task",
    "License Tier",
    "Size",
    "SHA-256 Status",
    "Expected SHA-256",
    "Attribution",
    "Runtime",
)

_TIER_DISPLAY_LABELS: Final[Mapping[ModelLicenseTier, str]] = {
    ModelLicenseTier.MIT: "MIT (Cleared)",
    ModelLicenseTier.MIT_ATTRIBUTION: "MIT + Mandatory Credit",
    ModelLicenseTier.GPL_EXTERNAL_DATA: "GPL-3.0 External (Opt-In)",
    ModelLicenseTier.UNSTATED_VERIFY: "Unstated/Verify (Opt-In)",
    ModelLicenseTier.NON_COMMERCIAL_EXCLUDED: "Non-Commercial (Blocked)",
}

_STATUS_DISPLAY_LABELS: Final[Mapping[ModelStatusKind, str]] = {
    ModelStatusKind.NOT_INSTALLED: "Not Installed",
    ModelStatusKind.INSTALLED_UNVERIFIED: "Installed (Unverified)",
    ModelStatusKind.VERIFIED_OK: "Verified (SHA-256 OK)",
    ModelStatusKind.CORRUPTED: "Corrupted / Mismatch",
}


class ModelCatalogTableModel(QtCore.QAbstractTableModel):
    """Qt table model over Track-B checkpoints managed by :class:`ModelManager`.

    Performs zero network I/O on construction or refresh; checks local disk presence
    in O(1) and updates per-row SHA-256 integrity results cleanly via ``dataChanged``.
    """

    def __init__(
        self,
        manager: ModelManager,
        *,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager
        self._entries: list[ModelCatalogEntry] = []
        self._statuses: dict[str, ModelStatusKind] = {}
        self._results: dict[str, ModelVerificationResult] = {}
        self._verified_fingerprints: dict[str, tuple[int, int]] = {}
        self.refresh_from_manager()

    @property
    def manager(self) -> ModelManager:
        return self._manager

    def set_manager(self, manager: ModelManager) -> None:
        """Swap the backing ``ModelManager`` (e.g. after toggling opt-in tiers) and refresh."""
        if manager.models_dir != self._manager.models_dir:
            self._statuses.clear()
            self._results.clear()
            self._verified_fingerprints.clear()
        self._manager = manager
        self.refresh_from_manager()

    def _entry_file_fingerprint(self, model_id: str) -> tuple[int, int] | None:
        for entry in self._entries:
            if entry.model_id == model_id:
                dest = self._manager.models_dir / entry.filename
                try:
                    if dest.is_file():
                        st = dest.stat()
                        return (int(st.st_size), int(st.st_mtime_ns))
                except OSError:
                    return None
                return None
        return None

    def refresh_from_manager(self) -> None:
        """Reload permitted entries from ``ModelManager`` using fast local disk presence only."""
        entries = list(self._manager.list_models())
        next_statuses: dict[str, ModelStatusKind] = {}
        for entry in entries:
            dest = self._manager.models_dir / entry.filename
            prev_status = self._statuses.get(entry.model_id)
            prev_res = self._results.get(entry.model_id)
            try:
                st = dest.stat() if dest.is_file() else None
            except OSError:
                st = None
            if st is not None:
                fp = (int(st.st_size), int(st.st_mtime_ns))
                if st.st_size == 0:
                    next_statuses[entry.model_id] = ModelStatusKind.CORRUPTED
                    self._verified_fingerprints.pop(entry.model_id, None)
                    if prev_status is not ModelStatusKind.CORRUPTED or (
                        prev_res is not None and prev_res.verified
                    ):
                        self._results.pop(entry.model_id, None)
                elif (
                    prev_status in (ModelStatusKind.VERIFIED_OK, ModelStatusKind.CORRUPTED)
                    and self._verified_fingerprints.get(entry.model_id) == fp
                ):
                    next_statuses[entry.model_id] = prev_status
                elif self._manager.has_valid_verification_receipt(entry.model_id):
                    next_statuses[entry.model_id] = ModelStatusKind.VERIFIED_OK
                    self._verified_fingerprints[entry.model_id] = fp
                    self._results.pop(entry.model_id, None)
                else:
                    next_statuses[entry.model_id] = ModelStatusKind.INSTALLED_UNVERIFIED
                    self._verified_fingerprints.pop(entry.model_id, None)
                    self._results.pop(entry.model_id, None)
            elif (
                prev_status is ModelStatusKind.CORRUPTED
                and prev_res is not None
                and not prev_res.verified
                and prev_res.quarantined_path is not None
            ):
                next_statuses[entry.model_id] = ModelStatusKind.CORRUPTED
                self._verified_fingerprints.pop(entry.model_id, None)
            else:
                next_statuses[entry.model_id] = ModelStatusKind.NOT_INSTALLED
                self._verified_fingerprints.pop(entry.model_id, None)
                self._results.pop(entry.model_id, None)

        self.beginResetModel()
        self._entries = entries
        self._statuses = next_statuses
        self.endResetModel()

    def entry_at(self, row: int) -> ModelCatalogEntry | None:
        if 0 <= row < len(self._entries):
            return self._entries[row]
        return None

    def row_for_model_id(self, model_id: str) -> int | None:
        for idx, entry in enumerate(self._entries):
            if entry.model_id == model_id:
                return idx
        return None

    def status_for_model(self, model_id: str) -> ModelStatusKind:
        return self._statuses.get(model_id, ModelStatusKind.NOT_INSTALLED)

    def mark_model_status(
        self,
        model_id: str,
        status: ModelStatusKind,
        *,
        result: ModelVerificationResult | None = None,
    ) -> None:
        """Update one row's SHA-256 status and emit single-row ``dataChanged``."""
        self._statuses[model_id] = status
        if status in (ModelStatusKind.VERIFIED_OK, ModelStatusKind.CORRUPTED):
            fp = self._entry_file_fingerprint(model_id)
            if fp is not None:
                self._verified_fingerprints[model_id] = fp
            else:
                self._verified_fingerprints.pop(model_id, None)
        else:
            self._verified_fingerprints.pop(model_id, None)
        if result is not None:
            self._results[model_id] = result
        else:
            existing_res = self._results.get(model_id)
            if not (
                status is ModelStatusKind.CORRUPTED
                and existing_res is not None
                and not existing_res.verified
            ):
                self._results.pop(model_id, None)
        row_idx = self.row_for_model_id(model_id)
        if row_idx is not None:
            left = self.index(row_idx, 0)
            right = self.index(row_idx, len(_MODEL_CATALOG_HEADERS) - 1)
            self.dataChanged.emit(left, right)

    def apply_verification_results(
        self,
        results: Mapping[str, ModelVerificationResult],
    ) -> None:
        """Apply bulk ``verify_all_installed()`` results with per-row updates."""
        for model_id, res in results.items():
            status = ModelStatusKind.VERIFIED_OK if res.verified else ModelStatusKind.CORRUPTED
            self.mark_model_status(model_id, status, result=res)

    # -- Qt QAbstractTableModel Overrides --

    def rowCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex = _INVALID_INDEX,
    ) -> int:
        if parent.isValid():
            return 0
        return len(self._entries)

    def columnCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex = _INVALID_INDEX,
    ) -> int:
        if parent.isValid():
            return 0
        return len(_MODEL_CATALOG_HEADERS)

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = int(QtCore.Qt.ItemDataRole.DisplayRole),
    ) -> object:
        if (
            role == int(QtCore.Qt.ItemDataRole.DisplayRole)
            and orientation == QtCore.Qt.Orientation.Horizontal
            and 0 <= section < len(_MODEL_CATALOG_HEADERS)
        ):
            return _MODEL_CATALOG_HEADERS[section]
        return None

    def data(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        role: int = int(QtCore.Qt.ItemDataRole.DisplayRole),
    ) -> object:
        if not index.isValid():
            return None
        row_idx = index.row()
        col_idx = index.column()
        if not (0 <= row_idx < len(self._entries)) or not (
            0 <= col_idx < len(_MODEL_CATALOG_HEADERS)
        ):
            return None

        entry = self._entries[row_idx]
        status = self._statuses.get(entry.model_id, ModelStatusKind.NOT_INSTALLED)

        if role == int(QtCore.Qt.ItemDataRole.DisplayRole):
            if col_idx == ModelCatalogColumn.NAME:
                return entry.display_name
            if col_idx == ModelCatalogColumn.TASK:
                return entry.task.value.replace("_", " ").title()
            if col_idx == ModelCatalogColumn.LICENSE_TIER:
                return _TIER_DISPLAY_LABELS.get(entry.weights_tier, entry.weights_tier.value)
            if col_idx == ModelCatalogColumn.SIZE_MB:
                return f"{entry.approx_size_mb:.1f} MB" if entry.approx_size_mb else "—"
            if col_idx == ModelCatalogColumn.STATUS:
                return _STATUS_DISPLAY_LABELS[status]
            if col_idx == ModelCatalogColumn.SHA256:
                return f"{entry.sha256[:12]}…"
            if col_idx == ModelCatalogColumn.ATTRIBUTION:
                return entry.attribution or "—"
            if col_idx == ModelCatalogColumn.RUNTIME:
                if entry.is_onnx_runtime_ready:
                    return "ONNX Ready"
                if entry.filename.lower().endswith((".ckpt", ".pth", ".pt", ".th")):
                    return "Needs ONNX Export"
                return entry.runtime_compatibility
            return None

        if role == int(ModelCatalogRole.ENTRY):
            return entry
        if role == int(ModelCatalogRole.MODEL_ID):
            return entry.model_id
        if role == int(ModelCatalogRole.STATUS_KIND):
            return status
        if role == int(ModelCatalogRole.VERIFICATION_RESULT):
            return self._results.get(entry.model_id)

        if role == int(QtCore.Qt.ItemDataRole.TextAlignmentRole):
            if col_idx == ModelCatalogColumn.SIZE_MB:
                return int(
                    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
                )
            return int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)

        if role == int(QtCore.Qt.ItemDataRole.FontRole):
            if col_idx == ModelCatalogColumn.STATUS:
                font = QtGui.QFont()
                font.setBold(True)
                return font
            return None

        if role == int(QtCore.Qt.ItemDataRole.ForegroundRole):
            if col_idx == ModelCatalogColumn.STATUS:
                if status is ModelStatusKind.VERIFIED_OK:
                    return QtGui.QBrush(_COLOR_VERIFIED)
                if status is ModelStatusKind.INSTALLED_UNVERIFIED:
                    return QtGui.QBrush(_COLOR_INSTALLED)
                if status is ModelStatusKind.CORRUPTED:
                    return QtGui.QBrush(_COLOR_CORRUPTED)
                return QtGui.QBrush(_COLOR_INCOMPATIBLE)
            if col_idx == ModelCatalogColumn.LICENSE_TIER:
                if entry.weights_tier in (
                    ModelLicenseTier.GPL_EXTERNAL_DATA,
                    ModelLicenseTier.UNSTATED_VERIFY,
                ):
                    return QtGui.QBrush(_COLOR_WARNING)
                return QtGui.QBrush(_COLOR_VERIFIED)
            if col_idx == ModelCatalogColumn.RUNTIME:
                return QtGui.QBrush(
                    _COLOR_VERIFIED if entry.is_onnx_runtime_ready else _COLOR_WARNING
                )
            return None

        if role == int(QtCore.Qt.ItemDataRole.ToolTipRole):
            parts = [
                f"{entry.display_name} ({entry.model_id})",
                f"File: {entry.filename}",
                f"Runtime: {entry.runtime_compatibility}",
                f"Expected SHA-256: {entry.sha256}",
                f"Compliance: {entry.compliance_note}",
            ]
            if entry.license_notice:
                parts.append(f"Notice: {entry.license_notice}")
            res = self._results.get(entry.model_id)
            if res is not None and res.error:
                parts.append(f"Last Error: {res.error}")
            return "\n".join(parts)

        return None


class ExcludedModelColumn(IntEnum):
    """Columns displayed in the read-only Excluded Non-Commercial Audit table."""

    NAME = 0
    FAMILY = 1
    TASK = 2
    CODE_LICENSE = 3
    WEIGHTS_STATUS = 4
    EXCLUSION_REASON = 5


_EXCLUDED_AUDIT_HEADERS: Final[tuple[str, ...]] = (
    "Blocked Model",
    "Family",
    "Task",
    "Code License",
    "Weights Tier",
    "Track-B Exclusion Reason",
)


class ExcludedModelsTableModel(QtCore.QAbstractTableModel):
    """Read-only Qt table model listing Track-B permanently excluded non-commercial models."""

    def __init__(
        self,
        entries: Sequence[ModelCatalogEntry] | None = None,
        *,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._entries: tuple[ModelCatalogEntry, ...] = (
            ModelManager.audit_excluded_models() if entries is None else tuple(entries)
        )

    def entry_at(self, row: int) -> ModelCatalogEntry | None:
        if 0 <= row < len(self._entries):
            return self._entries[row]
        return None

    def rowCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex = _INVALID_INDEX,
    ) -> int:
        if parent.isValid():
            return 0
        return len(self._entries)

    def columnCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex = _INVALID_INDEX,
    ) -> int:
        if parent.isValid():
            return 0
        return len(_EXCLUDED_AUDIT_HEADERS)

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = int(QtCore.Qt.ItemDataRole.DisplayRole),
    ) -> object:
        if (
            role == int(QtCore.Qt.ItemDataRole.DisplayRole)
            and orientation == QtCore.Qt.Orientation.Horizontal
            and 0 <= section < len(_EXCLUDED_AUDIT_HEADERS)
        ):
            return _EXCLUDED_AUDIT_HEADERS[section]
        return None

    def data(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        role: int = int(QtCore.Qt.ItemDataRole.DisplayRole),
    ) -> object:
        if not index.isValid():
            return None
        row_idx = index.row()
        col_idx = index.column()
        if not (0 <= row_idx < len(self._entries)) or not (
            0 <= col_idx < len(_EXCLUDED_AUDIT_HEADERS)
        ):
            return None

        entry = self._entries[row_idx]
        if role == int(QtCore.Qt.ItemDataRole.DisplayRole):
            if col_idx == ExcludedModelColumn.NAME:
                return entry.display_name
            if col_idx == ExcludedModelColumn.FAMILY:
                return entry.family
            if col_idx == ExcludedModelColumn.TASK:
                return entry.task.value.replace("_", " ").title()
            if col_idx == ExcludedModelColumn.CODE_LICENSE:
                return entry.checkpoint.code_license
            if col_idx == ExcludedModelColumn.WEIGHTS_STATUS:
                return "HARD-BLOCKED (Non-Commercial)"
            if col_idx == ExcludedModelColumn.EXCLUSION_REASON:
                return entry.compliance_note
            return None

        if role == int(QtCore.Qt.ItemDataRole.FontRole):
            if col_idx == ExcludedModelColumn.WEIGHTS_STATUS:
                font = QtGui.QFont()
                font.setBold(True)
                return font
            return None

        if role == int(QtCore.Qt.ItemDataRole.ForegroundRole):
            if col_idx == ExcludedModelColumn.WEIGHTS_STATUS:
                return QtGui.QBrush(_COLOR_EXCLUDED)
            return None

        if role == int(QtCore.Qt.ItemDataRole.ToolTipRole):
            return (
                f"{entry.display_name} ({entry.model_id})\n"
                f"Attribution: {entry.attribution or '—'}\n"
                f"Reason: {entry.compliance_note}"
            )

        return None


__all__ = [
    "PITCHED_COMPANION_STEM_KINDS",
    "TRACK_MIME_TYPE",
    "VOCAL_STEM_KINDS",
    "ExcludedModelColumn",
    "ExcludedModelsTableModel",
    "HarmonicMatchBadgeState",
    "HarmonicMatchViewModel",
    "ModelCatalogColumn",
    "ModelCatalogRole",
    "ModelCatalogTableModel",
    "ModelStatusKind",
    "TrackLibraryColumn",
    "TrackLibraryFilterProxyModel",
    "TrackLibraryRole",
    "TrackLibraryTableModel",
    "decode_track_mime_payload",
    "decompose_semitone_and_micro_tuning",
    "encode_track_mime_payload",
]
