"""Comprehensive tests for spectral tuning, 36-bin HPCP key detection,
enharmonic Camelot/Open Key notation, minimal-semitone transposition solver,
and platformdirs-backed SQLite track-analysis storage.
"""

from __future__ import annotations

import hashlib
import math
import sqlite3
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.contracts import (
    DEFAULT_CONCERT_PITCH_HZ,
    AppDirectoryLayout,
    AudioProcessingError,
    BeatGrid,
    BeatMarker,
    BpmRangePreset,
    CacheIntegrityError,
    CamelotKey,
    CamelotRing,
    ContractValidationError,
    KeyAnalysis,
    KeyCandidate,
    KeyDetector,
    KeyProfile,
    MusicalMode,
    PhraseLabel,
    PhraseSegment,
    SourceTrackRef,
    VocalShiftTier,
    tuning_offset_cents,
)
from mashup_studio.mir_harmony import (
    BGATE_MAJOR_PROFILE,
    BGATE_MINOR_PROFILE,
    HarmonicRelation,
    HpcpKeyDetector,
    combined_semitone_shift,
    compute_hpcp_36,
    estimate_tuning,
    exact_semitone_shifts,
    fold_hpcp_36_to_12,
    format_key_notations,
    format_open_key,
    minimal_semitone_shift,
    parse_musical_key,
    parse_open_key,
    parse_standard_key,
    solve_camelot_transposition,
    transpose_camelot,
)
from mashup_studio.storage import STORAGE_SCHEMA_VERSION, TrackAnalysisStore

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Deterministic Audio Synthesis Helpers (Pure NumPy)
# ---------------------------------------------------------------------------


def _midi_to_hz(midi_note: float, a4_hz: float = DEFAULT_CONCERT_PITCH_HZ) -> float:
    return a4_hz * math.pow(2.0, (midi_note - 69.0) / 12.0)


def _synth_harmonic_note(
    freq_hz: float,
    num_samples: int,
    sample_rate_hz: int,
    *,
    num_harmonics: int = 5,
    harmonic_rolloff: float = 0.55,
) -> NDArray[np.float64]:
    t = np.arange(num_samples, dtype=np.float64) / float(sample_rate_hz)
    signal = np.zeros(num_samples, dtype=np.float64)
    nyquist = 0.45 * float(sample_rate_hz)
    for h in range(1, num_harmonics + 1):
        fh = freq_hz * float(h)
        if fh >= nyquist:
            break
        amp = math.pow(harmonic_rolloff, h - 1)
        signal += amp * np.sin(2.0 * math.pi * fh * t)
    # Apply gentle fade-in/out envelope to avoid spectral click broadband artifacts.
    fade = min(num_samples // 10, int(0.015 * sample_rate_hz))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
        signal[:fade] *= ramp
        signal[-fade:] *= ramp[::-1]
    return signal


def _synth_chord(
    midi_notes: tuple[int, ...],
    duration_seconds: float,
    sample_rate_hz: int,
    *,
    a4_hz: float = DEFAULT_CONCERT_PITCH_HZ,
    num_harmonics: int = 5,
) -> NDArray[np.float32]:
    num_samples = round(duration_seconds * sample_rate_hz)
    mix = np.zeros(num_samples, dtype=np.float64)
    for note in midi_notes:
        mix += _synth_harmonic_note(
            _midi_to_hz(float(note), a4_hz),
            num_samples,
            sample_rate_hz,
            num_harmonics=num_harmonics,
        )
    peak = float(np.max(np.abs(mix)))
    if peak > 0.0:
        mix = 0.8 * mix / peak
    return mix.astype(np.float32)


def _synth_progression(
    tonic_pc: int,
    mode: MusicalMode,
    *,
    sample_rate_hz: int = 44_100,
    a4_hz: float = DEFAULT_CONCERT_PITCH_HZ,
    chord_duration_seconds: float = 0.6,
) -> NDArray[np.float32]:
    """Synthesize a harmonically clear 4-chord progression (I-IV-V-I or i-VI-iv-i) with bass."""
    base_root = 48 + tonic_pc  # C3..B3 range
    if mode is MusicalMode.MAJOR:
        # I - IV - V - I (rich diatonic major cadence with leading tone and bass root)
        chords = (
            (base_root - 12, base_root, base_root + 4, base_root + 7, base_root + 12),
            (base_root - 7, base_root + 5, base_root + 9, base_root + 12, base_root + 17),
            (base_root - 5, base_root + 7, base_root + 11, base_root + 14, base_root + 19),
            (base_root - 12, base_root, base_root + 4, base_root + 7, base_root + 12),
        )
    else:
        # i - bVI - bVII - i (classic EDM natural minor cadence with tonic bass emphasis)
        chords = (
            (base_root - 12, base_root, base_root + 3, base_root + 7, base_root + 12),
            (base_root - 4, base_root + 8, base_root + 12, base_root + 15, base_root + 20),
            (base_root - 2, base_root + 10, base_root + 14, base_root + 17, base_root + 22),
            (base_root - 12, base_root, base_root + 3, base_root + 7, base_root + 12),
        )
    segments = [
        _synth_chord(
            chord,
            chord_duration_seconds,
            sample_rate_hz,
            a4_hz=a4_hz,
            num_harmonics=4,
        )
        for chord in chords
    ]
    return np.concatenate(segments).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Spectral A440 Concert-Pitch Cent-Detuning Estimation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target_a4_hz", "expected_cents"),
    [
        (440.0, 0.0),
        (432.0, -31.7666536),
        (444.0, 15.6673834),
        (436.0, -15.8104839),
        (448.0, 31.1945032),
    ],
)
@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
def test_spectral_tuning_pure_and_harmonic_tones(
    target_a4_hz: float,
    expected_cents: float,
    sample_rate_hz: int,
) -> None:
    # Synthesize a 1.5-second harmonic complex (harmonics 1..7 including just 5th & 7th partials)
    num_samples = int(1.5 * sample_rate_hz)
    tone = _synth_harmonic_note(
        target_a4_hz,
        num_samples,
        sample_rate_hz,
        num_harmonics=7,
        harmonic_rolloff=0.5,
    ).astype(np.float32)

    est = estimate_tuning(tone, sample_rate_hz)
    assert 400.0 <= est.tuning_frequency_hz <= 480.0
    assert est.tuning_frequency_hz == pytest.approx(target_a4_hz, abs=0.25)
    assert est.detuning_cents == pytest.approx(expected_cents, abs=0.9)
    assert est.confidence > 0.7
    assert est.peak_count > 0
    # Strict KeyAnalysis cross-field invariant
    assert abs(est.detuning_cents - tuning_offset_cents(est.tuning_frequency_hz)) <= 1e-9


@pytest.mark.parametrize("target_a4_hz", [440.0, 432.0, 444.0])
def test_spectral_tuning_on_stereo_polyphonic_chord(target_a4_hz: float) -> None:
    sample_rate_hz = 48_000
    mono_chord = _synth_chord(
        (57, 60, 64, 69),  # A minor chord across two octaves
        duration_seconds=2.0,
        sample_rate_hz=sample_rate_hz,
        a4_hz=target_a4_hz,
        num_harmonics=5,
    )
    stereo_chord = np.stack([mono_chord, 0.9 * mono_chord], axis=1)

    est = estimate_tuning(stereo_chord, sample_rate_hz)
    expected_cents = tuning_offset_cents(target_a4_hz, DEFAULT_CONCERT_PITCH_HZ)
    assert est.tuning_frequency_hz == pytest.approx(target_a4_hz, abs=0.3)
    assert est.detuning_cents == pytest.approx(expected_cents, abs=1.0)
    assert abs(est.detuning_cents - tuning_offset_cents(est.tuning_frequency_hz)) <= 0.1


def test_spectral_tuning_silence_and_input_validation() -> None:
    silence = np.zeros(48_000, dtype=np.float32)
    est = estimate_tuning(silence, 48_000)
    assert est.tuning_frequency_hz == pytest.approx(440.0)
    assert est.detuning_cents == pytest.approx(0.0)
    assert est.confidence == 0.0
    assert est.peak_count == 0

    with pytest.raises(AudioProcessingError, match="at least one"):
        estimate_tuning(np.array([], dtype=np.float32), 48_000)

    with pytest.raises(AudioProcessingError, match="non-finite"):
        estimate_tuning(np.array([0.0, np.nan, 0.0], dtype=np.float32), 48_000)

    int_audio = cast("NDArray[np.float32]", np.zeros(1024, dtype=np.int16))
    with pytest.raises(AudioProcessingError, match="floating-point"):
        estimate_tuning(int_audio, 48_000)

    with pytest.raises(AudioProcessingError, match="sample_rate_hz"):
        estimate_tuning(silence, 1_000)


def test_pure_dc_and_dc_offset_silence_intro_regression() -> None:
    sr = 48_000
    detector = HpcpKeyDetector()

    # Pure constant DC must be rejected as zero-AC silence (no spurious DC sidelobe peaks).
    for dc_level in (0.5, -0.75, 1e6):
        pure_dc = np.full(sr, dc_level, dtype=np.float32)
        est = estimate_tuning(pure_dc, sr)
        assert est.tuning_frequency_hz == pytest.approx(440.0)
        assert est.detuning_cents == pytest.approx(0.0)
        assert est.confidence == 0.0
        assert est.peak_count == 0

        analysis = detector.analyze_key(pure_dc, sr, profile=KeyProfile.EDMA)
        assert analysis.confidence == 0.0
        assert analysis.tuning_frequency_hz == pytest.approx(440.0)
        assert analysis.detuning_cents == pytest.approx(0.0)

    # Silent intro with strong DC offset followed by a DC-biased 432 Hz A-minor progression
    # must skip the silent DC intro and accurately recover both key (8A) and 432 Hz tuning.
    dc_intro = np.full(sr, 0.5, dtype=np.float32)
    progression = _synth_progression(
        9, MusicalMode.MINOR, sample_rate_hz=sr, a4_hz=432.0, chord_duration_seconds=0.5
    )
    biased_audio = np.concatenate([dc_intro, progression + np.float32(0.5)]).astype(np.float32)
    analysis = detector.analyze_key(biased_audio, sr, profile=KeyProfile.EDMA)
    assert analysis.camelot == CamelotKey(8, CamelotRing.A)
    assert analysis.tuning_frequency_hz == pytest.approx(432.0, abs=0.4)
    assert analysis.confidence > 0.6


# ---------------------------------------------------------------------------
# 2. Track-B MIT 36-Bin NumPy HPCP Key Detector Tests
# ---------------------------------------------------------------------------


def test_hpcp_detector_protocol_and_bgate_template_sparsity() -> None:
    detector = HpcpKeyDetector()
    assert isinstance(detector, KeyDetector)

    # SPEC: bgate zeros out the 4 least relevant pitch elements for both major and minor.
    assert sum(1 for w in BGATE_MAJOR_PROFILE if w == 0.0) == 4
    assert sum(1 for w in BGATE_MINOR_PROFILE if w == 0.0) == 4


@pytest.mark.parametrize("profile", [KeyProfile.EDMA, KeyProfile.BGATE])
@pytest.mark.parametrize(
    ("tonic_pc", "mode", "expected_camelot"),
    [
        (0, MusicalMode.MAJOR, "8B"),  # C major
        (9, MusicalMode.MINOR, "8A"),  # A minor
        (6, MusicalMode.MINOR, "11A"),  # F# minor
        (8, MusicalMode.MINOR, "1A"),  # Ab / G# minor
        (1, MusicalMode.MINOR, "12A"),  # Db / C# minor
        (3, MusicalMode.MINOR, "2A"),  # Eb / D# minor
        (6, MusicalMode.MAJOR, "2B"),  # F# / Gb major
        (2, MusicalMode.MINOR, "7A"),  # D minor
        (10, MusicalMode.MAJOR, "6B"),  # Bb major
        (4, MusicalMode.MAJOR, "12B"),  # E major
    ],
)
def test_hpcp_key_detector_major_and_minor_progressions(
    profile: KeyProfile,
    tonic_pc: int,
    mode: MusicalMode,
    expected_camelot: str,
) -> None:
    detector = HpcpKeyDetector()
    audio = _synth_progression(tonic_pc, mode, sample_rate_hz=44_100, a4_hz=440.0)
    analysis = detector.analyze_key(audio, 44_100, profile=profile)

    assert isinstance(analysis, KeyAnalysis)
    assert analysis.profile is profile
    assert analysis.camelot == CamelotKey.parse(expected_camelot)
    assert analysis.primary.mode is mode
    assert 0.5 <= analysis.confidence <= 1.0
    assert analysis.confidence == pytest.approx(analysis.primary.strength)
    assert analysis.runner_up is not None
    assert analysis.runner_up.camelot != analysis.primary.camelot
    assert analysis.primary.strength >= analysis.runner_up.strength
    expected_rel = (analysis.primary.strength - analysis.runner_up.strength) / (
        analysis.primary.strength
    )
    assert analysis.first_to_second_relative_strength == pytest.approx(expected_rel, abs=1e-9)
    assert analysis.first_to_second_relative_strength > 0.0
    assert analysis.tuning_frequency_hz == pytest.approx(440.0, abs=0.4)
    assert abs(analysis.detuning_cents - tuning_offset_cents(analysis.tuning_frequency_hz)) <= 0.1


def test_hpcp_key_detector_all_24_keys_under_edma_and_bgate() -> None:
    detector = HpcpKeyDetector()
    for profile in (KeyProfile.EDMA, KeyProfile.BGATE):
        for tonic_pc in range(12):
            for mode in (MusicalMode.MAJOR, MusicalMode.MINOR):
                audio = _synth_progression(
                    tonic_pc,
                    mode,
                    sample_rate_hz=22_050,
                    chord_duration_seconds=0.4,
                )
                analysis = detector.analyze_key(audio, 22_050, profile=profile)
                # Map pitch class (0=C .. 11=B) to expected Camelot via standard names.
                pc_names = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
                expected = CamelotKey.from_tonic_mode(pc_names[tonic_pc], mode)
                assert analysis.camelot == expected, (
                    f"Mismatch for {pc_names[tonic_pc]} {mode.value} under {profile.value}: "
                    f"got {analysis.standard_name} ({analysis.camelot.code})"
                )


@pytest.mark.parametrize("profile", [KeyProfile.EDMA, KeyProfile.BGATE])
@pytest.mark.parametrize(
    ("tonic_pc", "mode", "expected_camelot", "detuned_a4_hz"),
    [
        (9, MusicalMode.MINOR, "8A", 432.0),  # A minor at 432 Hz (-31.77 cents)
        (6, MusicalMode.MINOR, "11A", 432.0),  # F# minor at 432 Hz
        (0, MusicalMode.MAJOR, "8B", 432.0),  # C major at 432 Hz
        (8, MusicalMode.MINOR, "1A", 444.0),  # Ab minor at 444 Hz (+15.67 cents)
    ],
)
def test_hpcp_key_detector_recovers_detuned_432hz_and_sharp_progressions(
    profile: KeyProfile,
    tonic_pc: int,
    mode: MusicalMode,
    expected_camelot: str,
    detuned_a4_hz: float,
) -> None:
    detector = HpcpKeyDetector()
    audio = _synth_progression(
        tonic_pc,
        mode,
        sample_rate_hz=48_000,
        a4_hz=detuned_a4_hz,
        chord_duration_seconds=0.6,
    )
    # Add deterministic -26 dB noise floor to verify robustness beyond idealized clean tones.
    rng = np.random.default_rng(seed=42 + tonic_pc)
    noisy = (audio + 0.05 * rng.standard_normal(audio.shape[0])).astype(np.float32)
    analysis = detector.analyze_key(noisy, 48_000, profile=profile)

    assert analysis.camelot == CamelotKey.parse(expected_camelot)
    assert analysis.tuning_frequency_hz == pytest.approx(detuned_a4_hz, abs=0.45)
    assert analysis.detuning_cents == pytest.approx(
        tuning_offset_cents(detuned_a4_hz, DEFAULT_CONCERT_PITCH_HZ),
        abs=1.8,
    )
    assert abs(analysis.detuning_cents - tuning_offset_cents(analysis.tuning_frequency_hz)) <= 0.1
    assert analysis.confidence > 0.55


def test_hpcp_36_posterior_detuning_correction_recenters_432hz_bins() -> None:
    # Even when reference_frequency_hz is fixed at 440 Hz, posterior average detuning correction
    # detects the ~-0.953 bin shift of a 432 Hz A4 tone and recenters energy onto bin 27 (A).
    sr = 48_000
    a4_432 = _synth_harmonic_note(432.0, sr, sr, num_harmonics=3).astype(np.float32)

    uncorrected = compute_hpcp_36(
        a4_432,
        sr,
        reference_frequency_hz=440.0,
        apply_detuning_correction=False,
    )
    corrected = compute_hpcp_36(
        a4_432,
        sr,
        reference_frequency_hz=440.0,
        apply_detuning_correction=True,
    )
    assert uncorrected.shape == (36,)
    assert corrected.shape == (36,)
    # Uncorrected peak sits at bin 26 (1/3 semitone below A=27); corrected peak recenters on bin 27!
    assert int(np.argmax(uncorrected)) == 26
    assert int(np.argmax(corrected)) == 27
    pcp = fold_hpcp_36_to_12(corrected)
    assert int(np.argmax(pcp)) == 9  # Pitch class 9 = A


def test_hpcp_custom_profile_and_silence_edge_cases() -> None:
    custom_major = (1.0, 0.1, 0.5, 0.1, 0.7, 0.6, 0.1, 0.85, 0.1, 0.5, 0.2, 0.45)
    custom_minor = (1.0, 0.1, 0.45, 0.7, 0.1, 0.55, 0.1, 0.85, 0.5, 0.1, 0.6, 0.3)
    detector = HpcpKeyDetector(
        custom_major_profile=custom_major,
        custom_minor_profile=custom_minor,
    )
    audio = _synth_progression(0, MusicalMode.MAJOR, sample_rate_hz=44_100)
    analysis = detector.analyze_key(audio, 44_100, profile=KeyProfile.HPCP_CUSTOM)
    assert analysis.profile is KeyProfile.HPCP_CUSTOM
    assert analysis.camelot == CamelotKey(8, CamelotRing.B)

    # Silent audio returns a valid zero-confidence KeyAnalysis without raising.
    silent = np.zeros(44_100, dtype=np.float32)
    silent_analysis = detector.analyze_key(silent, 44_100, profile=KeyProfile.EDMA)
    assert silent_analysis.confidence == 0.0
    assert silent_analysis.first_to_second_relative_strength == 0.0
    assert silent_analysis.runner_up is not None
    assert silent_analysis.runner_up.camelot != silent_analysis.primary.camelot

    with pytest.raises(ContractValidationError, match="together"):
        HpcpKeyDetector(custom_major_profile=custom_major)

    with pytest.raises(ContractValidationError, match="12"):
        HpcpKeyDetector(custom_major_profile=(1.0, 2.0), custom_minor_profile=custom_minor)

    with pytest.raises(ContractValidationError, match="variance"):
        HpcpKeyDetector(custom_major_profile=(1.0,) * 12, custom_minor_profile=custom_minor)


# ---------------------------------------------------------------------------
# 3. Enharmonic-Safe Camelot & Open Key Round-Trip Tests
# ---------------------------------------------------------------------------


def test_all_24_keys_camelot_open_key_and_standard_round_trip() -> None:
    for number in range(1, 13):
        for ring in (CamelotRing.A, CamelotRing.B):
            key = CamelotKey(number=number, ring=ring)
            open_code = format_open_key(key)
            assert parse_open_key(open_code) == key
            assert parse_open_key(open_code.upper()) == key
            assert parse_musical_key(key) == key
            assert parse_musical_key(key.code) == key
            assert parse_musical_key(key.code.lower()) == key
            assert parse_musical_key(open_code) == key
            assert parse_musical_key(key.canonical_name) == key

            view = format_key_notations(key)
            assert view.camelot == key.code
            assert view.open_key == open_code
            assert view.canonical_name == key.canonical_name
            assert view.tonic == key.canonical_tonic
            assert view.mode is key.mode
            assert view.canonical_name in view.enharmonic_aliases
            for alias in view.enharmonic_aliases:
                assert parse_standard_key(alias) == key
                assert parse_musical_key(alias) == key


@pytest.mark.parametrize(
    ("spellings", "expected_camelot", "expected_open_key"),
    [
        (
            (
                "G# minor",
                "Ab minor",
                "G# Minor",
                "AB MINOR",
                "G#m",
                "Abm",
                "G\u266fm",
                "A\u266d minor",
            ),
            "1A",
            "6m",
        ),
        (("D# minor", "Eb minor", "D#m", "Ebm", "Eb min", "Eb Min"), "2A", "7m"),
        (("A# minor", "Bb minor", "A#m", "Bbm"), "3A", "8m"),
        (("F# minor", "Gb minor", "F#m", "Gbm", "F# min"), "11A", "4m"),
        (("C# minor", "Db minor", "C#m", "Dbm", "C#min"), "12A", "5m"),
        (("B major", "Cb major", "B", "Cb", "Bmaj", "B Major"), "1B", "6d"),
        (("F# major", "Gb major", "F#", "Gb", "F#maj", "Gbmaj", "Gb Maj"), "2B", "7d"),
        (("C# major", "Db major", "C#", "Db"), "3B", "8d"),
        (("G# major", "Ab major", "G#", "Ab"), "4B", "9d"),
        (("D# major", "Eb major", "D#", "Eb"), "5B", "10d"),
        (("A# major", "Bb major", "A#", "Bb"), "6B", "11d"),
        (("A minor", "Am", "A min"), "8A", "1m"),
        (("C major", "C", "CM", "C maj"), "8B", "1d"),
    ],
)
def test_enharmonic_spellings_to_camelot_and_open_key(
    spellings: tuple[str, ...],
    expected_camelot: str,
    expected_open_key: str,
) -> None:
    expected = CamelotKey.parse(expected_camelot)
    assert format_open_key(expected) == expected_open_key
    assert parse_open_key(expected_open_key) == expected
    for spelling in spellings:
        parsed = parse_musical_key(spelling)
        assert parsed == expected
        assert parse_standard_key(spelling) == expected


@pytest.mark.parametrize(
    "bad_key",
    ["", "   ", "0A", "13B", "0m", "13d", "8C", "H minor", "C##", "A-", "C_"],
)
def test_key_parsers_reject_invalid_strings(bad_key: str) -> None:
    with pytest.raises(ContractValidationError):
        parse_musical_key(bad_key)


# ---------------------------------------------------------------------------
# 4. Exhaustive Minimal-Semitone Camelot Transposition Solver Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("camelot_num", "open_num", "exact_shift_to_8", "expected_compat_pairs"),
    [
        (1, 6, 1, ((1, 8),)),
        (2, 7, -6, ((-1, 7), (1, 9))),
        (3, 8, -1, ((-1, 8),)),
        (4, 9, 4, ((-1, 9),)),
        (5, 10, -3, ((2, 7),)),
        (6, 11, 2, ((2, 8),)),
        (7, 12, -5, ((0, 7),)),
        (8, 1, 0, ((0, 8),)),
        (9, 2, 5, ((0, 9),)),
        (10, 3, -2, ((-2, 8),)),
        (11, 4, 3, ((-2, 9),)),
        (12, 5, -4, ((1, 7),)),
    ],
)
@pytest.mark.parametrize("src_ring", [CamelotRing.A, CamelotRing.B])
@pytest.mark.parametrize("tgt_ring", [CamelotRing.A, CamelotRing.B])
def test_spec_12_row_24_key_table_targeting_8a_and_8b(
    camelot_num: int,
    open_num: int,
    exact_shift_to_8: int,
    expected_compat_pairs: tuple[tuple[int, int], ...],
    src_ring: CamelotRing,
    tgt_ring: CamelotRing,
) -> None:
    source = CamelotKey(camelot_num, src_ring)
    target = CamelotKey(8, tgt_ring)

    expected_open_suffix = "m" if src_ring is CamelotRing.A else "d"
    assert format_open_key(source) == f"{open_num}{expected_open_suffix}"
    assert minimal_semitone_shift(source, target) == exact_shift_to_8
    assert transpose_camelot(source, exact_shift_to_8).number == 8

    sol = solve_camelot_transposition(source, target)
    assert sol.exact_semitone_shift == exact_shift_to_8
    assert sol.exact_landed_key == CamelotKey(8, src_ring)
    expected_rel = (
        HarmonicRelation.EXACT_MATCH if src_ring is tgt_ring else HarmonicRelation.RELATIVE_MODE
    )
    assert sol.exact_relation is expected_rel

    actual_compat_pairs = tuple(
        (opt.semitone_shift, opt.landed_key.number) for opt in sol.compatible_zone_options
    )
    assert actual_compat_pairs == expected_compat_pairs
    for opt in sol.compatible_zone_options:
        assert -2 <= opt.semitone_shift <= 2
        assert opt.vocal_tier is VocalShiftTier.OPTIMAL
        assert not opt.formant_lock_mandatory


def test_exhaustive_24x24_camelot_solver_invariants() -> None:
    all_keys = [
        CamelotKey(num, ring) for num in range(1, 13) for ring in (CamelotRing.A, CamelotRing.B)
    ]
    assert len(all_keys) == 24

    pair_count = 0
    for src in all_keys:
        for tgt in all_keys:
            pair_count += 1
            sol = solve_camelot_transposition(src, tgt)

            # Forward wheel rule consistency
            assert -6 <= sol.exact_semitone_shift <= 6
            assert transpose_camelot(src, sol.exact_semitone_shift).number == tgt.number
            assert transpose_camelot(src, sol.exact_semitone_shift).ring is src.ring

            # Tritone +/-6 symmetry
            if abs(sol.exact_semitone_shift) == 6:
                assert sol.exact_semitone_shifts == (-6, 6)
                assert transpose_camelot(src, -6).number == tgt.number
                assert transpose_camelot(src, 6).number == tgt.number
            else:
                assert sol.exact_semitone_shifts == (sol.exact_semitone_shift,)

            # Compatible-zone theorem: ALL 576 pairs reach harmonic compatibility within 0..+/-2 st!
            assert len(sol.compatible_zone_options) >= 1
            for opt in sol.compatible_zone_options:
                assert -2 <= opt.semitone_shift <= 2
                assert opt.vocal_tier is VocalShiftTier.OPTIMAL
                wheel_dist = (opt.landed_key.number - tgt.number) % 12
                assert wheel_dist in (0, 1, 11)
                assert opt.shared_scale_notes == (7 if wheel_dist == 0 else 6)

            # Vocal tier and split-transposition invariants
            mag = abs(sol.exact_semitone_shift)
            if mag <= 2:
                assert sol.exact_vocal_tier is VocalShiftTier.OPTIMAL
                assert not sol.formant_lock_mandatory
                assert sol.split_plan is None
                assert sol.split_plans == ()
            elif mag == 3:
                assert sol.exact_vocal_tier is VocalShiftTier.CAUTION
                assert sol.formant_lock_mandatory
                assert sol.split_plan is None
                assert sol.split_plans == ()
            else:
                assert sol.exact_vocal_tier is VocalShiftTier.SPLIT_TRANSPOSITION
                assert sol.formant_lock_mandatory
                assert sol.split_plan is not None
                assert len(sol.split_plans) == (2 if mag == 6 else 1)
                for plan in sol.split_plans:
                    assert plan.is_exact_lock
                    assert abs(plan.vocal_semitone_shift) <= 2
                    assert plan.vocal_tier is VocalShiftTier.OPTIMAL
                    assert plan.vocal_landed_key.number == plan.instrumental_landed_key.number
                    assert plan.total_semitone_effort == mag
                    assert (
                        plan.vocal_semitone_shift
                        - plan.instrumental_semitone_shift
                        - sol.exact_semitone_shift
                    ) % 12 == 0

    assert pair_count == 576


def test_split_transposition_examples_and_micro_tuning_math() -> None:
    # 2A -> 8A (tritone +/-6 st): primary vocal -2 st (12A) + instrumental +4 st (12A)
    sol_2a = solve_camelot_transposition("2A", "8A")
    assert sol_2a.exact_vocal_tier is VocalShiftTier.SPLIT_TRANSPOSITION
    assert exact_semitone_shifts("2A", "8A") == (-6, 6)
    assert sol_2a.split_plan is not None
    assert sol_2a.split_plan.vocal_semitone_shift == -2
    assert sol_2a.split_plan.instrumental_semitone_shift == 4
    assert sol_2a.split_plan.vocal_landed_key == CamelotKey(12, CamelotRing.A)
    assert sol_2a.split_plan.instrumental_landed_key == CamelotKey(12, CamelotRing.A)
    assert sol_2a.split_plan.vocal_tier is VocalShiftTier.OPTIMAL
    assert len(sol_2a.split_plans) == 2
    assert sol_2a.split_plans[1].vocal_semitone_shift == 2
    assert sol_2a.split_plans[1].instrumental_semitone_shift == -4
    assert sol_2a.split_plans[1].vocal_landed_key == CamelotKey(4, CamelotRing.A)
    assert sol_2a.split_plans[1].instrumental_landed_key == CamelotKey(4, CamelotRing.A)

    # 4A -> 8A (+4 st): vocal +2 st (6A) + instrumental -2 st (6A)
    sol_4a = solve_camelot_transposition("4A", "8A")
    assert sol_4a.split_plan is not None
    assert sol_4a.split_plan.vocal_semitone_shift == 2
    assert sol_4a.split_plan.instrumental_semitone_shift == -2
    assert sol_4a.split_plan.vocal_landed_key == CamelotKey(6, CamelotRing.A)
    assert sol_4a.split_plan.instrumental_landed_key == CamelotKey(6, CamelotRing.A)

    # 7A -> 8A (-5 st): vocal -2 st (5A) + instrumental +3 st (5A)
    sol_7a = solve_camelot_transposition("7A", "8A")
    assert sol_7a.split_plan is not None
    assert sol_7a.split_plan.vocal_semitone_shift == -2
    assert sol_7a.split_plan.instrumental_semitone_shift == 3
    assert sol_7a.split_plan.vocal_landed_key == CamelotKey(5, CamelotRing.A)
    assert sol_7a.split_plan.instrumental_landed_key == CamelotKey(5, CamelotRing.A)

    # 12A -> 8A (-4 st): vocal -2 st (10A) + instrumental +2 st (10A)
    sol_12a = solve_camelot_transposition("12A", "8A")
    assert sol_12a.split_plan is not None
    assert sol_12a.split_plan.vocal_semitone_shift == -2
    assert sol_12a.split_plan.instrumental_semitone_shift == 2
    assert sol_12a.split_plan.vocal_landed_key == CamelotKey(10, CamelotRing.A)
    assert sol_12a.split_plan.instrumental_landed_key == CamelotKey(10, CamelotRing.A)

    # Micro-tuning combined shift formula: delta_s + 12 * log2(f_master / f_track)
    expected_micro = 12.0 * math.log2(440.0 / 432.0)
    assert combined_semitone_shift(-1, 432.0, 440.0) == pytest.approx(-1.0 + expected_micro)

    sol_micro = solve_camelot_transposition(
        "Bb minor",
        "A minor",
        source_tuning_hz=432.0,
        target_tuning_hz=440.0,
    )
    assert sol_micro.exact_semitone_shift == -1
    assert sol_micro.exact_applied_semitones == pytest.approx(-1.0 + expected_micro, abs=1e-9)
    assert sol_micro.recommended_compatible_option.applied_semitones == pytest.approx(
        -1.0 + expected_micro, abs=1e-9
    )

    sol_split_micro = solve_camelot_transposition(
        "2A",
        "8A",
        source_tuning_hz=432.0,
        target_tuning_hz=444.0,
        master_tuning_hz=440.0,
    )
    assert sol_split_micro.split_plan is not None
    assert sol_split_micro.split_plan.vocal_applied_semitones == pytest.approx(
        -2.0 + 12.0 * math.log2(440.0 / 432.0), abs=1e-9
    )
    assert sol_split_micro.split_plan.instrumental_applied_semitones == pytest.approx(
        4.0 + 12.0 * math.log2(440.0 / 444.0), abs=1e-9
    )


# ---------------------------------------------------------------------------
# 5. platformdirs SQLite Track-Analysis Store Tests
# ---------------------------------------------------------------------------


class _TempDirectoryProvider:
    """Custom DirectoryProvider routing portable paths into pytest's tmp_path."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def resolve(self) -> AppDirectoryLayout:
        return AppDirectoryLayout(
            data_dir=self._root / "data",
            cache_dir=self._root / "cache",
            config_dir=self._root / "config",
        )


def _make_sample_track(
    *,
    tag: str,
    bpm: float = 128.0,
    camelot_code: str = "8A",
    tuning_hz: float = 440.0,
    profile: KeyProfile = KeyProfile.EDMA,
    with_analysis: bool = True,
) -> SourceTrackRef:
    digest = hashlib.sha256(f"audio-{tag}".encode()).hexdigest()
    sr = 48_000
    total_frames = 48_000 * 120
    if not with_analysis:
        return SourceTrackRef(
            track_id=f"track-{tag}",
            audio_sha256=digest,
            original_filename=f"{tag}.wav",
            duration_frames=total_frames,
            sample_rate_hz=sr,
            channels=2,
            integrated_lufs=-16.0,
            loudness_range_lu=5.0,
        )

    frames_per_beat = round(sr * 60.0 / bpm)
    beats = tuple(
        BeatMarker(
            time_seconds=(i * frames_per_beat) / float(sr),
            sample_frame=i * frames_per_beat,
            beat_in_bar=(i % 4) + 1,
            bar_index=i // 4,
            is_downbeat=(i % 4) == 0,
            confidence=0.95 - 0.01 * (i % 4),
        )
        for i in range(8)
    )
    grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=beats,
        beats_per_bar=4,
        first_downbeat_frame=0,
        slip_offset_frames=-128,
        range_preset=BpmRangePreset.BPM_90_180 if bpm >= 135.0 else BpmRangePreset.BPM_70_140,
        is_variable_tempo=True,
    )
    phrases = (
        PhraseSegment(
            label=PhraseLabel.INTRO,
            start_seconds=0.0,
            end_seconds=15.0,
            start_frame=0,
            end_frame=sr * 15,
            start_bar=0,
            end_bar=8,
            confidence=0.94,
            snapped_to_downbeat=True,
        ),
        PhraseSegment(
            label=PhraseLabel.DROP,
            start_seconds=15.0,
            end_seconds=45.0,
            start_frame=sr * 15,
            end_frame=sr * 45,
            start_bar=8,
            end_bar=24,
            confidence=0.97,
            snapped_to_downbeat=True,
        ),
    )
    primary_key = CamelotKey.parse(camelot_code)
    runner_key = primary_key.transpose(1)
    key_analysis = KeyAnalysis(
        primary=KeyCandidate(
            tonic=primary_key.canonical_tonic,
            mode=primary_key.mode,
            camelot=primary_key,
            strength=0.91,
        ),
        tuning_frequency_hz=tuning_hz,
        detuning_cents=tuning_offset_cents(tuning_hz, DEFAULT_CONCERT_PITCH_HZ),
        confidence=0.91,
        first_to_second_relative_strength=0.42,
        profile=profile,
        runner_up=KeyCandidate(
            tonic=runner_key.canonical_tonic,
            mode=runner_key.mode,
            camelot=runner_key,
            strength=0.53,
        ),
    )
    return SourceTrackRef(
        track_id=f"track-{tag}",
        audio_sha256=digest,
        original_filename=f"{tag}.flac",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        channels=2,
        integrated_lufs=-14.5,
        loudness_range_lu=6.2,
        beat_grid=grid,
        phrases=phrases,
        key_analysis=key_analysis,
    )


def test_storage_directory_provider_wal_schema_and_lossless_roundtrip(tmp_path: Path) -> None:
    provider = _TempDirectoryProvider(tmp_path)
    expected_db = provider.resolve().analysis_db_path
    assert expected_db == tmp_path / "data" / "track_analysis.sqlite3"

    track_full = _make_sample_track(
        tag="club-anthem",
        bpm=128.0,
        camelot_code="11A",
        tuning_hz=432.0,
        profile=KeyProfile.BGATE,
    )
    track_minimal = _make_sample_track(tag="raw-import", with_analysis=False)

    with TrackAnalysisStore(directory_provider=provider) as store:
        assert store.db_path == expected_db
        assert store.journal_mode == "wal"
        assert store.schema_version == STORAGE_SCHEMA_VERSION
        assert store.count_tracks() == 0

        rec_full = store.upsert_track(track_full)
        assert rec_full.track == track_full
        assert rec_full.audio_sha256 == track_full.audio_sha256
        assert rec_full.beat_grid == track_full.beat_grid
        assert rec_full.phrases == track_full.phrases
        assert rec_full.key_analysis == track_full.key_analysis

        rec_min = store.upsert_track(track_minimal)
        assert rec_min.track == track_minimal
        assert store.count_tracks() == 2

        missing_sha = hashlib.sha256(b"does-not-exist").hexdigest()
        assert store.get_track(missing_sha) is None
        assert store.get_record(missing_sha) is None
        assert store.delete_track(missing_sha) is False

    assert store.is_closed
    with pytest.raises(CacheIntegrityError, match="closed"):
        store.count_tracks()

    # Reopen from disk and confirm lossless persistence across sessions.
    with TrackAnalysisStore(directory_provider=provider) as reopened:
        assert reopened.schema_version == STORAGE_SCHEMA_VERSION
        assert reopened.count_tracks() == 2
        assert reopened.get_track(track_full.audio_sha256) == track_full
        assert reopened.get_track(track_minimal.audio_sha256) == track_minimal


def test_storage_platform_directory_provider_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify default PlatformDirectoryProvider wiring without polluting user home dir.
    expected_layout = AppDirectoryLayout(
        data_dir=tmp_path / "plat-data",
        cache_dir=tmp_path / "plat-cache",
        config_dir=tmp_path / "plat-config",
    )
    monkeypatch.setattr(PlatformDirectoryProvider, "resolve", lambda _self: expected_layout)

    with TrackAnalysisStore() as store:
        assert store.db_path == expected_layout.analysis_db_path
        assert store.db_path.exists()
        assert store.journal_mode == "wal"


def test_storage_upsert_overwrite_partial_update_delete_and_list(tmp_path: Path) -> None:
    db_file = tmp_path / "custom" / "analysis.sqlite3"
    track_v1 = _make_sample_track(tag="vocal-stem", bpm=124.0, camelot_code="3A", tuning_hz=432.0)
    track_v2 = _make_sample_track(tag="vocal-stem", bpm=126.0, camelot_code="8A", tuning_hz=440.0)
    assert track_v1.audio_sha256 == track_v2.audio_sha256

    with TrackAnalysisStore(db_path=db_file) as store:
        rec1 = store.upsert_track(track_v1)
        rec2 = store.upsert_track(track_v2)

        # Upsert overwrites payload while preserving original created_at_utc.
        assert rec2.created_at_utc == rec1.created_at_utc
        assert rec2.updated_at_utc >= rec1.updated_at_utc
        assert store.count_tracks() == 1
        assert store.get_track(track_v1.audio_sha256) == track_v2

        # Partial update mutates only requested MIR field atomically.
        new_key = KeyAnalysis(
            primary=KeyCandidate("G", MusicalMode.MINOR, CamelotKey(6, CamelotRing.A), 0.89),
            tuning_frequency_hz=444.0,
            detuning_cents=tuning_offset_cents(444.0, DEFAULT_CONCERT_PITCH_HZ),
            confidence=0.89,
            first_to_second_relative_strength=0.35,
            profile=KeyProfile.EDMA,
        )
        updated = store.update_analysis(track_v1.audio_sha256, key_analysis=new_key)
        assert updated is not None
        assert updated.key_analysis == new_key
        assert updated.beat_grid == track_v2.beat_grid
        assert updated.phrases == track_v2.phrases

        # List, pagination, and delete
        other = _make_sample_track(tag="second-track", bpm=140.0, camelot_code="8B")
        store.upsert_track(other)
        listed = store.list_tracks()
        assert len(listed) == 2
        assert len(store.list_tracks(limit=1)) == 1
        assert len(store.list_tracks(limit=1, offset=1)) == 1

        assert store.delete_track(track_v1.audio_sha256) is True
        assert store.delete_track(track_v1.audio_sha256) is False
        assert store.get_track(track_v1.audio_sha256) is None
        assert store.count_tracks() == 1


def test_storage_find_by_camelot_and_bpm_queries(tmp_path: Path) -> None:
    db_file = tmp_path / "query.sqlite3"
    t_8a_128 = _make_sample_track(tag="t1", bpm=128.0, camelot_code="8A")
    t_8b_126 = _make_sample_track(tag="t2", bpm=126.0, camelot_code="8B")
    t_7a_70 = _make_sample_track(tag="t3", bpm=70.0, camelot_code="7A")
    t_9a_140 = _make_sample_track(tag="t4", bpm=140.0, camelot_code="9A")
    t_2a_128 = _make_sample_track(tag="t5", bpm=128.0, camelot_code="2A")

    with TrackAnalysisStore(db_path=db_file) as store:
        for track in (t_8a_128, t_8b_126, t_7a_70, t_9a_140, t_2a_128):
            store.upsert_track(track)

        # Exact Camelot search (accepting Camelot, Open Key, and standard notation)
        exact_8a = store.find_by_camelot("A minor")
        assert {t.audio_sha256 for t in exact_8a} == {t_8a_128.audio_sha256}

        # Compatible zone search for 8A includes 7A, 8A, 8B, 9A (excludes 2A)
        compat_8a = store.find_by_camelot("8A", include_compatible=True)
        assert {t.audio_sha256 for t in compat_8a} == {
            t_8a_128.audio_sha256,
            t_8b_126.audio_sha256,
            t_7a_70.audio_sha256,
            t_9a_140.audio_sha256,
        }

        # BPM range search (strict vs half/double tempo folding)
        bpm_125_130 = store.find_by_bpm_range(125.0, 130.0)
        assert {t.audio_sha256 for t in bpm_125_130} == {
            t_8a_128.audio_sha256,
            t_8b_126.audio_sha256,
            t_2a_128.audio_sha256,
        }

        bpm_135_145_strict = store.find_by_bpm_range(135.0, 145.0, include_half_double=False)
        assert {t.audio_sha256 for t in bpm_135_145_strict} == {t_9a_140.audio_sha256}

        bpm_135_145_folded = store.find_by_bpm_range(135.0, 145.0, include_half_double=True)
        assert {t.audio_sha256 for t in bpm_135_145_folded} == {
            t_9a_140.audio_sha256,
            t_7a_70.audio_sha256,
        }

        # Combined compatible-key + BPM query
        combined = store.find_tracks(compatible_with="8A", min_bpm=125.0, max_bpm=130.0)
        assert {t.audio_sha256 for t in combined} == {
            t_8a_128.audio_sha256,
            t_8b_126.audio_sha256,
        }

        # Camelot clock wrap-around (12 <-> 1 <-> 2)
        t_12a = _make_sample_track(tag="wrap-12a", bpm=128.0, camelot_code="12A")
        t_1b = _make_sample_track(tag="wrap-1b", bpm=128.0, camelot_code="1B")
        store.upsert_track(t_12a)
        store.upsert_track(t_1b)
        compat_1a = store.find_by_camelot("1A", include_compatible=True)
        assert {t.audio_sha256 for t in compat_1a} == {
            t_12a.audio_sha256,
            t_1b.audio_sha256,
            t_2a_128.audio_sha256,
        }


def test_storage_validation_transactions_and_corruption_guards(tmp_path: Path) -> None:
    db_file = tmp_path / "guards.sqlite3"
    provider = _TempDirectoryProvider(tmp_path)

    with pytest.raises(ContractValidationError, match="not both"):
        TrackAnalysisStore(directory_provider=provider, db_path=db_file)

    track = _make_sample_track(tag="rollback-test")
    with TrackAnalysisStore(db_path=db_file) as store:
        # Strict SHA-256 validation
        for bad_sha in ("not-a-sha", "A" * 64, "deadbeef"):
            with pytest.raises(ContractValidationError, match="SHA-256"):
                store.get_track(bad_sha)
            with pytest.raises(ContractValidationError, match="SHA-256"):
                store.delete_track(bad_sha)

        # Explicit transaction rollback leaves database clean
        def _aborting_tx() -> None:
            with store.transaction():
                store.upsert_track(track)
                raise RuntimeError("abort")

        with pytest.raises(RuntimeError, match="abort"):
            _aborting_tx()
        assert store.count_tracks() == 0

        # Nested savepoint rollback preserves outer transaction work
        inner_track = _make_sample_track(tag="inner-rollback")

        def _failing_savepoint() -> None:
            with store.transaction():
                store.upsert_track(inner_track)
                raise RuntimeError("inner-abort")

        with store.transaction():
            store.upsert_track(track)
            with pytest.raises(RuntimeError, match="inner-abort"):
                _failing_savepoint()
        assert store.count_tracks() == 1
        assert store.get_track(track.audio_sha256) == track
        assert store.get_track(inner_track.audio_sha256) is None
        store.delete_track(track.audio_sha256)

        # Insert valid track then corrupt its JSON payload to test integrity guard
        store.upsert_track(track)
        with store.transaction() as conn:
            conn.execute(
                "UPDATE track_analyses SET key_analysis_json = ? WHERE audio_sha256 = ?;",
                ("{not-valid-json", track.audio_sha256),
            )
        with pytest.raises(CacheIntegrityError, match="Corrupted JSON"):
            store.get_track(track.audio_sha256)

    # Incompatible future schema version must fail closed on open
    future_db = tmp_path / "future.sqlite3"
    with TrackAnalysisStore(db_path=future_db) as store:
        pass
    raw_conn = sqlite3.connect(str(future_db))
    try:
        raw_conn.execute(
            "INSERT INTO schema_migrations (version, applied_at_utc, description) "
            "VALUES (?, ?, ?);",
            (STORAGE_SCHEMA_VERSION + 10, "2099-01-01T00:00:00+00:00", "future"),
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    with pytest.raises(CacheIntegrityError, match="newer than supported"):
        TrackAnalysisStore(db_path=future_db)


def test_storage_transaction_recovers_after_begin_immediate_lock_contention(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "lock_contention.sqlite3"
    track = _make_sample_track(tag="post-lock-write", bpm=128.0, camelot_code="8A")

    with TrackAnalysisStore(db_path=db_file, busy_timeout_ms=20) as store:
        # Hold an exclusive WAL write lock from a second connection.
        blocker = sqlite3.connect(str(db_file), isolation_level=None, timeout=0.02)
        try:
            blocker.execute("PRAGMA busy_timeout = 20;")
            blocker.execute("BEGIN IMMEDIATE;")

            # BEGIN IMMEDIATE fails with database locked; _in_transaction must remain False.
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                store.upsert_track(track)

            blocker.execute("ROLLBACK;")

            # After lock release, the next transaction must acquire a real BEGIN IMMEDIATE
            # write lock (NOT degrade into a SAVEPOINT), blocking competing writers.
            with store.transaction() as conn:
                assert conn.in_transaction
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    blocker.execute("BEGIN IMMEDIATE;")
                store.upsert_track(track)
        finally:
            if blocker.in_transaction:
                blocker.execute("ROLLBACK;")
            blocker.close()

        assert store.get_track(track.audio_sha256) == track


def test_storage_v1_to_v2_migration_source_path_lufs_and_strict_camelot_filter(
    tmp_path: Path,
) -> None:
    # Build a synthetic v1 schema SQLite database (no source_path column)
    db_file = tmp_path / "v1_library.sqlite3"
    conn = sqlite3.connect(str(db_file))
    try:
        conn.executescript(
            """
            CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at_utc TEXT NOT NULL,
                description TEXT NOT NULL
            );
            INSERT INTO schema_migrations (version, applied_at_utc, description)
            VALUES (1, '2026-01-01T00:00:00+00:00', 'initial v1');
            CREATE TABLE track_analyses (
                audio_sha256 TEXT PRIMARY KEY,
                track_id TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                duration_frames INTEGER NOT NULL,
                sample_rate_hz INTEGER NOT NULL,
                channels INTEGER NOT NULL,
                integrated_lufs REAL NOT NULL,
                loudness_range_lu REAL NOT NULL,
                nominal_bpm REAL,
                camelot_number INTEGER,
                camelot_ring TEXT,
                camelot_code TEXT,
                tuning_frequency_hz REAL,
                tuning_offset_cents REAL,
                key_confidence REAL,
                beat_grid_json TEXT,
                phrases_json TEXT NOT NULL,
                key_analysis_json TEXT,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );
            """
        )
        legacy_sha = "1" * 64
        conn.execute(
            """
            INSERT INTO track_analyses (
                audio_sha256, track_id, original_filename, duration_frames,
                sample_rate_hz, channels, integrated_lufs, loudness_range_lu,
                phrases_json, created_at_utc, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                legacy_sha,
                "legacy-1",
                "legacy.wav",
                48_000,
                48_000,
                2,
                -14.0,
                5.0,
                "[]",
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    with TrackAnalysisStore(db_path=db_file) as store:
        assert store.schema_version == STORAGE_SCHEMA_VERSION
        legacy = store.get_track("1" * 64)
        assert legacy is not None
        assert legacy.original_filename == "legacy.wav"
        assert legacy.source_path is None

        # P0-3 & P2-4: source_path + -inf & positive LUFS round-trip cleanly
        t_silent = replace(
            _make_sample_track(tag="silent", bpm=128.0, camelot_code="8A"),
            integrated_lufs=-math.inf,
            source_path="/audio/silent_8A.wav",
        )
        t_loud = replace(
            _make_sample_track(tag="loud", bpm=128.0, camelot_code="7A"),
            integrated_lufs=2.5,
            source_path="/audio/loud_7A.wav",
        )
        t_8b = _make_sample_track(tag="rel", bpm=128.0, camelot_code="8B")
        t_9a = _make_sample_track(tag="plus1", bpm=128.0, camelot_code="9A")
        t_7b = _make_sample_track(tag="diag-minus", bpm=128.0, camelot_code="7B")
        t_9b = _make_sample_track(tag="diag-plus", bpm=128.0, camelot_code="9B")
        for trk in (t_silent, t_loud, t_8b, t_9a, t_7b, t_9b):
            store.upsert_track(trk)

        reloaded_silent = store.get_track(t_silent.audio_sha256)
        assert reloaded_silent is not None
        assert reloaded_silent.source_path == "/audio/silent_8A.wav"
        assert math.isinf(reloaded_silent.integrated_lufs)
        assert reloaded_silent.integrated_lufs < 0.0

        reloaded_loud = store.get_track(t_loud.audio_sha256)
        assert reloaded_loud is not None
        assert reloaded_loud.source_path == "/audio/loud_7A.wav"
        assert reloaded_loud.integrated_lufs == pytest.approx(2.5)

        # P1-13: SQLite compatible_with strictly matches CamelotKey.is_harmonically_compatible()
        matches = store.find_tracks(compatible_with="8A")
        matched_codes = {r.key_analysis.camelot.code for r in matches if r.key_analysis is not None}
        assert matched_codes == {"7A", "8A", "8B", "9A"}
        assert "7B" not in matched_codes
        assert "9B" not in matched_codes


def test_goal2_slice_a_storage_validation_and_corrupted_schema_version(tmp_path: Path) -> None:
    """Storage rejects bad types in update_analysis and wraps non-int schema version errors."""
    from typing import Any

    db_file = tmp_path / "hardening.sqlite3"
    with TrackAnalysisStore(db_path=db_file) as store:
        trk = _make_sample_track(tag="strict", bpm=128.0, camelot_code="8A")
        store.upsert_track(trk)

        bad_phrases: Any = None
        with pytest.raises(ContractValidationError, match="phrases"):
            store.update_analysis(trk.audio_sha256, phrases=bad_phrases)
        bad_str_phrases: Any = "not-a-phrase-list"
        with pytest.raises(ContractValidationError, match="phrases"):
            store.update_analysis(trk.audio_sha256, phrases=bad_str_phrases)
        bad_grid: Any = {"not": "a grid"}
        with pytest.raises(ContractValidationError, match="beat_grid"):
            store.update_analysis(trk.audio_sha256, beat_grid=bad_grid)
        bad_key: Any = "8A"
        with pytest.raises(ContractValidationError, match="key_analysis"):
            store.update_analysis(trk.audio_sha256, key_analysis=bad_key)

    # Corrupt schema_migrations.version with a non-integer string and verify CacheIntegrityError
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute("DROP TABLE schema_migrations;")
        conn.execute(
            "CREATE TABLE schema_migrations ("
            "version TEXT, applied_at_utc TEXT NOT NULL, description TEXT NOT NULL);"
        )
        conn.execute(
            "INSERT INTO schema_migrations VALUES ('corrupted-ver', '2026-01-01', 'corrupt');"
        )
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(CacheIntegrityError, match="schema_migrations"):
        TrackAnalysisStore(db_path=db_file)


def test_l1_hpcp_parameter_validation_and_non_finite_fold_rejection() -> None:
    """L-1: compute_hpcp_36 validates parameters and fold_hpcp_36_to_12 rejects NaN/Inf cleanly."""
    import warnings

    sr = 48_000
    t = np.arange(sr // 4, dtype=np.float64) / float(sr)
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # Invalid compute_hpcp_36 parameters raise ContractValidationError
    with pytest.raises(ContractValidationError, match="min_freq_hz"):
        compute_hpcp_36(tone, sr, min_freq_hz=0.0)
    with pytest.raises(ContractValidationError, match="max_freq_hz"):
        compute_hpcp_36(tone, sr, max_freq_hz=-100.0)
    with pytest.raises(ContractValidationError, match="window_semitones"):
        compute_hpcp_36(tone, sr, window_semitones=0.0)
    with pytest.raises(ContractValidationError, match="window_semitones"):
        compute_hpcp_36(tone, sr, window_semitones=True)
    with pytest.raises(ContractValidationError, match="num_harmonics"):
        compute_hpcp_36(tone, sr, num_harmonics=0)
    with pytest.raises(ContractValidationError, match="num_harmonics"):
        compute_hpcp_36(tone, sr, num_harmonics=True)
    with pytest.raises(ContractValidationError, match="harmonic_decay"):
        compute_hpcp_36(tone, sr, harmonic_decay=0.0)
    with pytest.raises(ContractValidationError, match="harmonic_decay"):
        compute_hpcp_36(tone, sr, harmonic_decay=1.2)
    with pytest.raises(ContractValidationError, match="harmonic_decay"):
        compute_hpcp_36(tone, sr, harmonic_decay=float("nan"))

    # Non-finite 36-bin HPCP vectors raise AudioProcessingError with zero RuntimeWarning
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_hpcp = np.ones(36, dtype=np.float64)
        bad_hpcp[5] = bad_val
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(AudioProcessingError, match="NaN or Inf"):
                fold_hpcp_36_to_12(bad_hpcp)


def test_goal2_remediation_storage_transaction_commit_rollback_and_savepoint_guards(
    tmp_path: Path,
) -> None:
    """Defect 10: COMMIT failure rolls back cleanly; savepoint guards check conn.in_transaction."""
    db_file = tmp_path / "tx_hardening.sqlite3"
    track_a = _make_sample_track(tag="commit-fail-a")
    track_b = _make_sample_track(tag="commit-recover-b")

    class _FailCommitConnProxy:
        """Proxy around a real sqlite3.Connection that fails the first COMMIT while keeping tx."""

        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner
            self.fail_next_commit = True
            self.rollback_calls = 0

        @property
        def in_transaction(self) -> bool:
            return self._inner.in_transaction

        def execute(
            self,
            sql: str,
            params: tuple[str | int | float | bytes | None, ...] | None = None,
        ) -> sqlite3.Cursor:
            if sql.strip().upper() == "COMMIT;" and self.fail_next_commit:
                self.fail_next_commit = False
                raise sqlite3.OperationalError("simulated COMMIT I/O failure")
            if sql.strip().upper() == "ROLLBACK;":
                self.rollback_calls += 1
            if params is None:
                return self._inner.execute(sql)
            return self._inner.execute(sql, params)

        def close(self) -> None:
            self._inner.close()

    with TrackAnalysisStore(db_path=db_file) as store:
        real_conn = store._conn
        assert real_conn is not None
        proxy = _FailCommitConnProxy(real_conn)
        store._conn = cast("sqlite3.Connection", proxy)

        # Failed COMMIT must issue ROLLBACK (since conn.in_transaction is True) and re-raise
        with pytest.raises(sqlite3.OperationalError, match="simulated COMMIT"):
            store.upsert_track(track_a)

        assert proxy.rollback_calls == 1
        assert real_conn.in_transaction is False
        assert store.count_tracks() == 0

        # Subsequent transaction works cleanly without stranded transaction state
        store._conn = real_conn
        store.upsert_track(track_b)
        assert store.count_tracks() == 1

        # Nested savepoint where SQLite/caller already ended the transaction must NOT mask
        # the original exception with `sqlite3.OperationalError: no such savepoint`.
        def _trigger_nested_rollback() -> None:
            with store.transaction() as c1, store.transaction() as c2:
                c2.execute("ROLLBACK;")
                assert c1.in_transaction is False
                raise RuntimeError("original-inner-error")

        with pytest.raises(RuntimeError, match="original-inner-error"):
            _trigger_nested_rollback()

        # Store remains usable after nested rollback edge case
        assert store.get_track(track_b.audio_sha256) == track_b
