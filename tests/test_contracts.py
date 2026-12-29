"""Behavioral unit tests for Mashup Studio frozen contracts and app stub."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import scipy
import soundfile

from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.app import main as app_main
from mashup_studio.contracts import (
    DEFAULT_CONCERT_PITCH_HZ,
    MIPMAP_DEFAULT_BASE_BUCKET_FRAMES,
    MIPMAP_DEFAULT_LEVELS,
    MIPMAP_HEADER_MAGIC,
    MIPMAP_SUMMARY_CHANNELS,
    SCHEMA_VERSION,
    AppDirectoryLayout,
    BeatGrid,
    BeatMarker,
    BeatTracker,
    BpmRangePreset,
    CamelotKey,
    CamelotRing,
    ContractValidationError,
    CueKind,
    CueMarker,
    DirectoryProvider,
    GainEnvelopePoint,
    IsolatorEnvelopePoint,
    IsolatorSettings,
    KeyAnalysis,
    KeyCandidate,
    KeyDetector,
    KeyProfile,
    LicenseComplianceError,
    LicenseTrack,
    ManifestSerializationError,
    MashupProjectManifest,
    MipmapBuilder,
    MipmapDType,
    MipmapLevelHeader,
    MipmapPyramidHeader,
    ModelCheckpointRef,
    ModelLicenseTier,
    MusicalMode,
    PhraseLabel,
    PhraseSegment,
    PhraseSegmenter,
    PitchShiftSpec,
    ProjectManifestStore,
    SourceTrackRef,
    StemCacheKey,
    StemCacheStore,
    StemClip,
    StemKind,
    StemSeparationParams,
    StemSeparator,
    StretchCacheKey,
    StretchQualityMode,
    TempoAutomationPoint,
    TimePitchStretcher,
    VocalShiftTier,
    WarpAnchor,
    net_semitone_shift,
    tempo_duration_ratio,
    tempo_speed_ratio,
    tuning_offset_cents,
    validate_sha256,
    validate_track_b_package,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

SAMPLE_SHA_A = hashlib.sha256(b"track-a-audio").hexdigest()
SAMPLE_SHA_B = hashlib.sha256(b"track-b-audio").hexdigest()
MODEL_SHA = hashlib.sha256(b"kim-melband-roformer-v1").hexdigest()


def _make_sample_beat_grid(
    *,
    sample_rate_hz: int = 48_000,
    total_frames: int = 11_520_000,
    bpm: float = 128.0,
) -> BeatGrid:
    frames_per_beat = round(sample_rate_hz * 60.0 / bpm)
    beats = tuple(
        BeatMarker(
            time_seconds=(i * frames_per_beat) / sample_rate_hz,
            sample_frame=i * frames_per_beat,
            beat_in_bar=(i % 4) + 1,
            bar_index=i // 4,
            is_downbeat=(i % 4) == 0,
            confidence=0.95,
        )
        for i in range(8)
    )
    return BeatGrid(
        sample_rate_hz=sample_rate_hz,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=beats,
        beats_per_bar=4,
        first_downbeat_frame=0,
        slip_offset_frames=0,
        range_preset=BpmRangePreset.BPM_70_140,
        is_variable_tempo=False,
    )


def _make_sample_manifest() -> MashupProjectManifest:
    key_a = KeyAnalysis(
        primary=KeyCandidate(
            tonic="A",
            mode=MusicalMode.MINOR,
            camelot=CamelotKey(8, CamelotRing.A),
            strength=0.92,
        ),
        tuning_frequency_hz=440.0,
        detuning_cents=0.0,
        confidence=0.92,
        first_to_second_relative_strength=0.45,
        profile=KeyProfile.EDMA,
        runner_up=KeyCandidate(
            tonic="C",
            mode=MusicalMode.MAJOR,
            camelot=CamelotKey(8, CamelotRing.B),
            strength=0.51,
        ),
    )
    key_b = KeyAnalysis(
        primary=KeyCandidate(
            tonic="Bb",
            mode=MusicalMode.MINOR,
            camelot=CamelotKey(3, CamelotRing.A),
            strength=0.88,
        ),
        tuning_frequency_hz=432.0,
        detuning_cents=tuning_offset_cents(432.0, 440.0),
        confidence=0.88,
        first_to_second_relative_strength=0.38,
        profile=KeyProfile.BGATE,
    )
    track_a = SourceTrackRef(
        track_id="track-a",
        audio_sha256=SAMPLE_SHA_A,
        original_filename="instrumental_128bpm.flac",
        duration_frames=11_520_000,
        sample_rate_hz=48_000,
        channels=2,
        integrated_lufs=-14.2,
        loudness_range_lu=5.4,
        beat_grid=_make_sample_beat_grid(),
        phrases=(
            PhraseSegment(
                label=PhraseLabel.INTRO,
                start_seconds=0.0,
                end_seconds=15.0,
                start_frame=0,
                end_frame=720_000,
                start_bar=0,
                end_bar=8,
                confidence=0.96,
                snapped_to_downbeat=True,
            ),
            PhraseSegment(
                label=PhraseLabel.CHORUS,
                start_seconds=15.0,
                end_seconds=45.0,
                start_frame=720_000,
                end_frame=2_160_000,
                start_bar=8,
                end_bar=24,
                confidence=0.94,
                snapped_to_downbeat=True,
            ),
        ),
        key_analysis=key_a,
    )
    track_b = SourceTrackRef(
        track_id="track-b",
        audio_sha256=SAMPLE_SHA_B,
        original_filename="vocal_124bpm.wav",
        duration_frames=9_600_000,
        sample_rate_hz=48_000,
        channels=2,
        integrated_lufs=-16.0,
        loudness_range_lu=7.1,
        beat_grid=_make_sample_beat_grid(total_frames=9_600_000, bpm=124.0),
        phrases=(
            PhraseSegment(
                label=PhraseLabel.VERSE,
                start_seconds=0.0,
                end_seconds=15.48387,
                start_frame=0,
                end_frame=743_226,
                start_bar=0,
                end_bar=8,
                confidence=0.91,
                snapped_to_downbeat=True,
            ),
        ),
        key_analysis=key_b,
    )
    vocal_params = StemSeparationParams(
        model_id="kim-melband-roformer-vocals",
        model_sha256=MODEL_SHA,
        sample_rate_hz=48_000,
        overlap=4,
        two_stage_dry_vocal=True,
        phase_exact_subtraction=True,
        bleed_gate_enabled=True,
        extra_options=(("chunk_size", "485100"), ("window", "hann")),
    )
    vocal_cache_key = StemCacheKey(
        source_audio_sha256=SAMPLE_SHA_B,
        stem_kind=StemKind.LEAD_VOCALS,
        params=vocal_params,
    )
    inst_clip = StemClip(
        clip_id="clip-inst",
        track_id="track-a",
        stem_kind=StemKind.INSTRUMENTAL,
        source_in_frame=0,
        source_out_frame=11_520_000,
        timeline_offset_frames=0,
        isolator=IsolatorSettings(vocal_pocket_carve_db=-3.5),
        gain_envelope=(
            GainEnvelopePoint(position_beats=0.0, gain_db=0.0),
            GainEnvelopePoint(position_beats=32.0, gain_db=-1.5),
        ),
        isolator_envelope=(
            IsolatorEnvelopePoint(
                position_beats=0.0, low_gain_db=0.0, mid_gain_db=0.0, high_gain_db=0.0
            ),
            IsolatorEnvelopePoint(
                position_beats=32.0, low_gain_db=0.0, mid_gain_db=-3.0, high_gain_db=0.0
            ),
        ),
    )
    vocal_clip = StemClip(
        clip_id="clip-vox",
        track_id="track-b",
        stem_kind=StemKind.LEAD_VOCALS,
        source_in_frame=0,
        source_out_frame=9_600_000,
        timeline_offset_frames=720_000,
        stem_cache_key=vocal_cache_key,
        time_map=(
            WarpAnchor(source_frame=0, target_frame=0, pinned=True),
            WarpAnchor(source_frame=9_600_000, target_frame=9_300_000, pinned=True),
        ),
        pitch_shift=PitchShiftSpec(
            semitone_interval=-1,
            micro_tuning_cents=31.77,
            formant_preserve=True,
            formant_base_hz=400.0,
        ),
        gain_db=-0.5,
        isolator=IsolatorSettings(high_pass_enabled=True, high_pass_hz=100.0),
    )
    return MashupProjectManifest(
        project_id="proj-demo-001",
        title="Midnight Club Mashup",
        schema_version=SCHEMA_VERSION,
        license_track=LicenseTrack.TRACK_B_PERMISSIVE,
        sample_rate_hz=48_000,
        master_bpm=128.0,
        master_key=CamelotKey(8, CamelotRing.A),
        concert_pitch_hz=DEFAULT_CONCERT_PITCH_HZ,
        mixing_reference_lufs=-16.0,
        mono_club_check=False,
        tempo_automation=(
            TempoAutomationPoint(position_beats=0.0, bpm=128.0),
            TempoAutomationPoint(position_beats=64.0, bpm=130.0),
        ),
        tracks=(track_a, track_b),
        clips=(inst_clip, vocal_clip),
        cue_markers=(
            CueMarker(
                cue_id="cue-1",
                label="Vocal In",
                position_beats=32.0,
                kind=CueKind.VOCAL_IN,
                color_hex="#00FF88",
            ),
            CueMarker(
                cue_id="cue-2",
                label="Chorus Loop",
                position_beats=64.0,
                kind=CueKind.LOOP,
                color_hex="#FF4400",
                loop_length_beats=16.0,
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Frozen & Slotted Dataclass Contract Guarantees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "instance_factory",
    [
        lambda tmp_path: AppDirectoryLayout(
            data_dir=tmp_path / "data",
            cache_dir=tmp_path / "cache",
            config_dir=tmp_path / "config",
        ),
        lambda _tmp_path: ModelCheckpointRef(
            model_id="kim-melband-roformer",
            filename="Kim_MelBandRoformer.ckpt",
            sha256=MODEL_SHA,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        ),
        lambda _tmp_path: CamelotKey(8, CamelotRing.A),
        lambda _tmp_path: KeyCandidate("A", MusicalMode.MINOR, CamelotKey(8, CamelotRing.A), 0.9),
        lambda _tmp_path: KeyAnalysis(
            primary=KeyCandidate("A", MusicalMode.MINOR, CamelotKey(8, CamelotRing.A), 0.9)
        ),
        lambda _tmp_path: BeatMarker(0.0, 0, 1, 0, True),
        lambda _tmp_path: WarpAnchor(0, 0),
        lambda _tmp_path: _make_sample_beat_grid(),
        lambda _tmp_path: PhraseSegment(PhraseLabel.INTRO, 0.0, 15.0, 0, 720_000, 0, 8),
        lambda _tmp_path: StemSeparationParams("model", MODEL_SHA),
        lambda _tmp_path: StemCacheKey(
            SAMPLE_SHA_A, StemKind.VOCALS, StemSeparationParams("model", MODEL_SHA)
        ),
        lambda _tmp_path: PitchShiftSpec(),
        lambda _tmp_path: StretchCacheKey(
            SAMPLE_SHA_A, 48_000, StretchQualityMode.OFFLINE_MASTER, PitchShiftSpec(), ()
        ),
        lambda _tmp_path: MipmapLevelHeader(0, 64, 10, 0, 240),
        lambda _tmp_path: MipmapPyramidHeader.for_audio(
            source_digest=SAMPLE_SHA_A,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=48_000,
            total_frames=48_000,
        ),
        lambda _tmp_path: TempoAutomationPoint(0.0, 128.0),
        lambda _tmp_path: IsolatorSettings(),
        lambda _tmp_path: GainEnvelopePoint(0.0, 0.0),
        lambda _tmp_path: IsolatorEnvelopePoint(0.0, 0.0, 0.0, 0.0),
        lambda _tmp_path: CueMarker("c1", "Drop", 32.0),
        lambda _tmp_path: _make_sample_manifest().tracks[0],
        lambda _tmp_path: _make_sample_manifest().clips[0],
        lambda _tmp_path: _make_sample_manifest(),
    ],
)
def test_all_contract_dataclasses_are_frozen_and_slotted(
    instance_factory: Callable[[Path], object], tmp_path: Path
) -> None:
    instance = instance_factory(tmp_path)
    assert dataclasses.is_dataclass(instance)
    assert hasattr(type(instance), "__slots__")
    assert not hasattr(instance, "__dict__")
    first_field = dataclasses.fields(instance)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, first_field, None)


# ---------------------------------------------------------------------------
# 2. SHA-256 Digest & Content-Addressed Stem / Stretch Cache Keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_digest",
    [
        "",
        "abc123",
        "A" * 64,
        "g" * 64,
        SAMPLE_SHA_A[:-1],
        SAMPLE_SHA_A + "0",
        f" {SAMPLE_SHA_A}",
    ],
)
def test_validate_sha256_rejects_invalid_digests(bad_digest: str) -> None:
    with pytest.raises(ContractValidationError):
        validate_sha256(bad_digest)


def test_stem_cache_key_digest_determinism_and_sensitivity() -> None:
    base_params = StemSeparationParams(
        model_id="scformer_fp16",
        model_sha256=MODEL_SHA,
        sample_rate_hz=48_000,
        overlap=4,
        two_stage_dry_vocal=False,
        phase_exact_subtraction=True,
        bleed_gate_enabled=False,
        extra_options=(("batch_size", "4"), ("normalize", "false")),
    )
    key_1 = StemCacheKey(SAMPLE_SHA_A, StemKind.VOCALS, base_params)
    key_2 = StemCacheKey(SAMPLE_SHA_A, StemKind.VOCALS, base_params)
    assert key_1.digest() == key_2.digest()
    assert validate_sha256(key_1.digest()) == key_1.digest()
    assert key_1.relative_cache_path() == f"stems/{SAMPLE_SHA_A[:2]}/{key_1.digest()}.f32"
    assert (
        key_1.relative_cache_path(".stem.f32")
        == f"stems/{SAMPLE_SHA_A[:2]}/{key_1.digest()}.stem.f32"
    )

    for bad_ext in ("", ".", "f32", ".f32/../../evil", r".f32\..\evil", "..f32", ".f 32"):
        with pytest.raises(ContractValidationError, match="extension"):
            key_1.relative_cache_path(bad_ext)

    variants = [
        StemCacheKey(SAMPLE_SHA_B, StemKind.VOCALS, base_params),
        StemCacheKey(SAMPLE_SHA_A, StemKind.DRUMS, base_params),
        StemCacheKey(SAMPLE_SHA_A, StemKind.VOCALS, base_params, cache_schema_version=2),
        StemCacheKey(
            SAMPLE_SHA_A,
            StemKind.VOCALS,
            dataclasses.replace(base_params, overlap=8),
        ),
        StemCacheKey(
            SAMPLE_SHA_A,
            StemKind.VOCALS,
            dataclasses.replace(base_params, two_stage_dry_vocal=True),
        ),
        StemCacheKey(
            SAMPLE_SHA_A,
            StemKind.VOCALS,
            dataclasses.replace(base_params, phase_exact_subtraction=False),
        ),
        StemCacheKey(
            SAMPLE_SHA_A,
            StemKind.VOCALS,
            dataclasses.replace(base_params, bleed_gate_enabled=True),
        ),
        StemCacheKey(
            SAMPLE_SHA_A,
            StemKind.VOCALS,
            dataclasses.replace(base_params, sample_rate_hz=44_100),
        ),
        StemCacheKey(
            SAMPLE_SHA_A,
            StemKind.VOCALS,
            dataclasses.replace(base_params, extra_options=(("batch_size", "8"),)),
        ),
    ]
    digests = {key_1.digest(), *(variant.digest() for variant in variants)}
    assert len(digests) == len(variants) + 1


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (lambda: StemSeparationParams(model_id="  ", model_sha256=MODEL_SHA), "model_id"),
        (
            lambda: StemSeparationParams(
                model_id="mel_roformer", model_sha256=MODEL_SHA, sample_rate_hz=96_000
            ),
            "sample_rate_hz",
        ),
        (
            lambda: StemSeparationParams(
                model_id="mel_roformer", model_sha256=MODEL_SHA, sample_rate_hz=22_050
            ),
            "sample_rate_hz",
        ),
        (
            lambda: StemSeparationParams(
                model_id="mel_roformer", model_sha256=MODEL_SHA, overlap=0
            ),
            "overlap",
        ),
        (
            lambda: StemSeparationParams(
                model_id="mel_roformer",
                model_sha256=MODEL_SHA,
                extra_options=(("z", "1"), ("a", "2")),
            ),
            "sorted",
        ),
        (
            lambda: StemSeparationParams(
                model_id="mel_roformer",
                model_sha256=MODEL_SHA,
                extra_options=(("a", "1"), ("a", "2")),
            ),
            "Duplicate",
        ),
        (
            lambda: StemSeparationParams(
                model_id="mel_roformer",
                model_sha256=MODEL_SHA,
                extra_options=(("", "1"),),
            ),
            "key",
        ),
    ],
)
def test_stem_separation_params_validation(
    factory: Callable[[], StemSeparationParams], match: str
) -> None:
    with pytest.raises(ContractValidationError, match=match):
        factory()


def test_stretch_cache_key_digest_and_validation() -> None:
    key = StretchCacheKey(
        stem_cache_digest=SAMPLE_SHA_A,
        sample_rate_hz=48_000,
        quality_mode=StretchQualityMode.OFFLINE_MASTER,
        pitch_shift=PitchShiftSpec(semitone_interval=-1, micro_tuning_cents=31.77),
        time_map=(WarpAnchor(0, 0), WarpAnchor(48_000, 45_000)),
    )
    assert validate_sha256(key.digest()) == key.digest()

    # Negative zero and sub-micro rounding to zero must hash identically to +0.0
    pos_zero = StretchCacheKey(
        stem_cache_digest=SAMPLE_SHA_A,
        sample_rate_hz=48_000,
        quality_mode=StretchQualityMode.OFFLINE_MASTER,
        pitch_shift=PitchShiftSpec(micro_tuning_cents=0.0, formant_base_hz=0.0),
        time_map=(),
    )
    neg_zero = StretchCacheKey(
        stem_cache_digest=SAMPLE_SHA_A,
        sample_rate_hz=48_000,
        quality_mode=StretchQualityMode.OFFLINE_MASTER,
        pitch_shift=PitchShiftSpec(micro_tuning_cents=-0.0, formant_base_hz=-0.0),
        time_map=(),
    )
    tiny_neg = StretchCacheKey(
        stem_cache_digest=SAMPLE_SHA_A,
        sample_rate_hz=48_000,
        quality_mode=StretchQualityMode.OFFLINE_MASTER,
        pitch_shift=PitchShiftSpec(micro_tuning_cents=-1e-9, formant_base_hz=0.0),
        time_map=(),
    )
    assert pos_zero == neg_zero
    assert pos_zero.digest() == neg_zero.digest() == tiny_neg.digest()

    with pytest.raises(ContractValidationError, match="Nyquist"):
        StretchCacheKey(
            stem_cache_digest=SAMPLE_SHA_A,
            sample_rate_hz=44_100,
            quality_mode=StretchQualityMode.LIVE_PREVIEW,
            pitch_shift=PitchShiftSpec(tonality_limit_hz=23_000.0),
            time_map=(),
        )

    with pytest.raises(ContractValidationError, match="strictly greater"):
        StretchCacheKey(
            stem_cache_digest=SAMPLE_SHA_A,
            sample_rate_hz=48_000,
            quality_mode=StretchQualityMode.OFFLINE_MASTER,
            pitch_shift=PitchShiftSpec(),
            time_map=(WarpAnchor(100, 100), WarpAnchor(100, 200)),
        )


# ---------------------------------------------------------------------------
# 3. Licensing Track B Compliance & Portable Directory Layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "excluded_pkg",
    ["librubberband", "RubberBand", "pyrubberband", "pedalboard", "mutagen", "aalink", "Essentia"],
)
def test_track_b_rejects_excluded_copyleft_packages(excluded_pkg: str) -> None:
    with pytest.raises(LicenseComplianceError):
        validate_track_b_package(excluded_pkg)


@pytest.mark.parametrize(
    "allowed_pkg",
    ["signalsmith-stretch", "pyside6", "soundfile", "platformdirs", "nanobind", "numpy", "scipy"],
)
def test_track_b_accepts_permissive_and_lgpl_packages(allowed_pkg: str) -> None:
    validate_track_b_package(allowed_pkg)


def test_model_checkpoint_licensing_enforcement() -> None:
    mit_model = ModelCheckpointRef(
        model_id="kim-melband-roformer",
        filename="Kim_MelBandRoformer.ckpt",
        sha256=MODEL_SHA,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mit_model.assert_track_b_allowed()

    uvr_model = ModelCheckpointRef(
        model_id="uvr-kara-2",
        filename="UVR_MDXNET_KARA_2.onnx",
        sha256=MODEL_SHA,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
        attribution="UVR (Anjok07 & aufr33)",
    )
    uvr_model.assert_track_b_allowed()

    with pytest.raises(ContractValidationError, match="attribution"):
        ModelCheckpointRef(
            model_id="uvr-kara-2",
            filename="UVR_MDXNET_KARA_2.onnx",
            sha256=MODEL_SHA,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
        )

    excluded_model = ModelCheckpointRef(
        model_id="htdemucs_ft",
        filename="htdemucs_ft.th",
        sha256=MODEL_SHA,
        code_license="MIT",
        weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
    )
    with pytest.raises(LicenseComplianceError):
        excluded_model.assert_track_b_allowed()

    for disguised_id in ("meta/htdemucs-ft", "HTDemucs_6s", "madmom-downbeat"):
        disguised = ModelCheckpointRef(
            model_id=disguised_id,
            filename="weights.onnx",
            sha256=MODEL_SHA,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        )
        with pytest.raises(LicenseComplianceError):
            disguised.assert_track_b_allowed()


def test_app_directory_layout_and_platformdirs_provider(tmp_path: Path) -> None:
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
        cache_quota_bytes=10 * 1024**3,
    )
    assert layout.models_dir == tmp_path / "data" / "models"
    assert layout.analysis_db_path == tmp_path / "data" / "track_analysis.sqlite3"
    assert layout.stems_cache_dir == tmp_path / "cache" / "stems"
    assert layout.mipmaps_cache_dir == tmp_path / "cache" / "mipmaps"
    assert layout.stretch_cache_dir == tmp_path / "cache" / "stretch"

    with pytest.raises(ContractValidationError, match="cache_quota_bytes"):
        AppDirectoryLayout(
            data_dir=tmp_path / "data",
            cache_dir=tmp_path / "cache",
            config_dir=tmp_path / "config",
            cache_quota_bytes=0,
        )

    provider = PlatformDirectoryProvider()
    assert isinstance(provider, DirectoryProvider)
    resolved = provider.resolve()
    assert resolved.data_dir.name == "mashup-studio"
    assert resolved.cache_dir.name == "mashup-studio"
    assert resolved.config_dir.name == "mashup-studio"


# ---------------------------------------------------------------------------
# 4. 24-Key Camelot Wheel, Harmonic Solver, KeyAnalysis & Tempo Math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("number", "minor_tonic", "major_tonic", "open_num", "exact_shift_to_8"),
    [
        (1, "Ab", "B", 6, 1),
        (2, "Eb", "F#", 7, -6),
        (3, "Bb", "Db", 8, -1),
        (4, "F", "Ab", 9, 4),
        (5, "C", "Eb", 10, -3),
        (6, "G", "Bb", 11, 2),
        (7, "D", "F", 12, -5),
        (8, "A", "C", 1, 0),
        (9, "E", "G", 2, 5),
        (10, "B", "D", 3, -2),
        (11, "F#", "A", 4, 3),
        (12, "Db", "E", 5, -4),
    ],
)
def test_camelot_24_key_table_and_harmonic_solver(
    number: int,
    minor_tonic: str,
    major_tonic: str,
    open_num: int,
    exact_shift_to_8: int,
) -> None:
    target_minor = CamelotKey(8, CamelotRing.A)
    target_major = CamelotKey(8, CamelotRing.B)

    minor_key = CamelotKey(number, CamelotRing.A)
    major_key = CamelotKey(number, CamelotRing.B)

    assert minor_key.code == f"{number}A"
    assert major_key.code == f"{number}B"
    assert CamelotKey.parse(f"{number}a") == minor_key
    assert CamelotKey.parse(f"{number}b") == major_key
    assert minor_key.open_key == f"{open_num}m"
    assert major_key.open_key == f"{open_num}d"
    assert minor_key.canonical_name == f"{minor_tonic} minor"
    assert major_key.canonical_name == f"{major_tonic} major"
    assert CamelotKey.from_tonic_mode(minor_tonic, MusicalMode.MINOR) == minor_key
    assert CamelotKey.from_tonic_mode(major_tonic, MusicalMode.MAJOR) == major_key

    assert minor_key.semitones_to(target_minor) == exact_shift_to_8
    assert minor_key.transpose(exact_shift_to_8) == target_minor
    assert major_key.semitones_to(target_major) == exact_shift_to_8
    assert major_key.transpose(exact_shift_to_8) == target_major

    # Spec theorem: every key on the same ring reaches a compatible zone within +-2 semitones.
    nearest = minor_key.nearest_compatible_shifts(target_minor)
    assert len(nearest) >= 1
    for shift, landed in nearest:
        assert -2 <= shift <= 2
        assert landed.is_harmonically_compatible(target_minor)


@pytest.mark.parametrize(
    ("tonic_a", "tonic_b", "mode", "expected_code"),
    [
        ("G#", "Ab", MusicalMode.MINOR, "1A"),
        ("D#", "Eb", MusicalMode.MINOR, "2A"),
        ("A#", "Bb", MusicalMode.MINOR, "3A"),
        ("F#", "Gb", MusicalMode.MINOR, "11A"),
        ("C#", "Db", MusicalMode.MINOR, "12A"),
        ("F#", "Gb", MusicalMode.MAJOR, "2B"),
        ("C#", "Db", MusicalMode.MAJOR, "3B"),
        ("G#", "Ab", MusicalMode.MAJOR, "4B"),
    ],
)
def test_camelot_enharmonic_spellings(
    tonic_a: str,
    tonic_b: str,
    mode: MusicalMode,
    expected_code: str,
) -> None:
    key_a = CamelotKey.from_tonic_mode(tonic_a, mode)
    key_b = CamelotKey.from_tonic_mode(tonic_b, mode)
    assert key_a == key_b == CamelotKey.parse(expected_code)


def test_camelot_tritone_tie_and_vocal_tiers() -> None:
    target = CamelotKey(8, CamelotRing.A)
    assert CamelotKey(2, CamelotRing.A).nearest_compatible_shifts(target) == (
        (-1, CamelotKey(7, CamelotRing.A)),
        (1, CamelotKey(9, CamelotRing.A)),
    )
    assert CamelotKey(8, CamelotRing.A).is_harmonically_compatible(CamelotKey(8, CamelotRing.B))
    assert not CamelotKey(7, CamelotRing.A).is_harmonically_compatible(CamelotKey(8, CamelotRing.B))

    assert CamelotKey.classify_vocal_shift(0) is VocalShiftTier.OPTIMAL
    assert CamelotKey.classify_vocal_shift(-2) is VocalShiftTier.OPTIMAL
    assert CamelotKey.classify_vocal_shift(3) is VocalShiftTier.CAUTION
    assert CamelotKey.classify_vocal_shift(-4) is VocalShiftTier.SPLIT_TRANSPOSITION
    assert CamelotKey.classify_vocal_shift(6) is VocalShiftTier.SPLIT_TRANSPOSITION


@pytest.mark.parametrize("bad_code", ["0A", "13A", "8C", "", "A8", "8"])
def test_camelot_parse_rejects_invalid_codes(bad_code: str) -> None:
    with pytest.raises(ContractValidationError):
        CamelotKey.parse(bad_code)


def test_micro_tuning_and_tempo_math() -> None:
    assert tuning_offset_cents(432.0, 440.0) == pytest.approx(-31.7666536, abs=1e-5)
    assert net_semitone_shift(0, 432.0, 440.0) == pytest.approx(0.3176665, abs=1e-5)
    assert net_semitone_shift(-1, 432.0, 440.0) == pytest.approx(-0.6823335, abs=1e-5)

    pitch = PitchShiftSpec(semitone_interval=1, micro_tuning_cents=0.0)
    assert pitch.frequency_ratio == pytest.approx(2.0 ** (1.0 / 12.0), rel=1e-9)
    assert pitch.vocal_safety_tier is VocalShiftTier.OPTIMAL

    speed = tempo_speed_ratio(120.0, 128.0)
    duration = tempo_duration_ratio(120.0, 128.0)
    assert speed == pytest.approx(128.0 / 120.0)
    assert duration == pytest.approx(120.0 / 128.0)
    assert speed * duration == pytest.approx(1.0)


def test_key_candidate_and_analysis_invariants() -> None:
    with pytest.raises(ContractValidationError, match="does not match"):
        KeyCandidate("F#", MusicalMode.MINOR, CamelotKey(8, CamelotRing.A), 0.9)

    primary = KeyCandidate("F#", MusicalMode.MINOR, CamelotKey(11, CamelotRing.A), 0.85)
    with pytest.raises(ContractValidationError, match="runner_up"):
        KeyAnalysis(primary=primary, runner_up=primary)

    with pytest.raises(ContractValidationError, match="confidence"):
        KeyAnalysis(primary=primary, confidence=1.2)

    # Cross-field tuning_frequency_hz vs detuning_cents consistency
    with pytest.raises(ContractValidationError, match="inconsistent"):
        KeyAnalysis(primary=primary, tuning_frequency_hz=432.0)

    rounded_432 = KeyAnalysis(primary=primary, tuning_frequency_hz=432.0, detuning_cents=-31.77)
    assert rounded_432.tuning_frequency_hz == 432.0


# ---------------------------------------------------------------------------
# 5. BeatGrid & PhraseSegment Invariants
# ---------------------------------------------------------------------------


def test_beat_grid_and_phrase_segment_behavior() -> None:
    grid = _make_sample_beat_grid()
    assert len(grid.downbeats) == 2
    assert grid.duration_seconds == pytest.approx(240.0)

    phrase = PhraseSegment(
        label=PhraseLabel.CHORUS,
        start_seconds=15.0,
        end_seconds=45.0,
        start_frame=720_000,
        end_frame=2_160_000,
        start_bar=8,
        end_bar=24,
    )
    assert phrase.duration_seconds == pytest.approx(30.0)
    assert phrase.duration_frames == 1_440_000
    assert phrase.bar_count == 16


def test_beat_grid_and_phrase_error_cases() -> None:
    with pytest.raises(ContractValidationError, match="is_downbeat"):
        BeatMarker(0.0, 0, beat_in_bar=2, bar_index=0, is_downbeat=True)

    with pytest.raises(ContractValidationError, match="strictly increasing"):
        BeatGrid(
            sample_rate_hz=48_000,
            total_frames=480_000,
            nominal_bpm=120.0,
            beats=(
                BeatMarker(0.5, 24_000, 1, 0, True),
                BeatMarker(0.5, 48_000, 2, 0, False),
            ),
        )

    with pytest.raises(ContractValidationError, match="must be < total_frames"):
        BeatGrid(
            sample_rate_hz=48_000,
            total_frames=10_000,
            nominal_bpm=120.0,
            beats=(BeatMarker(1.0, 10_000, 1, 0, True),),
            first_downbeat_frame=0,
        )

    with pytest.raises(ContractValidationError, match="non-decreasing"):
        BeatGrid(
            sample_rate_hz=48_000,
            total_frames=480_000,
            nominal_bpm=120.0,
            beats=(
                BeatMarker(0.0, 0, 1, 1, True),
                BeatMarker(0.5, 24_000, 2, 0, False),
            ),
            first_downbeat_frame=0,
        )

    with pytest.raises(ContractValidationError, match="first_downbeat_frame"):
        BeatGrid(
            sample_rate_hz=48_000,
            total_frames=480_000,
            nominal_bpm=120.0,
            beats=(BeatMarker(0.5, 24_000, 1, 0, True),),
            first_downbeat_frame=0,
        )

    with pytest.raises(ContractValidationError, match="end_seconds"):
        PhraseSegment(PhraseLabel.DROP, 10.0, 10.0, 480_000, 960_000, 4, 8)

    with pytest.raises(ContractValidationError, match="end_frame"):
        PhraseSegment(PhraseLabel.DROP, 10.0, 20.0, 480_000, 480_000, 4, 8)

    with pytest.raises(ContractValidationError, match="end_bar"):
        PhraseSegment(PhraseLabel.DROP, 10.0, 20.0, 480_000, 960_000, 8, 4)


# ---------------------------------------------------------------------------
# 6. 10-Level Power-of-Two RGB MipmapPyramidHeader
# ---------------------------------------------------------------------------


def test_mipmap_pyramid_header_sizing_and_level_selection() -> None:
    four_min_frames = 48_000 * 240  # 11,520,000 frames
    header_f32 = MipmapPyramidHeader.for_audio(
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
        total_frames=four_min_frames,
        dtype=MipmapDType.FLOAT32,
    )
    header_f16 = MipmapPyramidHeader.for_audio(
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
        total_frames=four_min_frames,
        dtype=MipmapDType.FLOAT16,
    )

    assert header_f32.magic == MIPMAP_HEADER_MAGIC
    assert header_f32.summary_channels == MIPMAP_SUMMARY_CHANNELS
    assert len(header_f32.levels) == MIPMAP_DEFAULT_LEVELS
    assert header_f32.levels[0].frames_per_bucket == MIPMAP_DEFAULT_BASE_BUCKET_FRAMES
    assert header_f32.levels[-1].frames_per_bucket == 32_768
    assert header_f32.total_buckets == 359_651
    assert header_f32.total_payload_bytes / (1024 * 1024) == pytest.approx(8.2317, abs=1e-3)
    assert header_f16.total_payload_bytes * 2 == header_f32.total_payload_bytes

    assert header_f32.select_level(16.0).level_index == 0
    assert header_f32.select_level(64.0).level_index == 0
    assert header_f32.select_level(127.9).level_index == 0
    assert header_f32.select_level(128.0).level_index == 1
    assert header_f32.select_level(100_000.0).level_index == 9

    with pytest.raises(ContractValidationError, match="frames_per_pixel"):
        header_f32.select_level(0.0)


def test_mipmap_pyramid_header_rejects_corrupt_layouts() -> None:
    valid = MipmapPyramidHeader.for_audio(
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.DRUMS,
        sample_rate_hz=48_000,
        total_frames=48_000,
        num_levels=2,
    )
    with pytest.raises(ContractValidationError, match="magic"):
        dataclasses.replace(valid, magic="BAD!")

    with pytest.raises(ContractValidationError, match="summary_channels"):
        dataclasses.replace(valid, summary_channels=4)

    with pytest.raises(ContractValidationError, match="Crossover"):
        dataclasses.replace(valid, low_crossover_hz=5_000.0, high_crossover_hz=4_000.0)

    bad_offset_level = dataclasses.replace(
        valid.levels[1], byte_offset=valid.levels[1].byte_offset + 4
    )
    with pytest.raises(ContractValidationError, match="contiguous"):
        dataclasses.replace(valid, levels=(valid.levels[0], bad_offset_level))


# ---------------------------------------------------------------------------
# 7. Non-Destructive .mashup Project Manifest Round-Trip & Integrity
# ---------------------------------------------------------------------------


def test_manifest_json_round_trip_on_disk(tmp_path: Path) -> None:
    manifest = _make_sample_manifest()
    project_file = tmp_path / "club_set.mashup"
    project_file.write_text(manifest.to_json(), encoding="utf-8")

    raw = json.loads(project_file.read_text(encoding="utf-8"))
    assert raw["schema_version"] == SCHEMA_VERSION
    assert raw["license_track"] == LicenseTrack.TRACK_B_PERMISSIVE.value

    reloaded = MashupProjectManifest.from_json(project_file.read_text(encoding="utf-8"))
    assert reloaded == manifest


def test_manifest_referential_integrity_and_serialization_errors() -> None:
    manifest = _make_sample_manifest()

    # Unknown track reference
    orphan_clip = dataclasses.replace(manifest.clips[0], track_id="missing-track")
    with pytest.raises(ContractValidationError, match="unknown track_id"):
        dataclasses.replace(manifest, clips=(orphan_clip,))

    # Clip exceeds source track duration
    oversized_clip = dataclasses.replace(manifest.clips[0], source_out_frame=99_999_999)
    with pytest.raises(ContractValidationError, match="exceeds track duration_frames"):
        dataclasses.replace(manifest, clips=(oversized_clip,))

    # Clip stem cache key hash mismatch with parent track
    vocal_key = manifest.clips[1].stem_cache_key
    assert vocal_key is not None
    mismatched_key = dataclasses.replace(
        vocal_key,
        source_audio_sha256=SAMPLE_SHA_A,
    )
    mismatched_clip = dataclasses.replace(manifest.clips[1], stem_cache_key=mismatched_key)
    with pytest.raises(ContractValidationError, match="does not match track"):
        dataclasses.replace(manifest, clips=(manifest.clips[0], mismatched_clip))

    # Duplicate track_id
    with pytest.raises(ContractValidationError, match="Duplicate track_id"):
        dataclasses.replace(manifest, tracks=(manifest.tracks[0], manifest.tracks[0]))

    # Cross-field Nyquist validation for 44.1 kHz project with tonality_limit_hz > 22.05 kHz
    track_44k = SourceTrackRef(
        track_id="track-44k",
        audio_sha256=SAMPLE_SHA_A,
        original_filename="track_44k.wav",
        duration_frames=44_100 * 60,
        sample_rate_hz=44_100,
    )
    clip_high_tonality = StemClip(
        clip_id="clip-high-tonality",
        track_id="track-44k",
        stem_kind=StemKind.FULL_MIX,
        source_out_frame=44_100 * 60,
        pitch_shift=PitchShiftSpec(tonality_limit_hz=24_000.0),
    )
    with pytest.raises(ContractValidationError, match="Nyquist"):
        MashupProjectManifest(
            project_id="proj-44k",
            title="Nyquist Guard",
            sample_rate_hz=44_100,
            tracks=(track_44k,),
            clips=(clip_high_tonality,),
        )

    # Overlapping phrase timestamps rejected even if frames are contiguous
    with pytest.raises(ContractValidationError, match="start_seconds"):
        SourceTrackRef(
            track_id="track-bad-phrases",
            audio_sha256=SAMPLE_SHA_A,
            original_filename="phrases.wav",
            duration_frames=48_000 * 30,
            sample_rate_hz=48_000,
            phrases=(
                PhraseSegment(PhraseLabel.INTRO, 0.0, 10.0, 0, 480_000, 0, 4),
                PhraseSegment(PhraseLabel.VERSE, 9.5, 20.0, 480_000, 960_000, 4, 8),
            ),
        )

    # Malformed JSON chains cause into ManifestSerializationError
    with pytest.raises(ManifestSerializationError) as exc_info:
        MashupProjectManifest.from_json("{invalid json")
    assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)

    with pytest.raises(ManifestSerializationError, match="object"):
        MashupProjectManifest.from_json("[]")

    with pytest.raises(ManifestSerializationError) as missing_exc:
        MashupProjectManifest.from_dict({"project_id": "only-id"})
    assert isinstance(missing_exc.value.__cause__, KeyError)

    # NaN rejected in float validation
    with pytest.raises(ContractValidationError, match="finite"):
        TempoAutomationPoint(position_beats=0.0, bpm=math.nan)


# ---------------------------------------------------------------------------
# 8. Frozen Subsystem Protocols, Concrete Store, App Stub, and Runtime Deps
# ---------------------------------------------------------------------------


class _DiskManifestStore:
    def load(self, path: Path) -> MashupProjectManifest:
        return MashupProjectManifest.from_json(path.read_text(encoding="utf-8"))

    def save(self, manifest: MashupProjectManifest, path: Path) -> None:
        path.write_text(manifest.to_json(), encoding="utf-8")


class _StubStemCacheStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def contains(self, key: StemCacheKey) -> bool:
        return self.resolve_path(key).exists()

    def resolve_path(self, key: StemCacheKey) -> Path:
        return self._root / key.relative_cache_path()

    def put_stem(self, key: StemCacheKey, audio: NDArray[np.float32]) -> Path:
        target = self.resolve_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        audio.astype(np.float32, copy=False).tofile(target)
        return target

    def open_memmap(self, key: StemCacheKey) -> NDArray[np.float32]:
        arr: NDArray[np.float32] = np.memmap(self.resolve_path(key), dtype=np.float32, mode="r")
        return arr


class _StubPipelineAdapters:
    def analyze_beats(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        preset: BpmRangePreset = BpmRangePreset.BPM_70_140,
    ) -> BeatGrid:
        return BeatGrid(
            sample_rate_hz=sample_rate_hz,
            total_frames=max(1, int(audio.shape[0])),
            nominal_bpm=128.0,
            beats=(),
            range_preset=preset,
        )

    def segment_phrases(
        self,
        stem_paths: Mapping[StemKind, Path],
        beat_grid: BeatGrid,
    ) -> tuple[PhraseSegment, ...]:
        del stem_paths, beat_grid
        return ()

    def analyze_key(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        profile: KeyProfile = KeyProfile.EDMA,
    ) -> KeyAnalysis:
        del audio, sample_rate_hz
        return KeyAnalysis(
            primary=KeyCandidate("A", MusicalMode.MINOR, CamelotKey(8, CamelotRing.A), 1.0),
            profile=profile,
        )

    def process_offline(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        time_map: Sequence[WarpAnchor],
        pitch_shift: PitchShiftSpec,
    ) -> NDArray[np.float32]:
        del sample_rate_hz, time_map, pitch_shift
        return audio

    def build_pyramid(
        self,
        audio: NDArray[np.float32],
        *,
        source_digest: str,
        stem_kind: StemKind,
        sample_rate_hz: int,
        dtype: MipmapDType = MipmapDType.FLOAT32,
    ) -> tuple[MipmapPyramidHeader, bytes]:
        header = MipmapPyramidHeader.for_audio(
            source_digest=source_digest,
            stem_kind=stem_kind,
            sample_rate_hz=sample_rate_hz,
            total_frames=max(1, int(audio.shape[0])),
            dtype=dtype,
        )
        return header, bytes(header.total_payload_bytes)

    def separate(
        self,
        source_path: Path,
        source_audio_sha256: str,
        params: StemSeparationParams,
        stems: Sequence[StemKind],
    ) -> Mapping[StemKind, StemCacheKey]:
        del source_path
        return {
            kind: StemCacheKey(
                source_audio_sha256=source_audio_sha256,
                stem_kind=kind,
                params=params,
            )
            for kind in stems
        }


def test_runtime_checkable_protocols_and_memmap_round_trip(tmp_path: Path) -> None:
    manifest_store = _DiskManifestStore()
    assert isinstance(manifest_store, ProjectManifestStore)
    manifest = _make_sample_manifest()
    dest = tmp_path / "roundtrip.mashup"
    manifest_store.save(manifest, dest)
    assert manifest_store.load(dest) == manifest

    cache_store = _StubStemCacheStore(tmp_path / "cache")
    assert isinstance(cache_store, StemCacheStore)
    key = StemCacheKey(SAMPLE_SHA_A, StemKind.VOCALS, StemSeparationParams("m", MODEL_SHA))
    samples = np.array([0.0, 0.25, -0.5, 0.75], dtype=np.float32)
    assert not cache_store.contains(key)
    cache_store.put_stem(key, samples)
    assert cache_store.contains(key)
    mapped = cache_store.open_memmap(key)
    assert np.allclose(mapped, samples)

    adapters = _StubPipelineAdapters()
    assert isinstance(adapters, BeatTracker)
    assert isinstance(adapters, PhraseSegmenter)
    assert isinstance(adapters, KeyDetector)
    assert isinstance(adapters, TimePitchStretcher)
    assert isinstance(adapters, MipmapBuilder)
    assert isinstance(adapters, StemSeparator)


def test_app_stub_and_core_runtime_libraries(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    exit_code = app_main([])
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Mashup Studio" in stdout
    assert LicenseTrack.TRACK_B_PERMISSIVE.value in stdout

    # Verify libsndfile/soundfile + numpy + scipy integration on disk
    wav_path = tmp_path / "tone.wav"
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(4800) / 48_000.0)).astype(np.float32)
    soundfile.write(wav_path, tone, 48_000, subtype="FLOAT")
    loaded, sr = soundfile.read(wav_path, dtype="float32")
    assert sr == 48_000
    assert loaded.shape == (4800,)
    assert np.allclose(loaded, tone, atol=1e-6)
    assert hasattr(scipy, "__version__")
