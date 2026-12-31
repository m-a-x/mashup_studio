"""Behavioral unit tests for Mashup Studio frozen contracts and app stub."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyloudnorm
import pyrekordbox
import pytest
import scipy
import soundfile

from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.app import main as app_main
from mashup_studio.contracts import (
    DEFAULT_CLUB_DJ_TARGET_LUFS,
    DEFAULT_CONCERT_PITCH_HZ,
    DEFAULT_EXPORT_TARGET_LUFS,
    DEFAULT_MIXING_REFERENCE_LUFS,
    DEFAULT_NI_STEM_SPECS,
    DEFAULT_TRUE_PEAK_CEILING_DBTP,
    LUFS_GATE_FLOOR,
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
    ExportAudioFormat,
    ExportMetadata,
    ExportRequest,
    GainEnvelopePoint,
    Id3Version,
    IsolatorEnvelopePoint,
    IsolatorSettings,
    KeyAnalysis,
    KeyCandidate,
    KeyDetector,
    KeyProfile,
    KeyTagNotation,
    LicenseComplianceError,
    LicenseTrack,
    LoudnessMasterer,
    LoudnessMeasurement,
    ManifestSerializationError,
    MashupProjectManifest,
    MasteringConfig,
    MasteringPreset,
    MasteringReport,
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
    StemContainerMuxer,
    StemKind,
    StemMuxCodec,
    StemMuxRequest,
    StemSeparationParams,
    StemSeparator,
    StemTrackSpec,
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
        lambda _tmp_path: LoudnessMeasurement(-14.0, 5.2, -1.2, -1.0),
        lambda _tmp_path: MasteringConfig(),
        lambda _tmp_path: MasteringReport(
            input_measurement=LoudnessMeasurement(-18.0, 6.0, -3.0, -2.5),
            output_measurement=LoudnessMeasurement(-14.0, 5.8, -1.1, -1.0),
            applied_linear_gain_db=4.0,
            max_limiter_reduction_db=0.8,
        ),
        lambda _tmp_path: StemTrackSpec("Drums", "#fd4a4a"),
        lambda tmp_path: StemMuxRequest(output_path=tmp_path / "mix.stem.mp4"),
        lambda _tmp_path: ExportMetadata(title="Club Edit"),
        lambda tmp_path: ExportRequest(
            output_path=tmp_path / "mix.wav",
            audio_format=ExportAudioFormat.WAV_24,
            metadata=ExportMetadata(title="Club Edit"),
        ),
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


# ---------------------------------------------------------------------------
# 9. Phase 6 Mastering, Stem Container, Export Contracts & Runtime Dependencies
# ---------------------------------------------------------------------------


def test_phase6_constants_enums_and_default_ni_stem_specs() -> None:
    assert DEFAULT_EXPORT_TARGET_LUFS == -14.0
    assert DEFAULT_CLUB_DJ_TARGET_LUFS == -11.0
    assert DEFAULT_TRUE_PEAK_CEILING_DBTP == -1.0
    assert LUFS_GATE_FLOOR == -70.0

    assert MasteringPreset.STREAMING_14_LUFS.value == "streaming_-14"
    assert MasteringPreset.STREAMING_14_LUFS.target_lufs == -14.0
    assert MasteringPreset.CLUB_DJ_11_LUFS.value == "club_-11"
    assert MasteringPreset.CLUB_DJ_11_LUFS.target_lufs == -11.0
    assert MasteringPreset.LOUD_CLUB_9_LUFS.value == "club_-9"
    assert MasteringPreset.LOUD_CLUB_9_LUFS.target_lufs == -9.0
    assert MasteringPreset.CUSTOM.value == "custom"
    assert MasteringPreset.CUSTOM.target_lufs is None

    assert ExportAudioFormat.WAV_24.value == "wav_24"
    assert ExportAudioFormat.FLAC_24.value == "flac_24"
    assert ExportAudioFormat.MP3_320_CBR.value == "mp3_320_cbr"
    assert ExportAudioFormat.STEM_MP4.value == "stem_mp4"
    assert ExportAudioFormat.STEM_M4A.value == "stem_m4a"

    assert StemMuxCodec.ALAC.value == "alac"
    assert StemMuxCodec.AAC.value == "aac"

    assert Id3Version.ID3V2_3.value == "2.3"
    assert Id3Version.ID3V2_4.value == "2.4"

    assert KeyTagNotation.CAMELOT.value == "camelot"
    assert KeyTagNotation.STANDARD.value == "standard"
    assert KeyTagNotation.OPEN_KEY.value == "open_key"

    assert [(spec.name, spec.color_hex) for spec in DEFAULT_NI_STEM_SPECS] == [
        ("Drums", "#fd4a4a"),
        ("Bass", "#ffff00"),
        ("Melody", "#00e8e8"),
        ("Vocals", "#ad65ff"),
    ]


def test_loudness_measurement_validation_and_gate_floor_edges() -> None:
    normal = LoudnessMeasurement(
        integrated_lufs=-14.2,
        loudness_range_lu=5.4,
        sample_peak_dbfs=-1.1,
        true_peak_dbtp=-0.95,
    )
    assert normal.is_below_gate_floor is False

    silence = LoudnessMeasurement(
        integrated_lufs=-math.inf,
        loudness_range_lu=0.0,
        sample_peak_dbfs=-math.inf,
        true_peak_dbtp=-math.inf,
        is_below_gate_floor=True,
    )
    assert silence.integrated_lufs == -math.inf

    at_gate_floor = LoudnessMeasurement(
        integrated_lufs=-70.0,
        loudness_range_lu=0.0,
        sample_peak_dbfs=-68.0,
        true_peak_dbtp=-67.5,
        is_below_gate_floor=True,
    )
    assert at_gate_floor.integrated_lufs == LUFS_GATE_FLOOR

    custom_gate_floor = LoudnessMeasurement(
        integrated_lufs=-62.0,
        loudness_range_lu=1.2,
        sample_peak_dbfs=-42.0,
        true_peak_dbtp=-41.8,
        is_below_gate_floor=True,
    )
    assert custom_gate_floor.is_below_gate_floor is True

    hot_signal = LoudnessMeasurement(
        integrated_lufs=48.0,
        loudness_range_lu=2.0,
        sample_peak_dbfs=48.0,
        true_peak_dbtp=48.0,
    )
    assert hot_signal.integrated_lufs == 48.0
    assert hot_signal.true_peak_dbtp == 48.0

    # -inf integrated_lufs requires is_below_gate_floor=True
    with pytest.raises(ContractValidationError, match="is_below_gate_floor"):
        LoudnessMeasurement(-math.inf, 0.0, -math.inf, -math.inf, is_below_gate_floor=False)

    # Finite integrated_lufs <= -70.0 requires is_below_gate_floor=True
    with pytest.raises(ContractValidationError, match="is_below_gate_floor"):
        LoudnessMeasurement(-70.0, 0.0, -68.0, -68.0, is_below_gate_floor=False)

    # Out-of-range, NaN, or +inf integrated_lufs rejected
    for bad_lufs, below in (
        (-70.1, False),
        (-70.1, True),
        (48.1, False),
        (math.inf, True),
        (math.nan, True),
    ):
        with pytest.raises(ContractValidationError, match="integrated_lufs"):
            LoudnessMeasurement(bad_lufs, 0.0, -1.0, -1.0, is_below_gate_floor=below)

    # Invalid loudness_range_lu rejected
    for bad_lra in (-0.1, math.nan, math.inf, -math.inf):
        with pytest.raises(ContractValidationError, match="loudness_range_lu"):
            LoudnessMeasurement(-14.0, bad_lra, -1.0, -1.0)

    # Invalid sample_peak_dbfs / true_peak_dbtp rejected (NaN, +inf, > 48.0)
    for bad_peak in (math.nan, math.inf, 48.1):
        with pytest.raises(ContractValidationError, match="sample_peak_dbfs"):
            LoudnessMeasurement(-14.0, 4.0, bad_peak, -1.0)
        with pytest.raises(ContractValidationError, match="true_peak_dbtp"):
            LoudnessMeasurement(-14.0, 4.0, -1.0, bad_peak)


def test_mastering_config_and_report_validation() -> None:
    cfg = MasteringConfig()
    assert cfg.target_lufs == DEFAULT_EXPORT_TARGET_LUFS
    assert cfg.true_peak_ceiling_dbtp == DEFAULT_TRUE_PEAK_CEILING_DBTP
    assert cfg.lookahead_ms == 5.0
    assert cfg.release_ms == 80.0
    assert cfg.oversample_factor == 4
    assert cfg.gate_floor_lufs == LUFS_GATE_FLOOR
    assert cfg.preset is MasteringPreset.STREAMING_14_LUFS

    for factor in (1, 2, 4, 8):
        valid = MasteringConfig(
            target_lufs=-3.0 if factor == 1 else -30.0,
            true_peak_ceiling_dbtp=0.0 if factor == 1 else -6.0,
            lookahead_ms=0.5 if factor == 1 else 50.0,
            release_ms=5.0 if factor == 1 else 2000.0,
            oversample_factor=factor,
            gate_floor_lufs=-40.0 if factor == 1 else LUFS_GATE_FLOOR,
            preset=MasteringPreset.CUSTOM,
        )
        assert valid.oversample_factor == factor

    invalid_configs: tuple[tuple[Callable[[], MasteringConfig], str], ...] = (
        (lambda: MasteringConfig(target_lufs=-30.1), "target_lufs"),
        (lambda: MasteringConfig(target_lufs=-2.9), "target_lufs"),
        (lambda: MasteringConfig(true_peak_ceiling_dbtp=-6.1), "true_peak_ceiling_dbtp"),
        (lambda: MasteringConfig(true_peak_ceiling_dbtp=0.1), "true_peak_ceiling_dbtp"),
        (lambda: MasteringConfig(lookahead_ms=0.4), "lookahead_ms"),
        (lambda: MasteringConfig(lookahead_ms=50.1), "lookahead_ms"),
        (lambda: MasteringConfig(release_ms=4.9), "release_ms"),
        (lambda: MasteringConfig(release_ms=2000.1), "release_ms"),
        (lambda: MasteringConfig(oversample_factor=3), "oversample_factor"),
        (lambda: MasteringConfig(oversample_factor=16), "oversample_factor"),
        (lambda: MasteringConfig(oversample_factor=True), "oversample_factor"),
        (lambda: MasteringConfig(gate_floor_lufs=-70.1), "gate_floor_lufs"),
        (lambda: MasteringConfig(gate_floor_lufs=-39.9), "gate_floor_lufs"),
    )
    for factory, match in invalid_configs:
        with pytest.raises(ContractValidationError, match=match):
            factory()

    inp = LoudnessMeasurement(-18.5, 6.2, -2.5, -2.2)
    out = LoudnessMeasurement(-14.0, 5.9, -1.1, -1.0)
    report = MasteringReport(
        input_measurement=inp,
        output_measurement=out,
        applied_linear_gain_db=4.5,
        max_limiter_reduction_db=1.2,
        gate_floor_bypassed=False,
    )
    assert report.applied_linear_gain_db == 4.5
    assert report.max_limiter_reduction_db == 1.2

    for bad_gain in (math.nan, math.inf, -math.inf):
        with pytest.raises(ContractValidationError, match="applied_linear_gain_db"):
            MasteringReport(inp, out, bad_gain, 0.0)

    for bad_gr in (-0.01, math.nan, math.inf):
        with pytest.raises(ContractValidationError, match="max_limiter_reduction_db"):
            MasteringReport(inp, out, 0.0, bad_gr)


def test_stem_track_spec_and_stem_mux_request_validation(tmp_path: Path) -> None:
    with pytest.raises(ContractValidationError, match="name"):
        StemTrackSpec("   ", "#fd4a4a")
    for bad_color in ("fd4a4a", "#FFF", "#GGGGGG", "#1234567"):
        with pytest.raises(ContractValidationError, match="color_hex"):
            StemTrackSpec("Drums", bad_color)

    for filename in ("mashup.stem.mp4", "mashup.stem.m4a", "MASHUP.STEM.MP4", "Mix.Stem.M4A"):
        req = StemMuxRequest(
            output_path=tmp_path / filename,
            sample_rate_hz=44_100,
            codec=StemMuxCodec.AAC,
            aac_bitrate_kbps=320,
            title="Midnight Set",
            artist="DJ Test",
            bpm=128.0,
            key_text="8A",
        )
        assert req.output_path.name == filename

    for bad_path in (
        tmp_path / "mashup.mp4",
        tmp_path / "mashup.m4a",
        tmp_path / "mashup.stem.wav",
        tmp_path / ".stem.mp4",
        Path(""),
        Path("."),
    ):
        with pytest.raises(ContractValidationError, match="output_path"):
            StemMuxRequest(output_path=bad_path)

    with pytest.raises(ContractValidationError, match="sample_rate_hz"):
        StemMuxRequest(output_path=tmp_path / "ok.stem.mp4", sample_rate_hz=96_000)

    for bad_bitrate in (64, 95, 513, True):
        with pytest.raises(ContractValidationError, match="aac_bitrate_kbps"):
            StemMuxRequest(output_path=tmp_path / "ok.stem.mp4", aac_bitrate_kbps=bad_bitrate)

    with pytest.raises(ContractValidationError, match="stem_specs"):
        StemMuxRequest(
            output_path=tmp_path / "ok.stem.mp4",
            stem_specs=DEFAULT_NI_STEM_SPECS[:3],
        )

    with pytest.raises(ContractValidationError, match="stem_specs"):
        StemMuxRequest(
            output_path=tmp_path / "ok.stem.mp4",
            stem_specs=(*DEFAULT_NI_STEM_SPECS, StemTrackSpec("Extra", "#112233")),
        )

    for bad_bpm in (19.9, 400.1, math.nan):
        with pytest.raises(ContractValidationError, match="bpm"):
            StemMuxRequest(output_path=tmp_path / "ok.stem.mp4", bpm=bad_bpm)


def test_export_metadata_formatted_key_all_notations_and_validation() -> None:
    no_key = ExportMetadata(title="Untitled Edit")
    assert no_key.formatted_key() is None
    assert no_key.key_notation is KeyTagNotation.CAMELOT
    assert no_key.id3_version is Id3Version.ID3V2_3

    spot_checks = (
        ("8A", "8A", "1m", "Am"),
        ("11A", "11A", "4m", "F#m"),
        ("1A", "1A", "6m", "Abm"),
        ("8B", "8B", "1d", "C"),
        ("2B", "2B", "7d", "F#"),
        ("12A", "12A", "5m", "Dbm"),
    )
    for code, exp_camelot, exp_open, exp_std in spot_checks:
        ckey = CamelotKey.parse(code)
        meta_cam = ExportMetadata(
            title="Track", camelot_key=ckey, key_notation=KeyTagNotation.CAMELOT
        )
        meta_open = ExportMetadata(
            title="Track", camelot_key=ckey, key_notation=KeyTagNotation.OPEN_KEY
        )
        meta_std = ExportMetadata(
            title="Track", camelot_key=ckey, key_notation=KeyTagNotation.STANDARD
        )
        assert meta_cam.formatted_key() == exp_camelot
        assert meta_open.formatted_key() == exp_open
        assert meta_std.formatted_key() == exp_std

    # Exhaustively verify all 24 Camelot keys satisfy ID3v2.3 TKEY <= 3-char budget
    for number in range(1, 13):
        for ring in (CamelotRing.A, CamelotRing.B):
            ckey = CamelotKey(number, ring)
            for notation in KeyTagNotation:
                formatted = ExportMetadata(
                    title="Key Check",
                    camelot_key=ckey,
                    key_notation=notation,
                ).formatted_key()
                assert formatted is not None
                assert 1 <= len(formatted) <= 3

    with pytest.raises(ContractValidationError, match="title"):
        ExportMetadata(title="  ")

    for bad_bpm in (10.0, 500.0, math.inf):
        with pytest.raises(ContractValidationError, match="bpm"):
            ExportMetadata(title="Track", bpm=bad_bpm)


def test_export_request_validation(tmp_path: Path) -> None:
    meta = ExportMetadata(
        title="Festival Mashup",
        artist="Mashup Studio",
        bpm=128.0,
        camelot_key=CamelotKey(8, CamelotRing.A),
    )

    wav_req = ExportRequest(
        output_path=tmp_path / "master.wav",
        audio_format=ExportAudioFormat.WAV_24,
        metadata=meta,
    )
    assert wav_req.mastering == MasteringConfig()
    assert wav_req.stem_codec is StemMuxCodec.ALAC
    assert wav_req.export_rekordbox_xml is False
    assert wav_req.rekordbox_xml_path is None

    mp3_req = ExportRequest(
        output_path=tmp_path / "club.mp3",
        audio_format=ExportAudioFormat.MP3_320_CBR,
        metadata=meta,
        mastering=None,
        export_rekordbox_xml=True,
        rekordbox_xml_path=tmp_path / "rekordbox.xml",
    )
    assert mp3_req.mastering is None
    assert mp3_req.rekordbox_xml_path == tmp_path / "rekordbox.xml"

    stem_mp4_req = ExportRequest(
        output_path=tmp_path / "CLUB.STEM.MP4",
        audio_format=ExportAudioFormat.STEM_MP4,
        metadata=meta,
    )
    assert stem_mp4_req.audio_format is ExportAudioFormat.STEM_MP4

    stem_m4a_req = ExportRequest(
        output_path=tmp_path / "club.stem.m4a",
        audio_format=ExportAudioFormat.STEM_M4A,
        metadata=meta,
        stem_codec=StemMuxCodec.AAC,
        aac_bitrate_kbps=256,
    )
    assert stem_m4a_req.audio_format is ExportAudioFormat.STEM_M4A

    for bad_out in (Path(""), Path("."), Path("   ")):
        with pytest.raises(ContractValidationError, match="output_path"):
            ExportRequest(
                output_path=bad_out,
                audio_format=ExportAudioFormat.FLAC_24,
                metadata=meta,
            )

    with pytest.raises(ContractValidationError, match=r"\.stem\.mp4"):
        ExportRequest(
            output_path=tmp_path / "wrong.mp4",
            audio_format=ExportAudioFormat.STEM_MP4,
            metadata=meta,
        )

    with pytest.raises(ContractValidationError, match=r"\.stem\.mp4"):
        ExportRequest(
            output_path=tmp_path / "wrong.stem.m4a",
            audio_format=ExportAudioFormat.STEM_MP4,
            metadata=meta,
        )

    with pytest.raises(ContractValidationError, match=r"\.stem\.m4a"):
        ExportRequest(
            output_path=tmp_path / "wrong.m4a",
            audio_format=ExportAudioFormat.STEM_M4A,
            metadata=meta,
        )

    with pytest.raises(ContractValidationError, match=r"\.stem\.m4a"):
        ExportRequest(
            output_path=tmp_path / "wrong.stem.mp4",
            audio_format=ExportAudioFormat.STEM_M4A,
            metadata=meta,
        )

    with pytest.raises(ContractValidationError, match="sample_rate_hz"):
        ExportRequest(
            output_path=tmp_path / "master.flac",
            audio_format=ExportAudioFormat.FLAC_24,
            metadata=meta,
            sample_rate_hz=96_000,
        )

    with pytest.raises(ContractValidationError, match="aac_bitrate_kbps"):
        ExportRequest(
            output_path=tmp_path / "master.stem.m4a",
            audio_format=ExportAudioFormat.STEM_M4A,
            metadata=meta,
            aac_bitrate_kbps=64,
        )

    for bad_xml in (Path(""), Path("."), Path("   ")):
        with pytest.raises(ContractValidationError, match="rekordbox_xml_path"):
            ExportRequest(
                output_path=tmp_path / "master.wav",
                audio_format=ExportAudioFormat.WAV_24,
                metadata=meta,
                export_rekordbox_xml=True,
                rekordbox_xml_path=bad_xml,
            )


class _StubLoudnessMasterer:
    def measure_loudness(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
    ) -> LoudnessMeasurement:
        del audio, sample_rate_hz
        return LoudnessMeasurement(-14.0, 4.5, -1.2, -1.0)

    def match_import_gain(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        target_lufs: float = DEFAULT_MIXING_REFERENCE_LUFS,
    ) -> tuple[NDArray[np.float32], float, LoudnessMeasurement]:
        measurement = self.measure_loudness(audio, sample_rate_hz)
        gain_db = target_lufs - measurement.integrated_lufs
        return audio, gain_db, measurement

    def master_two_pass(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        config: MasteringConfig | None = None,
    ) -> tuple[NDArray[np.float32], MasteringReport]:
        del config
        inp = self.measure_loudness(audio, sample_rate_hz)
        report = MasteringReport(
            input_measurement=inp,
            output_measurement=inp,
            applied_linear_gain_db=0.0,
            max_limiter_reduction_db=0.0,
        )
        return audio, report


class _StubStemContainerMuxer:
    def mux_stems(
        self,
        *,
        master: NDArray[np.float32],
        drums: NDArray[np.float32],
        bass: NDArray[np.float32],
        other: NDArray[np.float32],
        vocals: NDArray[np.float32],
        request: StemMuxRequest,
    ) -> Path:
        del master, drums, bass, other, vocals
        return request.output_path


def test_phase6_protocols_and_runtime_dependencies(tmp_path: Path) -> None:
    masterer = _StubLoudnessMasterer()
    muxer = _StubStemContainerMuxer()
    assert isinstance(masterer, LoudnessMasterer)
    assert isinstance(muxer, StemContainerMuxer)

    audio = np.zeros((48_000, 2), dtype=np.float32)
    matched, gain_db, meas = masterer.match_import_gain(audio, 48_000)
    assert matched.shape == audio.shape
    assert gain_db == pytest.approx(-2.0)
    assert meas.integrated_lufs == -14.0

    mastered, report = masterer.master_two_pass(audio, 48_000, config=MasteringConfig())
    assert mastered.shape == audio.shape
    assert report.max_limiter_reduction_db == 0.0

    mux_req = StemMuxRequest(output_path=tmp_path / "out.stem.mp4")
    mux_out = muxer.mux_stems(
        master=audio,
        drums=audio,
        bass=audio,
        other=audio,
        vocals=audio,
        request=mux_req,
    )
    assert mux_out == mux_req.output_path

    # Verify Phase 6 Track-B dependencies (pyloudnorm + pyrekordbox) import & execute cleanly
    t = np.arange(48_000, dtype=np.float64) / 48_000.0
    sine = (0.25 * np.sin(2.0 * np.pi * 1_000.0 * t)).astype(np.float64)
    stereo = np.column_stack([sine, sine])
    meter = pyloudnorm.Meter(48_000)
    lufs = float(meter.integrated_loudness(stereo))
    assert -20.0 < lufs < -5.0
    assert hasattr(pyrekordbox, "RekordboxXml")


def test_source_track_ref_source_path_lufs_bounds_and_schema_version_validation() -> None:
    # P0-3 & P2-4: source_path, loud positive LUFS (+48 max), and -inf silence round-trip safely
    sha_loud = "a" * 64
    sha_silent = "b" * 64
    loud_track = SourceTrackRef(
        track_id="trk-loud",
        audio_sha256=sha_loud,
        original_filename="loud_edm.wav",
        duration_frames=48_000,
        sample_rate_hz=48_000,
        channels=2,
        integrated_lufs=3.5,
        source_path="/music/loud_edm.wav",
    )
    silent_track = SourceTrackRef(
        track_id="trk-silent",
        audio_sha256=sha_silent,
        original_filename="silence.wav",
        duration_frames=48_000,
        sample_rate_hz=48_000,
        channels=2,
        integrated_lufs=-math.inf,
        source_path=None,
    )
    manifest = MashupProjectManifest(
        project_id="proj-audit-reg",
        title="Audit Regression",
        tracks=(loud_track, silent_track),
    )

    raw_json = manifest.to_json()
    # Must be strict RFC 8259 JSON (no bare -Infinity literal)
    assert "-Infinity" not in raw_json
    restored = MashupProjectManifest.from_json(raw_json)
    assert restored.tracks[0].source_path == "/music/loud_edm.wav"
    assert restored.tracks[0].integrated_lufs == pytest.approx(3.5)
    assert restored.tracks[1].source_path is None
    assert math.isinf(restored.tracks[1].integrated_lufs)
    assert restored.tracks[1].integrated_lufs < 0.0

    # Backwards-compatible v1 JSON without `source_path` key loads cleanly
    payload = manifest.to_dict()
    tracks_payload = payload["tracks"]
    assert isinstance(tracks_payload, list)
    for trk_d in tracks_payload:
        assert isinstance(trk_d, dict)
        trk_d.pop("source_path", None)
    v1_restored = MashupProjectManifest.from_dict(payload)
    assert v1_restored.tracks[0].source_path is None

    # Bounds validation on integrated_lufs
    with pytest.raises(ContractValidationError):
        SourceTrackRef(
            track_id="trk-too-loud",
            audio_sha256=sha_loud,
            original_filename="x.wav",
            duration_frames=48_000,
            integrated_lufs=49.0,
        )
    with pytest.raises(ContractValidationError):
        SourceTrackRef(
            track_id="trk-pos-inf",
            audio_sha256=sha_loud,
            original_filename="x.wav",
            duration_frames=48_000,
            integrated_lufs=math.inf,
        )
    with pytest.raises(ContractValidationError):
        SourceTrackRef(
            track_id="trk-nan",
            audio_sha256=sha_loud,
            original_filename="x.wav",
            duration_frames=48_000,
            integrated_lufs=math.nan,
        )

    # P2-4: schema_version validation accepts 1.x.y and rejects major != 1 or malformed strings
    payload_minor = manifest.to_dict()
    payload_minor["schema_version"] = "1.2.0"
    assert MashupProjectManifest.from_dict(payload_minor).schema_version == "1.2.0"

    for bad_ver in ("2.0.0", "0.9.0", "v1.0.0", "bad", "1.0", " 1.0.0 "):
        bad_payload = manifest.to_dict()
        bad_payload["schema_version"] = bad_ver
        with pytest.raises((ContractValidationError, ManifestSerializationError)):
            MashupProjectManifest.from_dict(bad_payload)


def test_goal2_slice_a_contract_and_app_hardening(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Regression tests for Slice A contract validations and Windows stdio-less app launch."""
    import sys
    from typing import Any

    from mashup_studio.app import ensure_stdio_streams, find_bundled_executable

    # H3: Path traversal in ModelCheckpointRef.filename and raw str in weights_tier
    for bad_filename in (
        "../../evil.onnx",
        "/tmp/evil.onnx",
        r"sub\evil.onnx",
        "C:evil.onnx",
        "..",
        ".",
        " leading.onnx",
        "null\x00.onnx",
    ):
        with pytest.raises(ContractValidationError, match="filename"):
            ModelCheckpointRef(
                model_id="safe-model",
                filename=bad_filename,
                sha256=MODEL_SHA,
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
            )

    bad_tier: Any = "non_commercial_excluded"
    with pytest.raises(ContractValidationError, match="weights_tier"):
        ModelCheckpointRef(
            model_id="bad-tier",
            filename="model.onnx",
            sha256=MODEL_SHA,
            code_license="MIT",
            weights_tier=bad_tier,
        )

    # M2: bool fields reject int; extra_options rejects 2-char strings; StemClip bounds time_map
    int_bool: Any = 1
    with pytest.raises(ContractValidationError, match="is_downbeat"):
        BeatMarker(0.0, 0, 1, 0, is_downbeat=int_bool)
    with pytest.raises(ContractValidationError, match="pinned"):
        WarpAnchor(0, 0, pinned=int_bool)
    with pytest.raises(ContractValidationError, match="muted"):
        StemClip("c1", "t1", StemKind.VOCALS, 48_000, muted=int_bool)
    with pytest.raises(ContractValidationError, match="mono_club_check"):
        MashupProjectManifest("p1", "Title", mono_club_check=int_bool)

    bad_extra: Any = ("ab",)
    with pytest.raises(ContractValidationError, match="extra_options"):
        StemSeparationParams(model_id="m", model_sha256=MODEL_SHA, extra_options=bad_extra)

    with pytest.raises(ContractValidationError, match="exceeds clip source span"):
        StemClip(
            clip_id="c-oob",
            track_id="t1",
            stem_kind=StemKind.VOCALS,
            source_in_frame=10_000,
            source_out_frame=20_000,
            time_map=(WarpAnchor(0, 0), WarpAnchor(15_000, 15_000)),
        )

    # M2: strict RFC 8259 JSON rejects bare -Infinity / NaN / Infinity tokens
    valid_json = _make_sample_manifest().to_json()
    for bad_const in ("NaN", "Infinity", "-Infinity"):
        poisoned = valid_json.replace('"master_bpm": 128.0', f'"master_bpm": {bad_const}')
        with pytest.raises(ManifestSerializationError, match="RFC-8259"):
            MashupProjectManifest.from_json(poisoned)

    # C2: Packaged Windows GUI builds launch with sys.stdout=None & sys.stderr=None
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    ensure_stdio_streams()
    assert sys.stdout is not None
    assert sys.stderr is not None
    assert app_main(["--paths"]) == 0

    # M3: find_bundled_executable rejects traversal / separators
    for bad_bin in ("", ".", "..", "../ffmpeg", r"..\ffmpeg", "bin/ffmpeg", "C:ffmpeg"):
        assert find_bundled_executable(bad_bin) is None

    # L4: --project with invalid JSON exits 2 cleanly without uncaught exception
    corrupt_proj = tmp_path / "corrupt.mashup"
    corrupt_proj.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setenv("QT_QPA_PLATFORM", "")
    assert app_main(["--project", str(corrupt_proj), "--headless-check"]) == 2

    # Pass-2 #11: sequence element type checks prevent cross-type point crashes in to_dict()
    wrong_tempo: Any = (GainEnvelopePoint(0.0, -3.0),)
    with pytest.raises(ContractValidationError, match="TempoAutomationPoint"):
        MashupProjectManifest("p-bad-tempo", "Bad", tempo_automation=wrong_tempo)

    wrong_iso_env: Any = (GainEnvelopePoint(0.0, 0.0),)
    with pytest.raises(ContractValidationError, match="IsolatorEnvelopePoint"):
        StemClip("c-bad-env", "t1", StemKind.OTHER, 48_000, isolator_envelope=wrong_iso_env)

    wrong_beats: Any = (123,)
    with pytest.raises(ContractValidationError, match="BeatMarker"):
        BeatGrid(48_000, 48_000, 128.0, beats=wrong_beats)

    wrong_tmap: Any = ("bad",)
    with pytest.raises(ContractValidationError, match="WarpAnchor"):
        StemClip("c-bad-map", "t1", StemKind.OTHER, 48_000, time_map=wrong_tmap)

    wrong_dtype: Any = "float32"
    with pytest.raises(ContractValidationError, match="MipmapDType"):
        MipmapPyramidHeader.for_audio(
            source_digest=SAMPLE_SHA_A,
            stem_kind=StemKind.FULL_MIX,
            sample_rate_hz=48_000,
            total_frames=48_000,
            dtype=wrong_dtype,
        )


def test_goal2_remediation_tuning_log2_tuple_immutability_and_frozen_dll_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Regression tests for Defect 15 (log2 overflow + tuple fields) and Defect 3 (frozen DLLs)."""
    import os
    import sys
    from typing import Any

    import mashup_studio.app as app_mod

    # Defect 15a: log2(a) - log2(b) prevents float overflow/underflow on extreme positive floats
    hi_cents = tuning_offset_cents(1e300, 1e-300)
    lo_cents = tuning_offset_cents(1e-300, 1e300)
    assert math.isfinite(hi_cents)
    assert hi_cents > 2_000_000.0
    assert math.isfinite(lo_cents)
    assert lo_cents < -2_000_000.0
    assert hi_cents == pytest.approx(-lo_cents, rel=1e-12)

    hi_semi = net_semitone_shift(0, 1e-300, 1e300)
    lo_semi = net_semitone_shift(0, 1e300, 1e-300)
    assert math.isfinite(hi_semi)
    assert hi_semi > 20_000.0
    assert math.isfinite(lo_semi)
    assert lo_semi < -20_000.0
    assert hi_semi == pytest.approx(-lo_semi, rel=1e-12)

    # Defect 15b: frozen dataclass tuple fields strictly reject mutable lists
    manifest = _make_sample_manifest()
    bad_list: Any = []
    with pytest.raises(ContractValidationError, match="tuple"):
        BeatGrid(48_000, 48_000, 128.0, beats=bad_list)
    with pytest.raises(ContractValidationError, match="tuple"):
        StemSeparationParams("m", MODEL_SHA, extra_options=bad_list)
    bad_inner: Any = (["k", "v"],)
    with pytest.raises(ContractValidationError, match="tuple"):
        StemSeparationParams("m", MODEL_SHA, extra_options=bad_inner)
    with pytest.raises(ContractValidationError, match="tuple"):
        StretchCacheKey(
            SAMPLE_SHA_A,
            48_000,
            StretchQualityMode.OFFLINE_MASTER,
            PitchShiftSpec(),
            time_map=bad_list,
        )
    valid_hdr = MipmapPyramidHeader.for_audio(
        source_digest=SAMPLE_SHA_A,
        stem_kind=StemKind.FULL_MIX,
        sample_rate_hz=48_000,
        total_frames=48_000,
        num_levels=1,
    )
    bad_levels: Any = list(valid_hdr.levels)
    with pytest.raises(ContractValidationError, match="tuple"):
        dataclasses.replace(valid_hdr, levels=bad_levels)
    with pytest.raises(ContractValidationError, match="tuple"):
        dataclasses.replace(manifest.tracks[0], phrases=bad_list)
    with pytest.raises(ContractValidationError, match="tuple"):
        dataclasses.replace(manifest.clips[0], time_map=bad_list)
    with pytest.raises(ContractValidationError, match="tuple"):
        dataclasses.replace(manifest.clips[0], gain_envelope=bad_list)
    with pytest.raises(ContractValidationError, match="tuple"):
        dataclasses.replace(manifest.clips[0], isolator_envelope=bad_list)
    with pytest.raises(ContractValidationError, match="tuple"):
        dataclasses.replace(manifest, tempo_automation=bad_list)
    with pytest.raises(ContractValidationError, match="tuple"):
        dataclasses.replace(manifest, tracks=bad_list)
    with pytest.raises(ContractValidationError, match="tuple"):
        dataclasses.replace(manifest, clips=bad_list)
    with pytest.raises(ContractValidationError, match="tuple"):
        dataclasses.replace(manifest, cue_markers=bad_list)

    # Defect 3: configure_frozen_dll_search_paths() no-ops on non-Windows/unfrozen and works on
    # frozen Windows builds (prepending PATH and registering os.add_dll_directory handles).
    assert app_mod.configure_frozen_dll_search_paths() == ()

    meipass_dir = tmp_path / "meipass"
    meipass_bin = meipass_dir / "bin"
    exe_dir = tmp_path / "exe_root"
    exe_bin = exe_dir / "bin"
    for d in (meipass_dir, meipass_bin, exe_dir, exe_bin):
        d.mkdir(parents=True)

    added_dirs: list[str] = []

    def _fake_add_dll_directory(path_str: str) -> object:
        added_dirs.append(path_str)
        return ("handle", path_str)

    monkeypatch.setattr(app_mod, "_REGISTERED_DLL_DIRECTORY_HANDLES", [])
    monkeypatch.setattr(app_mod, "_REGISTERED_DLL_DIRECTORIES", set())
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "mashup-studio.exe"))
    monkeypatch.setattr(os, "add_dll_directory", _fake_add_dll_directory, raising=False)
    monkeypatch.setenv("PATH", f"/existing/bin{os.pathsep}{meipass_bin}")

    configured = app_mod.configure_frozen_dll_search_paths()
    assert configured == (meipass_dir, meipass_bin, exe_dir, exe_bin)
    path_parts = os.environ["PATH"].split(os.pathsep)
    assert path_parts[:4] == [str(meipass_dir), str(meipass_bin), str(exe_dir), str(exe_bin)]
    assert "/existing/bin" in path_parts
    assert added_dirs == [str(meipass_dir), str(meipass_bin), str(exe_dir), str(exe_bin)]
    assert len(app_mod._REGISTERED_DLL_DIRECTORY_HANDLES) == 4

    # Idempotent second invocation does not duplicate PATH entries or add_dll_directory calls
    app_mod.configure_frozen_dll_search_paths()
    assert added_dirs == [str(meipass_dir), str(meipass_bin), str(exe_dir), str(exe_bin)]
    assert os.environ["PATH"].split(os.pathsep).count(str(meipass_bin)) == 1

    # Verify __main__.py invokes configure_frozen_dll_search_paths alongside ensure_stdio_streams
    main_src = Path(__file__).resolve().parent.parent / "src" / "mashup_studio" / "__main__.py"
    main_text = main_src.read_text(encoding="utf-8")
    assert "configure_frozen_dll_search_paths" in main_text
