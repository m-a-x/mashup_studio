"""Comprehensive verification tests for stem-fed phrase segmentation & downbeat snapping."""

from __future__ import annotations

import concurrent.futures
import hashlib
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import soundfile

from mashup_studio.contracts import (
    AudioProcessingError,
    BeatGrid,
    BeatMarker,
    BpmRangePreset,
    CacheIntegrityError,
    ContractValidationError,
    LicenseComplianceError,
    MashupProjectManifest,
    ModelCheckpointRef,
    ModelLicenseTier,
    PhraseLabel,
    PhraseSegment,
    PhraseSegmenter,
    SourceTrackRef,
    StemKind,
)
from mashup_studio.mir_rhythm import BeatThisBackend, BeatThisTracker
from mashup_studio.mixer import write_stem_memmap
from mashup_studio.phrase_align import (
    ALLIN1_FPS,
    ALLIN1_FUNCTIONAL_LABELS,
    ALLIN1_HOP_LENGTH,
    ALLIN1_N_BINS,
    ALLIN1_SAMPLE_RATE_HZ,
    ALLIN1_STEM_FILENAMES,
    REQUIRED_PHRASE_STEMS,
    AllInOnePhraseSegmenter,
    PhraseActivations,
    PhraseBackend,
    RawPhrasePrediction,
    extract_four_stem_100fps_spectrograms,
    load_stem_audio,
    map_phrase_label,
    snap_frame_to_phrase_boundary,
    snap_phrases_to_downbeats,
    stage_allin1_demix_dir,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Pure-Python Minimal ONNX Protobuf Builder for 4-Stem 100 FPS Phrase Model
# ---------------------------------------------------------------------------


def _pb_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _pb_field_varint(field_number: int, value: int) -> bytes:
    return _pb_varint((field_number << 3) | 0) + _pb_varint(value)


def _pb_field_bytes(field_number: int, payload: bytes) -> bytes:
    return _pb_varint((field_number << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_field_str(field_number: int, text: str) -> bytes:
    return _pb_field_bytes(field_number, text.encode("utf-8"))


def _onnx_dim(dim: int | str) -> bytes:
    if isinstance(dim, int):
        return _pb_field_varint(1, dim)
    return _pb_field_str(2, dim)


def _onnx_value_info(name: str, dims: Sequence[int | str], elem_type: int = 1) -> bytes:
    shape_proto = b"".join(_pb_field_bytes(1, _onnx_dim(d)) for d in dims)
    tensor_type = _pb_field_varint(1, elem_type) + _pb_field_bytes(2, shape_proto)
    type_proto = _pb_field_bytes(1, tensor_type)
    return _pb_field_str(1, name) + _pb_field_bytes(2, type_proto)


def _onnx_tensor_f32(name: str, array: NDArray[np.float32]) -> bytes:
    arr = np.ascontiguousarray(array, dtype="<f4")
    parts = [_pb_field_varint(1, int(dim)) for dim in arr.shape]
    parts.append(_pb_field_varint(2, 1))
    parts.append(_pb_field_str(8, name))
    parts.append(_pb_field_bytes(9, arr.tobytes()))
    return b"".join(parts)


def _onnx_attr_int(name: str, value: int) -> bytes:
    return _pb_field_str(1, name) + _pb_field_varint(3, value) + _pb_field_varint(20, 2)


def _onnx_attr_ints(name: str, values: Sequence[int]) -> bytes:
    return (
        _pb_field_str(1, name)
        + b"".join(_pb_field_varint(8, v) for v in values)
        + _pb_field_varint(20, 7)
    )


def _onnx_node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str,
    attributes: Sequence[bytes] = (),
) -> bytes:
    parts = [_pb_field_str(1, inp) for inp in inputs]
    parts.extend(_pb_field_str(2, out) for out in outputs)
    parts.append(_pb_field_str(3, name))
    parts.append(_pb_field_str(4, op_type))
    parts.extend(_pb_field_bytes(5, attr) for attr in attributes)
    return b"".join(parts)


def _build_real_allin1_phrase_onnx_bytes() -> bytes:
    """Build a valid ONNX (IR 8, opset 13) 4-stem 100 FPS phrase segmentation model.

    Input:  ``stems_spec`` of shape ``(1, 4, time, 81)`` (bass, drums, other, vocals).
    Outputs:
      - ``boundary_logits`` of shape ``(1, 1, time)`` detecting temporal stem transitions.
      - ``label_logits`` of shape ``(1, 10, time)`` classifying Harmonix functional sections
        directly from 4-stem energies inside real ``onnxruntime.InferenceSession``.
    """
    # ReduceMean over frequency axis (axis=3, keepdims=0) -> (1, 4, time) stem energies.
    # Conv1d (kernel=5, pads=[2,2]) computes boundary delta across vocal/bass/drum channels.
    w_bound = np.zeros((1, 4, 5), dtype=np.float32)
    # Left taps negative, right taps positive -> sharp peak at section entries!
    w_bound[0, 3, 0] = -6.0  # vocals entry
    w_bound[0, 3, 4] = +6.0
    w_bound[0, 1, 0] = -4.0  # drums entry
    w_bound[0, 1, 4] = +4.0
    b_bound = np.array([-2.2], dtype=np.float32)

    # 1x1 Conv1d (10 classes x 4 stems): maps (bass, drums, other, vocals) -> 10 Harmonix classes:
    # 0=start, 1=end, 2=intro, 3=outro, 4=breakdown, 5=bridge, 6=inst, 7=solo, 8=verse, 9=chorus
    w_label = np.zeros((10, 4, 1), dtype=np.float32)
    b_label = np.full(10, -4.0, dtype=np.float32)
    # Class 2 (intro): other only, penalize bass/drums/vocals
    w_label[2, :, 0] = [-3.0, -3.0, +4.0, -5.0]
    b_label[2] = -0.5
    # Class 9 (chorus): strong bass + drums + vocals
    w_label[9, :, 0] = [+4.0, +4.0, +1.0, +6.0]
    b_label[9] = -3.0
    # Class 6 (inst): drums + bass without vocals
    w_label[6, :, 0] = [+3.0, +3.0, +1.0, -6.0]
    b_label[6] = -1.5

    nodes = [
        _onnx_node(
            "ReduceMean",
            ["stems_spec"],
            ["stem_energy"],
            "mean_freq",
            [_onnx_attr_ints("axes", [3]), _onnx_attr_int("keepdims", 0)],
        ),
        _onnx_node(
            "Conv",
            ["stem_energy", "W_bound", "b_bound"],
            ["bound_raw"],
            "conv_boundary",
            [_onnx_attr_ints("pads", [2, 2])],
        ),
        _onnx_node("Abs", ["bound_raw"], ["bound_abs"], "abs_boundary"),
        _onnx_node("Add", ["bound_abs", "b_bound_shift"], ["boundary_logits"], "shift_boundary"),
        _onnx_node(
            "Conv",
            ["stem_energy", "W_label", "b_label"],
            ["label_logits"],
            "conv_label",
        ),
    ]

    initializers = [
        _onnx_tensor_f32("W_bound", w_bound),
        _onnx_tensor_f32("b_bound", np.array([0.0], dtype=np.float32)),
        _onnx_tensor_f32("b_bound_shift", b_bound),
        _onnx_tensor_f32("W_label", w_label),
        _onnx_tensor_f32("b_label", b_label),
    ]

    graph_parts = [_pb_field_bytes(1, node) for node in nodes]
    graph_parts.append(_pb_field_str(2, "allin1_phrase_graph"))
    graph_parts.extend(_pb_field_bytes(5, init) for init in initializers)
    graph_parts.append(_pb_field_bytes(11, _onnx_value_info("stems_spec", [1, 4, "time", 81])))
    graph_parts.append(_pb_field_bytes(12, _onnx_value_info("boundary_logits", [1, 1, "time"])))
    graph_parts.append(_pb_field_bytes(12, _onnx_value_info("label_logits", [1, 10, "time"])))
    graph_proto = b"".join(graph_parts)
    opset_import = _pb_field_str(1, "") + _pb_field_varint(2, 13)
    return (
        _pb_field_varint(1, 8) + _pb_field_bytes(7, graph_proto) + _pb_field_bytes(8, opset_import)
    )


# ---------------------------------------------------------------------------
# Synthetic 4-Stem Musical Arrangement & BeatGrid Builders
# ---------------------------------------------------------------------------


def _build_steady_beat_grid(
    *,
    num_bars: int,
    bpm: float = 120.0,
    sample_rate_hz: int = 48_000,
    beats_per_bar: int = 4,
    pickup_beats: int = 0,
) -> BeatGrid:
    beat_sec = 60.0 / bpm
    total_beats = pickup_beats + (num_bars * beats_per_bar)
    total_frames = round(total_beats * beat_sec * sample_rate_hz)

    markers: list[BeatMarker] = []
    first_db_frame = 0
    for idx in range(total_beats):
        t_s = idx * beat_sec
        frame = round(t_s * sample_rate_hz)
        if frame >= total_frames:
            break
        if idx < pickup_beats:
            bar_idx = 0
            beat_in_bar = beats_per_bar - (pickup_beats - idx) + 1
            is_db = False
        else:
            rel = idx - pickup_beats
            bar_idx = (rel // beats_per_bar) + (1 if pickup_beats > 0 else 0)
            beat_in_bar = (rel % beats_per_bar) + 1
            is_db = beat_in_bar == 1
            if is_db and first_db_frame == 0 and idx == pickup_beats:
                first_db_frame = frame
        markers.append(
            BeatMarker(
                time_seconds=frame / float(sample_rate_hz),
                sample_frame=frame,
                beat_in_bar=beat_in_bar,
                bar_index=bar_idx,
                is_downbeat=is_db,
                confidence=0.95,
            )
        )

    return BeatGrid(
        sample_rate_hz=sample_rate_hz,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=tuple(markers),
        beats_per_bar=beats_per_bar,
        first_downbeat_frame=first_db_frame,
        range_preset=BpmRangePreset.BPM_70_140,
    )


def _synthesize_structured_four_stems(
    *,
    sample_rate_hz: int = 48_000,
    bpm: float = 120.0,
) -> tuple[dict[StemKind, NDArray[np.float32]], BeatGrid]:
    """Synthesize a 24-bar (48 s @ 120 BPM) 4-stem EDM/pop track with 6 distinct sections:

    - Bars  0..4  ( 0.. 8 s): INTRO     (light other pad only)
    - Bars  4..8  ( 8..16 s): VERSE     (moderate drums + moderate bass + lead vocal)
    - Bars  8..12 (16..24 s): CHORUS    (full drums + full bass + bright other + strong vocals)
    - Bars 12..16 (24..32 s): BREAKDOWN (drums & bass drop out; soft other pad only)
    - Bars 16..20 (32..40 s): DROP      (heavy drums + heavy bass + synth lead; no vocals)
    - Bars 20..24 (40..48 s): OUTRO     (sparse fading pad; no bass/drums/vocals)
    """
    num_bars = 24
    beat_grid = _build_steady_beat_grid(
        num_bars=num_bars, bpm=bpm, sample_rate_hz=sample_rate_hz, beats_per_bar=4
    )
    n_frames = beat_grid.total_frames
    t = np.arange(n_frames, dtype=np.float64) / sample_rate_hz
    rng = np.random.default_rng(4242)

    # Base continuous stem textures.
    bass_sig = 0.65 * np.sin(2.0 * np.pi * 65.41 * t) + 0.25 * np.sin(2.0 * np.pi * 130.81 * t)
    # 4-on-the-floor kick + broadband hi-hat groove.
    beat_phase = (t * (bpm / 60.0)) % 1.0
    drum_sig = 0.75 * np.sin(2.0 * np.pi * 90.0 * beat_phase) * np.exp(
        -beat_phase * 14.0
    ) + 0.28 * rng.standard_normal(n_frames) * np.exp(-((t * 4.0) % 1.0) * 18.0)
    other_sig = (
        0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 659.25 * t)
        + 0.20 * np.sin(2.0 * np.pi * 880.0 * t)
    )
    vocal_sig = (
        0.45 * np.sin(2.0 * np.pi * 330.0 * t + 3.0 * np.sin(2.0 * np.pi * 5.0 * t))
        + 0.25 * np.sin(2.0 * np.pi * 990.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1_650.0 * t)
    )

    # Per-section gain envelopes (bars 0..4, 4..8, 8..12, 12..16, 16..20, 20..24).
    bar_frames = round((60.0 / bpm) * 4.0 * sample_rate_hz)
    gains = {
        StemKind.BASS: (0.00, 0.35, 1.00, 0.00, 1.00, 0.00),
        StemKind.DRUMS: (0.00, 0.40, 1.00, 0.00, 1.00, 0.00),
        StemKind.OTHER: (0.35, 0.10, 0.95, 0.40, 0.85, 0.22),
        StemKind.VOCALS: (0.00, 0.65, 1.00, 0.00, 0.00, 0.00),
    }
    base_sigs = {
        StemKind.BASS: bass_sig,
        StemKind.DRUMS: drum_sig,
        StemKind.OTHER: other_sig,
        StemKind.VOCALS: vocal_sig,
    }

    stems: dict[StemKind, NDArray[np.float32]] = {}
    for kind in REQUIRED_PHRASE_STEMS:
        env = np.zeros(n_frames, dtype=np.float64)
        for sec_idx, g in enumerate(gains[kind]):
            f0 = sec_idx * 4 * bar_frames
            f1 = min(n_frames, (sec_idx + 1) * 4 * bar_frames)
            env[f0:f1] = g
        mono = (base_sigs[kind] * env).astype(np.float32)
        stems[kind] = np.ascontiguousarray(np.stack([mono, mono], axis=1), dtype=np.float32)

    return stems, beat_grid


def _write_stems_as_wavs(
    stems: dict[StemKind, NDArray[np.float32]], directory: Path, sample_rate_hz: int
) -> dict[StemKind, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    out: dict[StemKind, Path] = {}
    for kind, audio in stems.items():
        p = directory / f"{kind.value}.wav"
        soundfile.write(str(p), audio, sample_rate_hz, subtype="FLOAT")
        out[kind] = p
    return out


def _write_stems_as_memmaps(
    stems: dict[StemKind, NDArray[np.float32]], directory: Path
) -> dict[StemKind, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    out: dict[StemKind, Path] = {}
    for kind, audio in stems.items():
        p = directory / f"{kind.value}.f32"
        write_stem_memmap(p, audio, ensure_stereo=True)
        out[kind] = p
    return out


def _assert_phrase_and_track_invariants(
    phrases: tuple[PhraseSegment, ...],
    beat_grid: BeatGrid,
) -> SourceTrackRef:
    """Assert every PhraseSegment invariant and validate inside frozen SourceTrackRef."""
    assert len(phrases) >= 1
    prev_end_frame = 0
    prev_end_sec = 0.0
    downbeat_frames = {db.sample_frame for db in beat_grid.downbeats}
    for phrase in phrases:
        assert phrase.start_frame >= prev_end_frame
        assert phrase.end_frame > phrase.start_frame
        assert phrase.end_frame <= beat_grid.total_frames
        assert phrase.start_seconds >= prev_end_sec
        assert phrase.end_seconds > phrase.start_seconds
        assert phrase.start_bar >= 0
        assert phrase.start_bar <= phrase.end_bar
        assert 0.0 <= phrase.confidence <= 1.0
        assert phrase.snapped_to_downbeat is (phrase.start_frame in downbeat_frames)
        prev_end_frame = phrase.end_frame
        prev_end_sec = phrase.end_seconds

    track = SourceTrackRef(
        track_id="track-phrase-test",
        audio_sha256=hashlib.sha256(b"phrase-test-audio").hexdigest(),
        original_filename="club_anthem.wav",
        duration_frames=beat_grid.total_frames,
        sample_rate_hz=beat_grid.sample_rate_hz,
        channels=2,
        beat_grid=beat_grid,
        phrases=phrases,
    )
    # Round-trip through full .mashup manifest JSON schema to ensure zero serialization drift.
    manifest = MashupProjectManifest(
        project_id="proj-phrase",
        title="Phrase Alignment Verification",
        sample_rate_hz=beat_grid.sample_rate_hz,
        master_bpm=beat_grid.nominal_bpm,
        tracks=(track,),
    )
    restored = MashupProjectManifest.from_json(manifest.to_json())
    assert restored.tracks[0].phrases == phrases
    return track


# ---------------------------------------------------------------------------
# 1. Protocol Conformance, Constants, & Label Mapping Tests
# ---------------------------------------------------------------------------


def test_protocol_conformance_constants_and_label_mapping() -> None:
    segmenter = AllInOnePhraseSegmenter()
    assert isinstance(segmenter, PhraseSegmenter)
    assert segmenter.resolved_backend is PhraseBackend.DSP_FALLBACK

    assert ALLIN1_SAMPLE_RATE_HZ == 44_100
    assert ALLIN1_HOP_LENGTH == 441
    assert abs(ALLIN1_FPS - 100.0) < 1e-12
    assert ALLIN1_N_BINS == 81
    assert REQUIRED_PHRASE_STEMS == (
        StemKind.BASS,
        StemKind.DRUMS,
        StemKind.OTHER,
        StemKind.VOCALS,
    )

    # Standard allin1 / Harmonix / DJ alias mappings
    assert map_phrase_label("intro") is PhraseLabel.INTRO
    assert map_phrase_label("VERSE") is PhraseLabel.VERSE
    assert map_phrase_label("pre-chorus") is PhraseLabel.VERSE
    assert map_phrase_label("chorus") is PhraseLabel.CHORUS
    assert map_phrase_label("hook") is PhraseLabel.CHORUS
    assert map_phrase_label("bridge") is PhraseLabel.BRIDGE
    assert map_phrase_label("break") is PhraseLabel.BREAKDOWN
    assert map_phrase_label("breakdown") is PhraseLabel.BREAKDOWN
    assert map_phrase_label("build-up") is PhraseLabel.BREAKDOWN
    assert map_phrase_label("drop") is PhraseLabel.DROP
    assert map_phrase_label("inst") is PhraseLabel.INST
    assert map_phrase_label("instrumental") is PhraseLabel.INST
    assert map_phrase_label("solo") is PhraseLabel.SOLO
    assert map_phrase_label("outro") is PhraseLabel.OUTRO
    assert map_phrase_label("start") is PhraseLabel.START
    assert map_phrase_label("end") is PhraseLabel.END
    assert map_phrase_label(PhraseLabel.CHORUS) is PhraseLabel.CHORUS

    with pytest.raises(ContractValidationError, match="Unrecognized"):
        map_phrase_label("unknown_section_xyz")
    with pytest.raises(ContractValidationError, match="non-empty"):
        map_phrase_label("   ")


# ---------------------------------------------------------------------------
# 2. 4-Stem .wav + .f32 Memmap Loading & allin1 demix_dir Staging Tests
# ---------------------------------------------------------------------------


def test_stage_allin1_demix_dir_from_memmaps_and_wavs_zero_demucs(tmp_path: Path) -> None:
    """Staging writes bass/drums/other/vocals.wav cleanly from .f32 memmaps and .wav files."""
    sr = 48_000
    n_frames = 24_000
    t = np.arange(n_frames, dtype=np.float64) / sr
    stems = {
        StemKind.BASS: np.stack(
            [0.4 * np.sin(2.0 * np.pi * 80.0 * t), 0.4 * np.sin(2.0 * np.pi * 80.0 * t)], axis=1
        ).astype(np.float32),
        StemKind.DRUMS: np.stack(
            [0.3 * np.sin(2.0 * np.pi * 150.0 * t), 0.3 * np.sin(2.0 * np.pi * 150.0 * t)], axis=1
        ).astype(np.float32),
        StemKind.OTHER: np.stack(
            [0.2 * np.sin(2.0 * np.pi * 440.0 * t), 0.2 * np.sin(2.0 * np.pi * 440.0 * t)], axis=1
        ).astype(np.float32),
        StemKind.VOCALS: np.stack(
            [0.5 * np.sin(2.0 * np.pi * 660.0 * t), 0.5 * np.sin(2.0 * np.pi * 660.0 * t)], axis=1
        ).astype(np.float32),
    }

    # Mix .f32 cached memmaps (bass, drums) with .wav/.flac files (other, vocals).
    mixed_dir = tmp_path / "mixed_cache"
    mixed_dir.mkdir()
    stem_paths: dict[StemKind, Path] = {}
    stem_paths[StemKind.BASS] = write_stem_memmap(mixed_dir / "bass.f32", stems[StemKind.BASS])
    stem_paths[StemKind.DRUMS] = write_stem_memmap(mixed_dir / "drums.f32", stems[StemKind.DRUMS])
    other_wav = mixed_dir / "other.wav"
    soundfile.write(str(other_wav), stems[StemKind.OTHER], sr, subtype="FLOAT")
    stem_paths[StemKind.OTHER] = other_wav
    vocals_flac = mixed_dir / "vocals.flac"
    soundfile.write(str(vocals_flac), stems[StemKind.VOCALS], sr, subtype="PCM_24")
    stem_paths[StemKind.VOCALS] = vocals_flac

    demix_root = tmp_path / "allin1_demix"
    staged = stage_allin1_demix_dir(
        stem_paths,
        demix_root,
        track_name="track_001",
        sample_rate_hz=sr,
        total_frames=n_frames,
        subdir="track_b_stems",
    )

    assert staged.demix_dir == demix_root
    assert staged.track_dir == demix_root / "track_b_stems" / "track_001"
    assert staged.sample_rate_hz == sr
    assert staged.total_frames == n_frames
    assert set(staged.stem_wav_paths.keys()) == set(REQUIRED_PHRASE_STEMS)

    for kind in REQUIRED_PHRASE_STEMS:
        wav_path = staged.stem_wav_paths[kind]
        assert wav_path.name == ALLIN1_STEM_FILENAMES[kind]
        assert wav_path.parent == staged.track_dir
        assert wav_path.is_file()
        data, read_sr = soundfile.read(str(wav_path), dtype="float32", always_2d=True)
        assert read_sr == sr
        assert data.shape == (n_frames, 2)
        np.testing.assert_allclose(data, stems[kind], atol=1e-4)

    # Also test mono .f32 memmap loading.
    mono_f32 = write_stem_memmap(
        mixed_dir / "mono.f32", stems[StemKind.BASS][:, 0], ensure_stereo=False
    )
    loaded_mono = load_stem_audio(mono_f32, sample_rate_hz=sr, expected_frames=n_frames)
    assert loaded_mono.shape == (n_frames, 1)
    np.testing.assert_allclose(loaded_mono[:, 0], stems[StemKind.BASS][:, 0], atol=1e-6)


def test_allin1_adapter_passes_staged_demix_dir_without_demucs(tmp_path: Path) -> None:
    """allin1 backend stages all 4 stems into demix_dir before calling analyze (no Demucs)."""
    stems, beat_grid = _synthesize_structured_four_stems(sample_rate_hz=48_000, bpm=120.0)
    memmap_paths = _write_stems_as_memmaps(stems, tmp_path / "stems_f32")

    observed_calls: list[dict[str, object]] = []

    def fake_allin1_analyze(
        paths: Path,
        *,
        demix_dir: Path,
        spec_dir: Path | None = None,
        keep_byproducts: bool = False,
        model: str = "harmonix-all",
    ) -> SimpleNamespace:
        # Verify the passed track audio path exists on disk, lives outside track_dir,
        # and its stem matches the pre-staged Track-B demix_dir/htdemucs subdirectory (C-5).
        assert paths.is_file()
        assert paths.stat().st_size > 0
        track_dir = demix_dir / "htdemucs" / paths.stem
        assert paths.parent != track_dir
        assert track_dir.is_dir()
        assert spec_dir is not None
        assert spec_dir.is_dir()
        existing = {p.name for p in track_dir.iterdir() if p.is_file()}
        assert existing == {"bass.wav", "drums.wav", "other.wav", "vocals.wav"}
        for wav_name in existing:
            assert (track_dir / wav_name).stat().st_size > 0
        mix_data, mix_sr = soundfile.read(str(paths), dtype="float32", always_2d=True)
        assert mix_sr == beat_grid.sample_rate_hz
        assert mix_data.shape == (beat_grid.total_frames, 2)
        expected_mix = (
            stems[StemKind.BASS]
            + stems[StemKind.DRUMS]
            + stems[StemKind.OTHER]
            + stems[StemKind.VOCALS]
        )
        np.testing.assert_allclose(mix_data, expected_mix, atol=1e-4)
        observed_calls.append(
            {
                "paths": paths,
                "demix_dir": demix_dir,
                "spec_dir": spec_dir,
                "keep_byproducts": keep_byproducts,
                "model": model,
            }
        )
        # Return slightly off-grid raw timestamps (100 FPS jitter) to verify downbeat snapping.
        return SimpleNamespace(
            segments=[
                SimpleNamespace(label="intro", start=0.0, end=7.86, confidence=0.91),
                SimpleNamespace(label="verse", start=7.86, end=16.14, confidence=0.88),
                SimpleNamespace(label="chorus", start=16.14, end=23.92, confidence=0.96),
                SimpleNamespace(label="break", start=23.92, end=32.11, confidence=0.87),
                SimpleNamespace(label="drop", start=32.11, end=39.89, confidence=0.93),
                SimpleNamespace(label="outro", start=39.89, end=48.0, confidence=0.90),
            ]
        )

    adapter_module = SimpleNamespace(analyze=fake_allin1_analyze)
    demix_root = tmp_path / "persistent_demix"
    segmenter = AllInOnePhraseSegmenter(
        backend=PhraseBackend.ALLIN1,
        allin1_demix_root=demix_root,
        allin1_module=adapter_module,
    )
    assert segmenter.resolved_backend is PhraseBackend.ALLIN1

    phrases = segmenter.segment_phrases(memmap_paths, beat_grid)
    assert len(observed_calls) == 1
    assert observed_calls[0]["demix_dir"] == demix_root
    assert observed_calls[0]["keep_byproducts"] is True
    assert observed_calls[0]["model"] == "harmonix-all"

    _assert_phrase_and_track_invariants(phrases, beat_grid)
    assert [p.label for p in phrases] == [
        PhraseLabel.INTRO,
        PhraseLabel.VERSE,
        PhraseLabel.CHORUS,
        PhraseLabel.BREAKDOWN,
        PhraseLabel.DROP,
        PhraseLabel.OUTRO,
    ]
    # Every boundary snapped exactly to multiples of 8.0 s (every 4 bars at 120 BPM)!
    expected_bounds = [0.0, 8.0, 16.0, 24.0, 32.0, 40.0, 48.0]
    for idx, phrase in enumerate(phrases):
        assert phrase.start_seconds == pytest.approx(expected_bounds[idx], abs=1e-6)
        assert phrase.end_seconds == pytest.approx(expected_bounds[idx + 1], abs=1e-6)
        assert phrase.bar_count == 4


# ---------------------------------------------------------------------------
# 3. 100 FPS 4-Stem Segmentation: DSP, Real ONNX Runtime, & Callable Backends
# ---------------------------------------------------------------------------


def test_dsp_phrase_segmentation_wav_and_f32_memmap_parity(tmp_path: Path) -> None:
    """DSP 100 FPS 4-stem classifier detects functional sections identically on .wav and .f32."""
    stems, beat_grid = _synthesize_structured_four_stems(sample_rate_hz=48_000, bpm=120.0)
    wav_paths = _write_stems_as_wavs(stems, tmp_path / "stems_wav", sample_rate_hz=48_000)
    f32_paths = _write_stems_as_memmaps(stems, tmp_path / "stems_f32")

    # Verify 100 FPS (10 ms resolution) 4-stem spectrogram shape and localization.
    specs = extract_four_stem_100fps_spectrograms(stems, sample_rate_hz=48_000)
    expected_frames = 1 + (round(48.0 * ALLIN1_SAMPLE_RATE_HZ) // ALLIN1_HOP_LENGTH)
    assert specs.dtype == np.float32
    assert specs.shape == (4, expected_frames, ALLIN1_N_BINS)
    assert np.all(np.isfinite(specs))
    assert np.all(specs >= 0.0)
    # Vocal stem (index 3) is silent during intro (0..8 s) and strong during chorus (16..24 s).
    assert float(np.mean(specs[3, 100:700, :])) < 0.01
    assert float(np.mean(specs[3, 1_700:2_300, :])) > 0.25

    segmenter = AllInOnePhraseSegmenter(backend=PhraseBackend.DSP_FALLBACK)
    phrases_wav = segmenter.segment_phrases(wav_paths, beat_grid)
    phrases_f32 = segmenter.segment_phrases(f32_paths, beat_grid)

    # Identical output from WAV vs cached float32 memmaps!
    assert phrases_wav == phrases_f32
    _assert_phrase_and_track_invariants(phrases_wav, beat_grid)

    downbeat_frames = {db.sample_frame for db in beat_grid.downbeats}
    for idx, phrase in enumerate(phrases_wav):
        if idx > 0:
            assert phrase.start_frame in downbeat_frames
        if idx < len(phrases_wav) - 1:
            assert phrase.end_frame in downbeat_frames

    assert [p.label for p in phrases_wav] == [
        PhraseLabel.INTRO,
        PhraseLabel.VERSE,
        PhraseLabel.CHORUS,
        PhraseLabel.BREAKDOWN,
        PhraseLabel.DROP,
        PhraseLabel.OUTRO,
    ]
    expected_bars = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]
    assert [(p.start_bar, p.end_bar) for p in phrases_wav] == expected_bars


def test_real_onnx_runtime_100fps_four_stem_phrase_segmentation(tmp_path: Path) -> None:
    """Execute a real ONNX 4-stem 100 FPS phrase model via onnxruntime.InferenceSession."""
    sr = 48_000
    beat_grid = _build_steady_beat_grid(num_bars=12, bpm=120.0, sample_rate_hz=sr)
    n_frames = beat_grid.total_frames  # 24 seconds (12 bars @ 2 s/bar)
    bar_frames = round(2.0 * sr)
    t = np.arange(n_frames, dtype=np.float64) / sr

    # 3 crisp 4-bar sections:
    # Bars 0..4 (0..8s): INTRO (other pad only)
    # Bars 4..8 (8..16s): CHORUS (full bass + drums + other + vocals)
    # Bars 8..12 (16..24s): INST (bass + drums + other, no vocals)
    stems: dict[StemKind, NDArray[np.float32]] = {}
    configs = {
        StemKind.BASS: (65.0, (0.0, 0.9, 0.9)),
        StemKind.DRUMS: (140.0, (0.0, 0.9, 0.9)),
        StemKind.OTHER: (440.0, (0.7, 0.7, 0.7)),
        StemKind.VOCALS: (880.0, (0.0, 0.95, 0.0)),
    }
    for kind, (freq_hz, sec_gains) in configs.items():
        env = np.zeros(n_frames, dtype=np.float64)
        for s_idx, g in enumerate(sec_gains):
            env[s_idx * 4 * bar_frames : (s_idx + 1) * 4 * bar_frames] = g
        mono = (env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
        stems[kind] = np.ascontiguousarray(np.stack([mono, mono], axis=1), dtype=np.float32)

    memmap_paths = _write_stems_as_memmaps(stems, tmp_path / "onnx_stems")

    onnx_bytes = _build_real_allin1_phrase_onnx_bytes()
    onnx_path = tmp_path / "harmonix_track_b_100fps.onnx"
    onnx_path.write_bytes(onnx_bytes)
    ckpt = ModelCheckpointRef(
        model_id="harmonix-phrase-100fps-mit",
        filename=onnx_path.name,
        sha256=hashlib.sha256(onnx_bytes).hexdigest(),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )

    segmenter = AllInOnePhraseSegmenter(
        backend=PhraseBackend.ONNX,
        model_path=onnx_path,
        checkpoint=ckpt,
        verify_sha256=True,
        prefer_gpu=False,
        boundary_threshold=0.45,
        min_section_seconds=4.0,
    )
    assert segmenter.resolved_backend is PhraseBackend.ONNX
    assert "CPUExecutionProvider" in segmenter.active_providers

    phrases = segmenter.segment_phrases(memmap_paths, beat_grid)
    _assert_phrase_and_track_invariants(phrases, beat_grid)

    downbeat_frames = {db.sample_frame for db in beat_grid.downbeats}
    for idx, phrase in enumerate(phrases):
        if idx > 0:
            assert phrase.start_frame in downbeat_frames
        if idx < len(phrases) - 1:
            assert phrase.end_frame in downbeat_frames

    assert [p.label for p in phrases] == [
        PhraseLabel.INTRO,
        PhraseLabel.CHORUS,
        PhraseLabel.INST,
    ]
    assert [(p.start_bar, p.end_bar) for p in phrases] == [(0, 4), (4, 8), (8, 12)]

    # Corrupted ONNX file raises CacheIntegrityError (no silent fallback).
    corrupt_path = tmp_path / "corrupt_phrase.onnx"
    corrupt_path.write_bytes(b"corrupted protobuf payload")
    with pytest.raises(CacheIntegrityError, match="corrupted"):
        AllInOnePhraseSegmenter(backend=PhraseBackend.ONNX, model_path=corrupt_path)


def test_callable_predictor_backend_and_track_b_model_blocking(tmp_path: Path) -> None:
    stems, beat_grid = _synthesize_structured_four_stems(sample_rate_hz=48_000, bpm=120.0)
    wav_paths = _write_stems_as_wavs(stems, tmp_path / "callable_stems", sample_rate_hz=48_000)

    seen_shapes: list[tuple[int, ...]] = []

    def custom_predictor(specs: NDArray[np.float32]) -> PhraseActivations:
        seen_shapes.append(tuple(specs.shape))
        n_frames = specs.shape[1]
        b_logits = np.full(n_frames, -6.0, dtype=np.float32)
        b_logits[round(16.05 * ALLIN1_FPS)] = 5.0
        b_logits[round(31.93 * ALLIN1_FPS)] = 5.0
        l_logits = np.full((n_frames, len(ALLIN1_FUNCTIONAL_LABELS)), -4.0, dtype=np.float32)
        # Class indices: 2=INTRO, 9=CHORUS, 3=OUTRO
        l_logits[: round(16.05 * ALLIN1_FPS), 2] = 4.0
        l_logits[round(16.05 * ALLIN1_FPS) : round(31.93 * ALLIN1_FPS), 9] = 4.0
        l_logits[round(31.93 * ALLIN1_FPS) :, 3] = 4.0
        return PhraseActivations(boundary_scores=b_logits, label_scores=l_logits)

    segmenter = AllInOnePhraseSegmenter(predictor_fn=custom_predictor)
    assert segmenter.resolved_backend is PhraseBackend.CALLABLE
    phrases = segmenter.segment_phrases(wav_paths, beat_grid)
    assert len(seen_shapes) == 1
    assert seen_shapes[0][0] == 4
    assert seen_shapes[0][2] == ALLIN1_N_BINS

    _assert_phrase_and_track_invariants(phrases, beat_grid)
    assert [p.label for p in phrases] == [PhraseLabel.INTRO, PhraseLabel.CHORUS, PhraseLabel.OUTRO]
    assert [(p.start_bar, p.end_bar) for p in phrases] == [(0, 8), (8, 16), (16, 24)]

    # Track B strictly rejects non-commercial models (including separator & version variants)
    # and blocked parent-directory paths in AllInOnePhraseSegmenter.
    for blocked in (
        "htdemucs_ft",
        "HT__DEMUCS",
        "htdemucsv4",
        "madmom_phrase",
        "mad__mom",
        "madmomv2",
        "becruily_seg",
        "becruilyv1",
        "sucial_seg",
        "sucialv1",
        "deformer_seg",
        "de__former",
        "deformerv1",
    ):
        bad_ckpt = ModelCheckpointRef(
            model_id=blocked,
            filename=f"{blocked}.onnx",
            sha256=hashlib.sha256(blocked.encode("utf-8")).hexdigest(),
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        )
        with pytest.raises(LicenseComplianceError):
            AllInOnePhraseSegmenter(checkpoint=bad_ckpt)

    with pytest.raises(LicenseComplianceError):
        AllInOnePhraseSegmenter(model_path=Path("/models/htdemucs/phrase.onnx"))
    with pytest.raises(LicenseComplianceError):
        AllInOnePhraseSegmenter(model_path=tmp_path / "de__former" / "phrase.onnx")

    # verify_sha256=True with model_path and checkpoint=None must raise ContractValidationError.
    valid_onnx = tmp_path / "valid_phrase.onnx"
    valid_onnx.write_bytes(_build_real_allin1_phrase_onnx_bytes())
    with pytest.raises(ContractValidationError, match="verify_sha256=True requires checkpoint"):
        AllInOnePhraseSegmenter(
            backend=PhraseBackend.ONNX,
            model_path=valid_onnx,
            verify_sha256=True,
            prefer_gpu=False,
        )


def test_allin1_adapter_concurrent_shared_demix_root_no_overwrite(tmp_path: Path) -> None:
    """Concurrent calls sharing allin1_demix_root stage unique track dirs without colliding."""
    sr = 48_000
    grid = _build_steady_beat_grid(num_bars=4, bpm=120.0, sample_rate_hz=sr)
    n_frames = grid.total_frames
    shared_root = tmp_path / "shared_allin1_demix"

    # Build 3 distinct tracks with unique vocal DC-offset / amplitude signatures.
    track_configs: list[tuple[dict[StemKind, Path], float]] = []
    for idx, amp in enumerate((0.20, 0.50, 0.80)):
        stems = {
            StemKind.BASS: np.full((n_frames, 2), 0.05 * (idx + 1), dtype=np.float32),
            StemKind.DRUMS: np.full((n_frames, 2), 0.02 * (idx + 1), dtype=np.float32),
            StemKind.OTHER: np.full((n_frames, 2), 0.03 * (idx + 1), dtype=np.float32),
            StemKind.VOCALS: np.full((n_frames, 2), amp, dtype=np.float32),
        }
        paths = _write_stems_as_memmaps(stems, tmp_path / f"track_{idx}")
        track_configs.append((paths, amp))

    barrier = threading.Barrier(len(track_configs), timeout=10.0)
    seen_lock = threading.Lock()
    seen_stems: list[str] = []

    def concurrent_analyze(
        paths: Path,
        *,
        demix_dir: Path,
        keep_byproducts: bool = False,
        model: str = "harmonix-all",
    ) -> SimpleNamespace:
        del keep_byproducts, model
        # Force all workers to overlap inside analyze() after staging finishes.
        barrier.wait()
        assert paths.is_file()
        track_dir = demix_dir / "htdemucs" / paths.stem
        assert paths.parent != track_dir
        assert {p.name for p in track_dir.iterdir() if p.is_file()} == {
            "bass.wav",
            "drums.wav",
            "other.wav",
            "vocals.wav",
        }
        voc_data, _ = soundfile.read(str(track_dir / "vocals.wav"), dtype="float32", always_2d=True)
        mix_data, _ = soundfile.read(str(paths), dtype="float32", always_2d=True)
        voc_amp = float(np.mean(voc_data))
        mix_amp = float(np.mean(mix_data))
        with seen_lock:
            seen_stems.append(paths.stem)
        # Encode observed amplitude into segment confidence to confirm zero cross-talk.
        assert mix_amp > voc_amp
        return SimpleNamespace(
            segments=[
                SimpleNamespace(label="intro", start=0.0, end=4.0, confidence=voc_amp),
                SimpleNamespace(label="chorus", start=4.0, end=8.0, confidence=voc_amp),
            ]
        )

    segmenter = AllInOnePhraseSegmenter(
        backend=PhraseBackend.ALLIN1,
        allin1_demix_root=shared_root,
        allin1_module=SimpleNamespace(analyze=concurrent_analyze),
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(track_configs)) as pool:
        futures = [
            (pool.submit(segmenter.segment_phrases, stem_paths, grid), expected_amp)
            for stem_paths, expected_amp in track_configs
        ]
        results = [(fut.result(), expected_amp) for fut, expected_amp in futures]

    assert len(set(seen_stems)) == len(track_configs)
    for phrases, expected_amp in results:
        _assert_phrase_and_track_invariants(phrases, grid)
        assert phrases[0].confidence == pytest.approx(expected_amp, abs=1e-4)
        assert phrases[1].confidence == pytest.approx(expected_amp, abs=1e-4)


# ---------------------------------------------------------------------------
# 4. Downbeat Snapping Edge Cases (Pickups, Duplicate Labels, Tiny Segments)
# ---------------------------------------------------------------------------


def test_snap_phrases_pickup_intro_duplicates_and_degenerate_segments() -> None:
    sr = 48_000
    # 2 pickup beats (0.0 s, 0.5 s -> bar 0) before Bar 1 downbeat at 1.0 s (bar 1), then 8 bars.
    grid = _build_steady_beat_grid(
        num_bars=8, bpm=120.0, sample_rate_hz=sr, beats_per_bar=4, pickup_beats=2
    )
    db0 = grid.downbeats[0]
    assert db0.sample_frame == sr  # 1.0 s
    assert db0.bar_index == 1

    raw = (
        RawPhrasePrediction(PhraseLabel.START, 0.0, 0.04, 0.6),  # Tiny start collapses at 0.0
        RawPhrasePrediction(PhraseLabel.INTRO, 0.04, 0.96, 0.85),  # Pickup [0.0, 1.0 s]
        RawPhrasePrediction(PhraseLabel.VERSE, 0.96, 5.08, 0.80),  # Bars 1..3
        RawPhrasePrediction(PhraseLabel.BRIDGE, 5.08, 5.14, 0.50),  # Degenerate collapses at 5.0 s
        RawPhrasePrediction(PhraseLabel.VERSE, 5.14, 9.04, 0.90),  # Merges with previous VERSE!
        RawPhrasePrediction(PhraseLabel.CHORUS, 9.04, 16.92, 0.95),  # Bars 5..9
        RawPhrasePrediction(PhraseLabel.END, 16.92, 17.00, 0.70),  # Tiny tail collapses at 17.0 s
    )

    snapped = snap_phrases_to_downbeats(raw, grid, merge_adjacent_same_label=True)
    _assert_phrase_and_track_invariants(snapped, grid)

    assert [p.label for p in snapped] == [PhraseLabel.INTRO, PhraseLabel.VERSE, PhraseLabel.CHORUS]
    # Segment 0: pickup intro [0, 48_000] (bar 0 -> bar 1)
    assert snapped[0].start_frame == 0
    assert snapped[0].end_frame == db0.sample_frame
    assert snapped[0].start_bar == 0
    assert snapped[0].end_bar == 1
    # Segment 1: merged VERSE [1.0 s .. 9.0 s] (bars 1..5), duration-weighted confidence = 0.85
    assert snapped[1].start_frame == db0.sample_frame
    assert snapped[1].end_seconds == pytest.approx(9.0, abs=1e-6)
    assert snapped[1].start_bar == 1
    assert snapped[1].end_bar == 5
    assert snapped[1].confidence == pytest.approx(0.85, abs=1e-6)
    # Segment 2: CHORUS [9.0 s .. 17.0 s] reaching total_frames cleanly
    assert snapped[2].start_seconds == pytest.approx(9.0, abs=1e-6)
    assert snapped[2].end_frame == grid.total_frames

    # With merge_adjacent_same_label=False, the two VERSE segments remain distinct.
    unmerged = snap_phrases_to_downbeats(raw, grid, merge_adjacent_same_label=False)
    _assert_phrase_and_track_invariants(unmerged, grid)
    assert [p.label for p in unmerged] == [
        PhraseLabel.INTRO,
        PhraseLabel.VERSE,
        PhraseLabel.VERSE,
        PhraseLabel.CHORUS,
    ]


def test_snap_phrases_variable_tempo_and_empty_downbeats_fallback() -> None:
    sr = 48_000
    # Variable-tempo BeatGrid: downbeats at 0.0 s, 2.2 s, 4.1 s, 5.8 s, track ends at 7.4 s.
    db_times = [0.0, 2.2, 4.1, 5.8]
    total_frames = round(7.4 * sr)
    markers = tuple(
        BeatMarker(
            time_seconds=t_s,
            sample_frame=round(t_s * sr),
            beat_in_bar=1,
            bar_index=idx,
            is_downbeat=True,
            confidence=0.95,
        )
        for idx, t_s in enumerate(db_times)
    )
    var_grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=125.0,
        beats=markers,
        beats_per_bar=4,
        first_downbeat_frame=0,
        is_variable_tempo=True,
    )
    raw = (
        RawPhrasePrediction(PhraseLabel.VERSE, 0.0, 4.22, 0.88),
        RawPhrasePrediction(PhraseLabel.CHORUS, 4.22, 7.40, 0.92),
    )
    snapped = snap_phrases_to_downbeats(raw, var_grid)
    _assert_phrase_and_track_invariants(snapped, var_grid)
    assert snapped[0].end_frame == round(4.1 * sr)
    assert snapped[1].start_frame == round(4.1 * sr)
    assert snapped[1].end_frame == total_frames

    # Empty beat_grid.downbeats fallback still produces valid snapped segments.
    empty_grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=round(8.0 * sr),
        nominal_bpm=120.0,
        beats=(),
        beats_per_bar=4,
        first_downbeat_frame=0,
    )
    fallback_snapped = snap_phrases_to_downbeats(
        (
            RawPhrasePrediction(PhraseLabel.INTRO, 0.0, 3.9, 0.8),
            RawPhrasePrediction(PhraseLabel.DROP, 3.9, 8.0, 0.9),
        ),
        empty_grid,
    )
    _assert_phrase_and_track_invariants(fallback_snapped, empty_grid)
    assert len(fallback_snapped) == 2
    assert fallback_snapped[0].end_frame == round(4.0 * sr)


# ---------------------------------------------------------------------------
# 5. 4-/8-/16-Bar Magnetic Phrase Timeline Snapping & Validation Tests
# ---------------------------------------------------------------------------


def test_snap_frame_to_phrase_boundary_4_8_16_bar_and_groove_bypass() -> None:
    sr = 48_000
    grid = _build_steady_beat_grid(num_bars=32, bpm=120.0, sample_rate_hz=sr)
    bar_frames = round(2.0 * sr)

    phrases = (
        PhraseSegment(
            label=PhraseLabel.INTRO,
            start_seconds=0.0,
            end_seconds=16.0,
            start_frame=0,
            end_frame=8 * bar_frames,
            start_bar=0,
            end_bar=8,
            confidence=0.9,
            snapped_to_downbeat=True,
        ),
        PhraseSegment(
            label=PhraseLabel.CHORUS,
            start_seconds=16.0,
            end_seconds=48.0,
            start_frame=8 * bar_frames,
            end_frame=24 * bar_frames,
            start_bar=8,
            end_bar=24,
            confidence=0.95,
            snapped_to_downbeat=True,
        ),
        PhraseSegment(
            label=PhraseLabel.OUTRO,
            start_seconds=48.0,
            end_seconds=64.0,
            start_frame=24 * bar_frames,
            end_frame=32 * bar_frames,
            start_bar=24,
            end_bar=32,
            confidence=0.9,
            snapped_to_downbeat=True,
        ),
    )

    # 8-bar magnetic snap near Bar 8 Chorus entry pulls directly onto Chorus start.
    near_chorus = (8 * bar_frames) + 3_200
    snap8 = snap_frame_to_phrase_boundary(near_chorus, grid, phrases, phrase_bars=8)
    assert snap8.snapped is True
    assert snap8.snapped_frame == 8 * bar_frames
    assert snap8.bar_index == 8
    assert snap8.phrase_label is PhraseLabel.CHORUS
    assert snap8.distance_frames == 3_200

    # 4-bar snap near Bar 12 (inside Chorus) snaps to the 4-bar grid downbeat at Bar 12.
    near_bar12 = (12 * bar_frames) - 1_500
    snap4 = snap_frame_to_phrase_boundary(near_bar12, grid, phrases, phrase_bars=4)
    assert snap4.snapped is True
    assert snap4.snapped_frame == 12 * bar_frames
    assert snap4.bar_index == 12
    assert snap4.distance_frames == 1_500

    # 16-bar snap near Bar 16 snaps to Bar 16.
    near_bar16 = (16 * bar_frames) + 2_000
    snap16 = snap_frame_to_phrase_boundary(near_bar16, grid, (), phrase_bars=16)
    assert snap16.snapped is True
    assert snap16.snapped_frame == 16 * bar_frames
    assert snap16.bar_index == 16

    # Magnetic radius: outside radius stays unsnapped at target_frame.
    outside = snap_frame_to_phrase_boundary(
        near_chorus, grid, phrases, phrase_bars=8, magnetic_radius_frames=1_000
    )
    assert outside.snapped is False
    assert outside.snapped_frame == near_chorus
    assert outside.distance_frames == 0

    # Modifier key bypass_snap=True permits free millisecond groove-pocket nudging.
    nudged = snap_frame_to_phrase_boundary(
        near_chorus, grid, phrases, phrase_bars=8, bypass_snap=True
    )
    assert nudged.snapped is False
    assert nudged.snapped_frame == near_chorus
    assert nudged.snapped_seconds == pytest.approx(near_chorus / sr, abs=1e-9)

    # Validation errors
    with pytest.raises(ContractValidationError, match="phrase_bars"):
        snap_frame_to_phrase_boundary(0, grid, phrases, phrase_bars=3)
    with pytest.raises(ContractValidationError, match="target_frame"):
        snap_frame_to_phrase_boundary(grid.total_frames + 1, grid, phrases, phrase_bars=8)
    with pytest.raises(ContractValidationError, match="magnetic_radius_frames"):
        snap_frame_to_phrase_boundary(0, grid, phrases, magnetic_radius_frames=-1)


def test_phrase_segmenter_validation_error_paths(tmp_path: Path) -> None:
    grid = _build_steady_beat_grid(num_bars=4, bpm=120.0, sample_rate_hz=48_000)
    segmenter = AllInOnePhraseSegmenter()

    # Missing one of the 4 required stems raises ContractValidationError.
    dummy_wav = tmp_path / "stem.wav"
    soundfile.write(str(dummy_wav), np.zeros((1_024, 2), dtype=np.float32), 48_000)
    with pytest.raises(ContractValidationError, match="missing: vocals"):
        segmenter.segment_phrases(
            {StemKind.BASS: dummy_wav, StemKind.DRUMS: dummy_wav, StemKind.OTHER: dummy_wav},
            grid,
        )

    # Non-existent file raises AudioProcessingError.
    with pytest.raises(AudioProcessingError, match="does not exist"):
        segmenter.segment_phrases(
            {
                StemKind.BASS: dummy_wav,
                StemKind.DRUMS: dummy_wav,
                StemKind.OTHER: dummy_wav,
                StemKind.VOCALS: tmp_path / "missing_vocals.wav",
            },
            grid,
        )

    # Missing allin1 package raises AudioProcessingError without triggering Demucs.
    with pytest.raises(AudioProcessingError, match="allin1"):
        AllInOnePhraseSegmenter(backend=PhraseBackend.ALLIN1)

    # Corrupt .f32 memmap raises CacheIntegrityError.
    bad_f32 = tmp_path / "bad.f32"
    bad_f32.write_bytes(b"123")  # Not a multiple of 4/8 bytes
    with pytest.raises(CacheIntegrityError):
        load_stem_audio(bad_f32, sample_rate_hz=48_000)

    # Invalid beat_grid type raises ContractValidationError.
    with pytest.raises(ContractValidationError, match="BeatGrid"):
        segmenter.segment_phrases(
            dict.fromkeys(REQUIRED_PHRASE_STEMS, dummy_wav),
            cast("BeatGrid", "not-a-grid"),
        )

    # Path traversal in track_name / subdir must be rejected.
    with pytest.raises(ContractValidationError, match="track_name"):
        stage_allin1_demix_dir(
            dict.fromkeys(REQUIRED_PHRASE_STEMS, dummy_wav),
            tmp_path / "demix",
            track_name="..",
            sample_rate_hz=48_000,
        )
    with pytest.raises(ContractValidationError, match="subdir"):
        stage_allin1_demix_dir(
            dict.fromkeys(REQUIRED_PHRASE_STEMS, dummy_wav),
            tmp_path / "demix",
            track_name="track_ok",
            sample_rate_hz=48_000,
            subdir="..",
        )


def test_end_to_end_beat_this_tracker_into_phrase_segmenter(tmp_path: Path) -> None:
    """Real BeatThisTracker output feeds directly into AllInOnePhraseSegmenter."""
    sr = 48_000
    stems, _ref_grid = _synthesize_structured_four_stems(sample_rate_hz=sr, bpm=120.0)
    f32_paths = _write_stems_as_memmaps(stems, tmp_path / "e2e_f32")

    # Sum the 4 stems into a full mix and track beats/downbeats via real BeatThisTracker.
    full_mix = np.ascontiguousarray(
        stems[StemKind.BASS]
        + stems[StemKind.DRUMS]
        + stems[StemKind.OTHER]
        + stems[StemKind.VOCALS],
        dtype=np.float32,
    )
    tracker = BeatThisTracker(backend=BeatThisBackend.DSP_FALLBACK)
    detected_grid = tracker.analyze_beats(full_mix, sr, preset=BpmRangePreset.BPM_70_140)
    assert len(detected_grid.downbeats) >= 4

    segmenter = AllInOnePhraseSegmenter(backend=PhraseBackend.DSP_FALLBACK)
    phrases = segmenter.segment_phrases(f32_paths, detected_grid)
    _assert_phrase_and_track_invariants(phrases, detected_grid)

    downbeat_frames = {db.sample_frame for db in detected_grid.downbeats}
    assert len(phrases) >= 3
    for idx, phrase in enumerate(phrases):
        if idx > 0:
            assert phrase.start_frame in downbeat_frames
        if idx < len(phrases) - 1:
            assert phrase.end_frame in downbeat_frames


def test_snap_phrases_post_gap_collapsed_segment_does_not_pull_next_segment_backward() -> None:
    """A degenerate segment collapsing after an unbridged gap must not pull the next phrase back."""
    sr = 48_000
    grid = _build_steady_beat_grid(num_bars=8, bpm=120.0, sample_rate_hz=sr)  # 0, 2, 4, ..., 16 s

    # Unbridged gap [2.0, 6.0], followed by tiny BRIDGE [6.0, 6.1] that collapses to 6.0,
    # followed by CHORUS [6.1, 16.0] which must snap its start to 6.0 (NOT pull back to 2.0!).
    raw = (
        RawPhrasePrediction(PhraseLabel.INTRO, 0.0, 2.0, 0.90),
        RawPhrasePrediction(PhraseLabel.BRIDGE, 6.0, 6.1, 0.60),
        RawPhrasePrediction(PhraseLabel.CHORUS, 6.1, 16.0, 0.95),
    )
    snapped = snap_phrases_to_downbeats(raw, grid)
    _assert_phrase_and_track_invariants(snapped, grid)

    assert [(p.label, p.start_seconds, p.end_seconds) for p in snapped] == [
        (PhraseLabel.INTRO, 0.0, 2.0),
        (PhraseLabel.CHORUS, 6.0, 16.0),
    ]
    assert [(p.start_bar, p.end_bar) for p in snapped] == [(0, 1), (3, 8)]

    # Multiple post-gap collapsed segments before CHORUS also stay at 6.0.
    raw_multi = (
        RawPhrasePrediction(PhraseLabel.INTRO, 0.0, 2.0, 0.90),
        RawPhrasePrediction(PhraseLabel.BRIDGE, 6.0, 6.05, 0.50),
        RawPhrasePrediction(PhraseLabel.SOLO, 6.05, 6.12, 0.55),
        RawPhrasePrediction(PhraseLabel.CHORUS, 6.12, 16.0, 0.95),
    )
    snapped_multi = snap_phrases_to_downbeats(raw_multi, grid)
    _assert_phrase_and_track_invariants(snapped_multi, grid)
    assert [(p.label, p.start_seconds, p.end_seconds) for p in snapped_multi] == [
        (PhraseLabel.INTRO, 0.0, 2.0),
        (PhraseLabel.CHORUS, 6.0, 16.0),
    ]


@pytest.mark.parametrize(
    ("bad_result", "match"),
    [
        ([], "empty result sequence"),
        ((), "empty result sequence"),
        (SimpleNamespace(segments=[{"label": "intro", "start": True, "end": 4.0}]), "bounds"),
        (SimpleNamespace(segments=[{"label": "intro", "start": 0.0, "end": False}]), "bounds"),
        (
            SimpleNamespace(segments=[{"label": "intro", "start": float("nan"), "end": 4.0}]),
            "bounds",
        ),
        (
            SimpleNamespace(segments=[{"label": "intro", "start": 0.0, "end": float("inf")}]),
            "bounds",
        ),
        (
            SimpleNamespace(
                segments=[{"label": "intro", "start": 0.0, "end": 4.0, "confidence": float("nan")}]
            ),
            "confidence",
        ),
        (
            SimpleNamespace(
                segments=[{"label": "intro", "start": 0.0, "end": 4.0, "confidence": True}]
            ),
            "confidence",
        ),
        (
            SimpleNamespace(segments=[{"label": "bogus_label", "start": 0.0, "end": 4.0}]),
            "label",
        ),
    ],
)
def test_allin1_adapter_rejects_malformed_results_with_audio_processing_error(
    tmp_path: Path, bad_result: object, match: str
) -> None:
    """Malformed allin1 payloads (empty list, bool/NaN/Inf bounds or confidence) fail cleanly."""
    grid = _build_steady_beat_grid(num_bars=4, bpm=120.0, sample_rate_hz=48_000)
    wav_path = tmp_path / "stem.wav"
    soundfile.write(str(wav_path), np.zeros((1_024, 2), dtype=np.float32), 48_000)
    stem_paths = dict.fromkeys(REQUIRED_PHRASE_STEMS, wav_path)

    def bad_analyze(
        paths: Path,
        *,
        demix_dir: Path,
        keep_byproducts: bool = False,
        model: str = "harmonix-all",
    ) -> object:
        del paths, demix_dir, keep_byproducts, model
        return bad_result

    segmenter = AllInOnePhraseSegmenter(
        backend=PhraseBackend.ALLIN1,
        allin1_module=SimpleNamespace(analyze=bad_analyze),
    )
    with pytest.raises(AudioProcessingError, match=match):
        segmenter.segment_phrases(stem_paths, grid)


def test_c5_allin1_default_htdemucs_subdir_demucs_guard_and_spec_dir_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C-5: Default htdemucs subdir, runtime Demucs guard, isolated spec_dir, & subdir cleanup."""
    from mashup_studio.phrase_align import decode_phrase_activations

    del decode_phrase_activations
    sr = 48_000
    grid = _build_steady_beat_grid(num_bars=4, bpm=120.0, sample_rate_hz=sr)
    wav_path = tmp_path / "stem.wav"
    soundfile.write(str(wav_path), np.zeros((grid.total_frames, 2), dtype=np.float32), sr)
    stem_paths = dict.fromkeys(REQUIRED_PHRASE_STEMS, wav_path)

    work_cwd = tmp_path / "cwd"
    work_cwd.mkdir()
    monkeypatch.chdir(work_cwd)

    demix_root = tmp_path / "shared_demix"
    seen_keep_byproducts: list[bool] = []
    demucs_was_called = False

    def real_demix_would_violate(*_args: object, **_kwargs: object) -> list[Path]:
        nonlocal demucs_was_called
        demucs_was_called = True
        return []

    fake_mod = SimpleNamespace(demix=real_demix_would_violate)

    # 1. analyze() WITHOUT spec_dir param -> keep_byproducts must be False, demix guard active
    def analyze_no_spec(
        paths: Path,
        *,
        demix_dir: Path,
        keep_byproducts: bool = True,
        model: str = "harmonix-all",
    ) -> SimpleNamespace:
        del model
        seen_keep_byproducts.append(keep_byproducts)
        # Calling fake_mod.demix on the staged track succeeds via Track-B guard without real Demucs
        resolved = fake_mod.demix([paths], demix_dir)
        assert resolved == [demix_dir / "htdemucs" / paths.stem]
        assert not demucs_was_called
        return SimpleNamespace(
            segments=[SimpleNamespace(label="intro", start=0.0, end=8.0, confidence=0.9)]
        )

    fake_mod.analyze = analyze_no_spec
    seg = AllInOnePhraseSegmenter(
        backend=PhraseBackend.ALLIN1,
        allin1_demix_root=demix_root,
        allin1_module=fake_mod,
    )
    phrases = seg.segment_phrases(stem_paths, grid)
    assert len(phrases) == 1
    assert seen_keep_byproducts == [False]
    assert not (work_cwd / "spec").exists()
    # Both _mix_inputs and empty htdemucs subdir are cleaned up cleanly
    assert not (demix_root / "_mix_inputs").exists()
    assert not (demix_root / "htdemucs").exists()

    # 2. If allin1 attempts to demix an unstaged track path, guard raises LicenseComplianceError!
    def analyze_triggers_demucs(
        paths: Path,
        *,
        demix_dir: Path,
        keep_byproducts: bool = False,
        model: str = "harmonix-all",
    ) -> SimpleNamespace:
        del paths, keep_byproducts, model
        fake_mod.demix([tmp_path / "unstaged_track.wav"], demix_dir)
        return SimpleNamespace(segments=[])

    fake_mod.analyze = analyze_triggers_demucs
    with pytest.raises(LicenseComplianceError, match="Demucs"):
        seg.segment_phrases(stem_paths, grid)
    assert not demucs_was_called
    # Original demix attribute is cleanly restored after context exit
    assert fake_mod.demix is real_demix_would_violate


def test_m8_snap_phrases_leading_silence_bar0_and_zero_time_downbeat() -> None:
    """M-8: Leading silence before bar_index=0 downbeat never emits bar_count==0 or crashes."""
    sr = 48_000
    # Case 1: Leading silence before bar_index=0 downbeat at t=0.5 s (frame 24_000)
    dbs_bar0 = tuple(
        BeatMarker(
            time_seconds=0.5 + 2.0 * i,
            sample_frame=round((0.5 + 2.0 * i) * sr),
            beat_in_bar=1,
            bar_index=i,
            is_downbeat=True,
            confidence=0.95,
        )
        for i in range(4)
    )
    grid_bar0 = BeatGrid(
        sample_rate_hz=sr,
        total_frames=round(8.5 * sr),
        nominal_bpm=120.0,
        beats=dbs_bar0,
        beats_per_bar=4,
        first_downbeat_frame=dbs_bar0[0].sample_frame,
    )
    raw = (
        RawPhrasePrediction(PhraseLabel.INTRO, 0.0, 2.5, 0.9),
        RawPhrasePrediction(PhraseLabel.CHORUS, 2.5, 8.5, 0.95),
    )
    snapped = snap_phrases_to_downbeats(raw, grid_bar0)
    _assert_phrase_and_track_invariants(snapped, grid_bar0)
    assert all(p.bar_count >= 1 for p in snapped)

    # Case 2: first_db has time_seconds=0.0 but sample_frame=10 (> 0) -> no end_seconds <= start
    dbs_zero_t = (
        BeatMarker(
            time_seconds=0.0,
            sample_frame=10,
            beat_in_bar=1,
            bar_index=1,
            is_downbeat=True,
            confidence=0.95,
        ),
        BeatMarker(
            time_seconds=2.0,
            sample_frame=2 * sr,
            beat_in_bar=1,
            bar_index=2,
            is_downbeat=True,
            confidence=0.95,
        ),
    )
    grid_zero_t = BeatGrid(
        sample_rate_hz=sr,
        total_frames=4 * sr,
        nominal_bpm=120.0,
        beats=dbs_zero_t,
        beats_per_bar=4,
        first_downbeat_frame=10,
    )
    snapped_zt = snap_phrases_to_downbeats(
        (
            RawPhrasePrediction(PhraseLabel.INTRO, 0.0, 2.0, 0.9),
            RawPhrasePrediction(PhraseLabel.VERSE, 2.0, 4.0, 0.9),
        ),
        grid_zero_t,
    )
    _assert_phrase_and_track_invariants(snapped_zt, grid_zero_t)


def test_m9_load_stem_audio_rejects_ambiguous_f32_and_disambiguates(tmp_path: Path) -> None:
    """M-9: Raw .f32 with even sample count rejects ambiguous channel count unless disambiguated."""
    n_frames = 1_024
    stereo = np.full((n_frames, 2), 0.25, dtype=np.float32)
    f32_path = tmp_path / "ambiguous.f32"
    write_stem_memmap(f32_path, stereo)

    # Ambiguous without memmap_channels or expected_frames -> CacheIntegrityError
    with pytest.raises(CacheIntegrityError, match="ambiguous"):
        load_stem_audio(f32_path, sample_rate_hz=48_000)

    # Disambiguated via expected_frames -> (n_frames, 2)
    loaded_stereo = load_stem_audio(f32_path, sample_rate_hz=48_000, expected_frames=n_frames)
    assert loaded_stereo.shape == (n_frames, 2)

    # Disambiguated via explicit memmap_channels=1 -> (2 * n_frames, 1)
    loaded_mono = load_stem_audio(f32_path, sample_rate_hz=48_000, memmap_channels=1)
    assert loaded_mono.shape == (n_frames * 2, 1)


def test_l2_decode_phrase_activations_square_matrix_preserves_canonical_t_by_c() -> None:
    """L-2: Square (C, C) label_scores preserves canonical (T, C) layout unless flagged (C, T)."""
    from mashup_studio.phrase_align import decode_phrase_activations

    n_classes = len(ALLIN1_FUNCTIONAL_LABELS)  # 10
    # Row t peaks strongly at class t % 2 (intro vs chorus), distinct from transpose
    scores = np.full((n_classes, n_classes), -5.0, dtype=np.float32)
    intro_idx = ALLIN1_FUNCTIONAL_LABELS.index(PhraseLabel.INTRO)
    chorus_idx = ALLIN1_FUNCTIONAL_LABELS.index(PhraseLabel.CHORUS)
    scores[:5, intro_idx] = 8.0
    scores[5:, chorus_idx] = 8.0
    boundary = np.full(n_classes, -10.0, dtype=np.float32)
    boundary[5] = 10.0

    # Default (labels_channels_first=None) must keep (T, C) without transposing square matrix!
    act_tc = PhraseActivations(
        boundary_scores=boundary,
        label_scores=scores,
        fps=1.0,
        scores_are_logits=True,
    )
    preds_tc = decode_phrase_activations(act_tc, duration_seconds=float(n_classes))
    assert [p.label for p in preds_tc] == [PhraseLabel.INTRO, PhraseLabel.CHORUS]

    # Explicit labels_channels_first=True transposes (C, T) -> (T, C) cleanly
    act_ct = PhraseActivations(
        boundary_scores=boundary,
        label_scores=scores.T.copy(),
        fps=1.0,
        scores_are_logits=True,
        labels_channels_first=True,
    )
    preds_ct = decode_phrase_activations(act_ct, duration_seconds=float(n_classes))
    assert [p.label for p in preds_ct] == [PhraseLabel.INTRO, PhraseLabel.CHORUS]


def test_b_pa_1_extract_single_stem_100fps_spec_handles_1d_mono_and_invalid_inputs() -> None:
    """B-PA-1: _extract_single_stem_100fps_spec accepts 1D mono arrays and rejects bad shapes."""
    from mashup_studio.phrase_align import _extract_single_stem_100fps_spec

    sr = ALLIN1_SAMPLE_RATE_HZ
    t = np.arange(sr // 2, dtype=np.float64) / float(sr)
    mono_1d = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    mono_2d = mono_1d[:, np.newaxis]

    spec_1d = _extract_single_stem_100fps_spec(mono_1d, sr)
    spec_2d = _extract_single_stem_100fps_spec(mono_2d, sr)
    assert spec_1d.ndim == 2
    assert spec_1d.shape == spec_2d.shape
    assert spec_1d.shape[1] == ALLIN1_N_BINS
    np.testing.assert_allclose(spec_1d, spec_2d, atol=1e-6)

    # Works end-to-end through extract_four_stem_100fps_spectrograms with 1D mono stems
    four_spec = extract_four_stem_100fps_spectrograms(
        dict.fromkeys(REQUIRED_PHRASE_STEMS, mono_1d),
        sample_rate_hz=sr,
    )
    assert four_spec.shape == (4, spec_1d.shape[0], ALLIN1_N_BINS)

    # Reject empty, 3D, non-floating, and non-finite arrays cleanly with AudioProcessingError
    with pytest.raises(AudioProcessingError):
        _extract_single_stem_100fps_spec(np.zeros(0, dtype=np.float32), sr)
    with pytest.raises(AudioProcessingError):
        _extract_single_stem_100fps_spec(np.zeros((0, 2), dtype=np.float32), sr)
    with pytest.raises(AudioProcessingError):
        _extract_single_stem_100fps_spec(np.zeros((8, 2, 2), dtype=np.float32), sr)
    with pytest.raises(AudioProcessingError):
        _extract_single_stem_100fps_spec(
            np.array([np.nan, 0.0, 0.1], dtype=np.float32),
            sr,
        )


def test_p2_b_7_single_output_onnx_sets_labels_channels_first_when_t_equals_c() -> None:
    """P2-B-7: Single-output ONNX sets labels_channels_first so T == n_classes decodes cleanly."""
    from typing import Any

    from mashup_studio.phrase_align import _run_onnx_phrase_inference, decode_phrase_activations

    n_classes = len(ALLIN1_FUNCTIONAL_LABELS)
    n_frames = n_classes  # Ambiguous square T == C case!
    intro_idx = ALLIN1_FUNCTIONAL_LABELS.index(PhraseLabel.INTRO)
    chorus_idx = ALLIN1_FUNCTIONAL_LABELS.index(PhraseLabel.CHORUS)

    scores_tc = np.full((n_frames, n_classes), -10.0, dtype=np.float32)
    scores_tc[:5, intro_idx] = 10.0
    scores_tc[5:, chorus_idx] = 10.0
    boundary = np.full(n_frames, -10.0, dtype=np.float32)
    boundary[5] = 10.0

    # (1, T, 1 + C) -> labels_channels_first=False
    combined_tf = np.concatenate([boundary[:, np.newaxis], scores_tc], axis=1)[np.newaxis, :, :]
    # (1, 1 + C, T) -> labels_channels_first=True
    combined_cf = np.concatenate([boundary[np.newaxis, :], scores_tc.T], axis=0)[np.newaxis, :, :]

    specs = np.zeros((4, n_frames, ALLIN1_N_BINS), dtype=np.float32)

    class _FakeSession:
        def __init__(self, out: NDArray[np.float32]) -> None:
            self._out = out

        def get_inputs(self) -> list[object]:
            return [SimpleNamespace(name="spec", shape=(1, 4, "T", ALLIN1_N_BINS))]

        def get_outputs(self) -> list[object]:
            return [SimpleNamespace(name="combined", shape=self._out.shape)]

        def run(
            self,
            _output_names: object,
            _inputs: dict[str, NDArray[np.float32]],
        ) -> list[NDArray[np.float32]]:
            return [self._out]

    fake_handle_tf: Any = SimpleNamespace(session=_FakeSession(combined_tf))
    act_tf = _run_onnx_phrase_inference(
        fake_handle_tf,
        specs,
        class_labels=ALLIN1_FUNCTIONAL_LABELS,
        scores_are_logits=True,
    )
    assert act_tf.labels_channels_first is False
    preds_tf = decode_phrase_activations(
        PhraseActivations(
            boundary_scores=act_tf.boundary_scores,
            label_scores=act_tf.label_scores,
            fps=1.0,
            class_labels=act_tf.class_labels,
            scores_are_logits=True,
            labels_channels_first=act_tf.labels_channels_first,
        ),
        duration_seconds=float(n_frames),
    )
    assert [p.label for p in preds_tf] == [PhraseLabel.INTRO, PhraseLabel.CHORUS]

    fake_handle_cf: Any = SimpleNamespace(session=_FakeSession(combined_cf))
    act_cf = _run_onnx_phrase_inference(
        fake_handle_cf,
        specs,
        class_labels=ALLIN1_FUNCTIONAL_LABELS,
        scores_are_logits=True,
    )
    assert act_cf.labels_channels_first is True
    preds_cf = decode_phrase_activations(
        PhraseActivations(
            boundary_scores=act_cf.boundary_scores,
            label_scores=act_cf.label_scores,
            fps=1.0,
            class_labels=act_cf.class_labels,
            scores_are_logits=True,
            labels_channels_first=act_cf.labels_channels_first,
        ),
        duration_seconds=float(n_frames),
    )
    assert [p.label for p in preds_cf] == [PhraseLabel.INTRO, PhraseLabel.CHORUS]

    # Pass-3: square single-output case (n_frames == 1 + n_classes) disambiguated via output_metas
    sq_frames = 1 + n_classes
    sq_boundary = np.full(sq_frames, -10.0, dtype=np.float32)
    sq_boundary[5] = 10.0
    sq_scores_tc = np.full((sq_frames, n_classes), -10.0, dtype=np.float32)
    sq_scores_tc[:5, intro_idx] = 10.0
    sq_scores_tc[5:, chorus_idx] = 10.0
    sq_combined_cf = np.concatenate([sq_boundary[np.newaxis, :], sq_scores_tc.T], axis=0)[
        np.newaxis, :, :
    ]
    sq_specs = np.zeros((4, sq_frames, ALLIN1_N_BINS), dtype=np.float32)

    class _FakeSquareCfSession(_FakeSession):
        def get_outputs(self) -> list[object]:
            return [SimpleNamespace(name="combined", shape=(1, 1 + n_classes, "T"))]

    fake_handle_sq_cf: Any = SimpleNamespace(session=_FakeSquareCfSession(sq_combined_cf))
    act_sq_cf = _run_onnx_phrase_inference(
        fake_handle_sq_cf,
        sq_specs,
        class_labels=ALLIN1_FUNCTIONAL_LABELS,
        scores_are_logits=True,
    )
    assert act_sq_cf.labels_channels_first is True
    assert float(act_sq_cf.boundary_scores[5]) == pytest.approx(10.0)
