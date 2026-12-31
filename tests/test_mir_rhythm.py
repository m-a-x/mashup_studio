"""Comprehensive verification tests for rhythm MIR decoding, beat tracking, and grid ops."""

from __future__ import annotations

import hashlib
import importlib
import math
import struct
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import onnxruntime as ort
import pytest
import soundfile

from mashup_studio.contracts import (
    MAX_BPM,
    MIN_BPM,
    AudioProcessingError,
    BeatGrid,
    BeatMarker,
    BeatTracker,
    BpmRangePreset,
    CacheIntegrityError,
    ContractValidationError,
    LicenseComplianceError,
    ModelCheckpointRef,
    ModelLicenseTier,
)
from mashup_studio.mir_rhythm import (
    BEAT_THIS_CHECKPOINTS,
    BEAT_THIS_F_MAX_HZ,
    BEAT_THIS_F_MIN_HZ,
    BEAT_THIS_FINAL0_CHECKPOINT,
    BEAT_THIS_FPS,
    BEAT_THIS_HOP_LENGTH,
    BEAT_THIS_LOG_MULTIPLIER,
    BEAT_THIS_MODEL_SPECS,
    BEAT_THIS_N_FFT,
    BEAT_THIS_N_MELS,
    BEAT_THIS_SAMPLE_RATE_HZ,
    BEAT_THIS_SMALL0_CHECKPOINT,
    BeatActivations,
    BeatThisBackend,
    BeatThisTracker,
    BeatThisVariant,
    DecodedBeatEvents,
    GridMultiplier,
    apply_grid_multiplier,
    build_beat_grid_from_events,
    compute_file_sha256,
    create_onnx_inference_session,
    decode_audio_file,
    decode_beat_activations,
    estimate_dsp_beat_activations,
    extract_beat_this_log_mel,
    fold_beat_grid_to_preset,
    fold_bpm_to_preset,
    resample_audio,
    select_onnx_providers,
    slaney_mel_filterbank,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Pure-Python Minimal ONNX Protobuf Builder (Zero External Downloads/Mocks)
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
    parts.append(_pb_field_varint(2, 1))  # TensorProto.FLOAT = 1
    parts.append(_pb_field_str(8, name))
    parts.append(_pb_field_bytes(9, arr.tobytes()))
    return b"".join(parts)


def _onnx_tensor_i64(name: str, array: NDArray[np.int64]) -> bytes:
    arr = np.ascontiguousarray(array, dtype="<i8")
    parts = [_pb_field_varint(1, int(dim)) for dim in arr.shape]
    parts.append(_pb_field_varint(2, 7))  # TensorProto.INT64 = 7
    parts.append(_pb_field_str(8, name))
    parts.append(_pb_field_bytes(9, arr.tobytes()))
    return b"".join(parts)


def _onnx_attr_int(name: str, value: int) -> bytes:
    return (
        _pb_field_str(1, name)
        + _pb_field_varint(3, value)
        + _pb_field_varint(20, 2)  # AttributeProto.INT = 2
    )


def _onnx_attr_ints(name: str, values: Sequence[int]) -> bytes:
    return (
        _pb_field_str(1, name)
        + b"".join(_pb_field_varint(8, v) for v in values)
        + _pb_field_varint(20, 7)  # AttributeProto.INTS = 7 (field 8 = repeated int64 ints)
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


def _build_real_beat_this_onnx_bytes(
    *,
    single_output: bool = False,
    keep_3d_outputs: bool = False,
    reverse_output_order: bool = False,
    output_names: tuple[str, str] = ("beat", "downbeat"),
) -> bytes:
    """Build a valid ONNX (IR 8, opset 13) temporal onset Conv1d model for log-mel (1, T, 128).

    Channel 0 computes broadband temporal spectral flux (beat logits); channel 1 computes
    low-frequency kick/bass temporal flux (downbeat logits). Runs natively inside
    ``onnxruntime.InferenceSession``.
    """
    weights = np.zeros((2, BEAT_THIS_N_MELS, 3), dtype=np.float32)
    # Channel 0 (beat): temporal difference mel[t] - mel[t-1] averaged across all 128 mel bins
    weights[0, :, 0] = -8.0 / BEAT_THIS_N_MELS
    weights[0, :, 1] = +8.0 / BEAT_THIS_N_MELS
    # Channel 1 (downbeat): instantaneous sub-bass energy (bins 0..6) minus high-band energy
    weights[1, :7, 1] = +6.0 / 7.0
    weights[1, 64:, 1] = -6.0 / 64.0
    bias = np.array([-3.0, -8.5], dtype=np.float32)

    initializers = [
        _onnx_tensor_f32("W_onset", weights),
        _onnx_tensor_f32("b_onset", bias),
    ]
    nodes = [
        _onnx_node(
            "Transpose",
            ["spect"],
            ["spect_nct"],
            "transpose_in",
            [_onnx_attr_ints("perm", [0, 2, 1])],
        ),
        _onnx_node(
            "Conv",
            ["spect_nct", "W_onset", "b_onset"],
            ["logits_nct"],
            "conv_onset",
            [_onnx_attr_ints("pads", [1, 1])],
        ),
    ]

    if single_output:
        nodes.append(
            _onnx_node(
                "Transpose",
                ["logits_nct"],
                ["logits"],
                "transpose_out",
                [_onnx_attr_ints("perm", [0, 2, 1])],
            )
        )
        outputs = [_onnx_value_info("logits", [1, "time", 2])]
    else:
        beat_name, db_name = output_names
        if keep_3d_outputs:
            idx_beat_arr = np.array([0], dtype=np.int64)
            idx_db_arr = np.array([1], dtype=np.int64)
            out_dims: list[int | str] = [1, 1, "time"]
        else:
            idx_beat_arr = np.array(0, dtype=np.int64)
            idx_db_arr = np.array(1, dtype=np.int64)
            out_dims = [1, "time"]

        initializers.append(_onnx_tensor_i64("idx_beat", idx_beat_arr))
        initializers.append(_onnx_tensor_i64("idx_downbeat", idx_db_arr))
        nodes.append(
            _onnx_node(
                "Gather",
                ["logits_nct", "idx_beat"],
                [beat_name],
                "gather_beat",
                [_onnx_attr_int("axis", 1)],
            )
        )
        nodes.append(
            _onnx_node(
                "Gather",
                ["logits_nct", "idx_downbeat"],
                [db_name],
                "gather_downbeat",
                [_onnx_attr_int("axis", 1)],
            )
        )
        beat_info = _onnx_value_info(beat_name, out_dims)
        db_info = _onnx_value_info(db_name, out_dims)
        outputs = [db_info, beat_info] if reverse_output_order else [beat_info, db_info]

    graph_parts = [_pb_field_bytes(1, node) for node in nodes]
    graph_parts.append(_pb_field_str(2, "beat_this_onset_graph"))
    graph_parts.extend(_pb_field_bytes(5, init) for init in initializers)
    graph_parts.append(_pb_field_bytes(11, _onnx_value_info("spect", [1, "time", 128])))
    graph_parts.extend(_pb_field_bytes(12, out) for out in outputs)
    graph_proto = b"".join(graph_parts)

    opset_import = _pb_field_str(1, "") + _pb_field_varint(2, 13)
    return (
        _pb_field_varint(1, 8)  # ir_version = 8
        + _pb_field_bytes(7, graph_proto)
        + _pb_field_bytes(8, opset_import)
    )


def _build_invalid_graph_onnx_bytes() -> bytes:
    """Build a valid protobuf ModelProto with an unknown operator to trigger real InvalidGraph."""
    bad_node = _onnx_node("NonExistentBeatThisOp", ["spect"], ["beat"], "bad_node")
    graph_proto = (
        _pb_field_bytes(1, bad_node)
        + _pb_field_str(2, "broken_graph")
        + _pb_field_bytes(11, _onnx_value_info("spect", [1, "time", 128]))
        + _pb_field_bytes(12, _onnx_value_info("beat", [1, "time"]))
    )
    opset_import = _pb_field_str(1, "") + _pb_field_varint(2, 13)
    return (
        _pb_field_varint(1, 8) + _pb_field_bytes(7, graph_proto) + _pb_field_bytes(8, opset_import)
    )


# ---------------------------------------------------------------------------
# Deterministic Synthetic Audio Helpers
# ---------------------------------------------------------------------------


def _synthesize_drum_hit(
    sample_rate_hz: int,
    *,
    kind: str,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    length = round(0.09 * sample_rate_hz)
    t = np.arange(length, dtype=np.float64) / sample_rate_hz
    if kind == "downbeat":
        # Heavy sub-kick pitch sweep (140 Hz -> 52 Hz) + crisp click attack
        freq = 52.0 + 88.0 * np.exp(-t * 40.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate_hz
        kick = 0.95 * np.sin(phase) * np.exp(-t * 18.0)
        click = 0.35 * np.sin(2.0 * np.pi * 2_400.0 * t) * np.exp(-t * 90.0)
        return kick + click
    if kind == "beat":
        # Crisp mid-high snare/clap hit (minimal sub-bass energy)
        body = 0.45 * np.sin(2.0 * np.pi * 950.0 * t) * np.exp(-t * 38.0)
        noise = 0.35 * rng.standard_normal(length) * np.exp(-t * 55.0)
        return body + noise
    # High-frequency hi-hat pickup hit (zero sub-bass)
    hat = 0.40 * np.sin(2.0 * np.pi * 6_200.0 * t) * np.exp(-t * 75.0)
    shimmer = 0.25 * rng.standard_normal(length) * np.exp(-t * 85.0)
    return hat + shimmer


def _synthesize_beat_track(
    beat_times_seconds: Sequence[float],
    downbeat_indices: set[int],
    *,
    sample_rate_hz: int = 48_000,
    duration_seconds: float,
    pickup_indices: set[int] | None = None,
    stereo: bool = True,
) -> NDArray[np.float32]:
    total_frames = round(duration_seconds * sample_rate_hz)
    signal = np.zeros(total_frames, dtype=np.float64)
    rng = np.random.default_rng(42)
    pickups = set() if pickup_indices is None else pickup_indices

    for idx, t_sec in enumerate(beat_times_seconds):
        start = round(t_sec * sample_rate_hz)
        if start < 0 or start >= total_frames:
            continue
        if idx in downbeat_indices:
            hit = _synthesize_drum_hit(sample_rate_hz, kind="downbeat", rng=rng)
        elif idx in pickups:
            hit = _synthesize_drum_hit(sample_rate_hz, kind="pickup", rng=rng)
        else:
            hit = _synthesize_drum_hit(sample_rate_hz, kind="beat", rng=rng)
        end = min(total_frames, start + hit.shape[0])
        signal[start:end] += hit[: end - start]

    peak = float(np.max(np.abs(signal)))
    if peak > 0.95:
        signal = signal * (0.95 / peak)

    mono = signal.astype(np.float32)
    if stereo:
        return np.ascontiguousarray(np.stack([mono, mono], axis=1), dtype=np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _measure_dominant_freq_hz(signal_1d: NDArray[np.float32], sample_rate_hz: int) -> float:
    trim = min(sample_rate_hz // 10, signal_1d.shape[0] // 8)
    seg = signal_1d[trim : signal_1d.shape[0] - trim].astype(np.float64)
    nfft = 1 << math.ceil(math.log2(max(256, seg.shape[0] * 4)))
    mag = np.abs(np.fft.rfft(seg * np.hanning(seg.shape[0]), n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sample_rate_hz)
    peak_idx = int(np.argmax(mag[1:])) + 1
    return float(freqs[peak_idx])


def _assert_beat_grid_invariants(grid: BeatGrid) -> None:
    """Re-verify every frozen BeatGrid contract invariant explicitly."""
    assert grid.sample_rate_hz in (44_100, 48_000)
    assert grid.total_frames > 0
    assert MIN_BPM <= grid.nominal_bpm <= MAX_BPM
    assert 1 <= grid.beats_per_bar <= 16
    assert 0 <= grid.first_downbeat_frame < grid.total_frames

    prev_time = -1.0
    prev_frame = -1
    prev_bar = -1
    first_db_frame: int | None = None
    for beat in grid.beats:
        assert beat.time_seconds > prev_time
        assert 0 <= beat.sample_frame < grid.total_frames
        assert beat.sample_frame > prev_frame
        assert 1 <= beat.beat_in_bar <= grid.beats_per_bar
        assert beat.bar_index >= prev_bar
        assert beat.is_downbeat == (beat.beat_in_bar == 1)
        assert 0.0 <= beat.confidence <= 1.0
        if beat.is_downbeat and first_db_frame is None:
            first_db_frame = beat.sample_frame
        prev_time = beat.time_seconds
        prev_frame = beat.sample_frame
        prev_bar = beat.bar_index

    if first_db_frame is not None:
        assert grid.first_downbeat_frame == first_db_frame


# ---------------------------------------------------------------------------
# 1. Sample-Exact soundfile Decoding & Resampling Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("extension", "subtype", "src_sr", "target_sr", "channels"),
    [
        (".wav", "PCM_16", 44_100, 44_100, 1),
        (".wav", "FLOAT", 48_000, 48_000, 2),
        (".flac", "PCM_24", 44_100, 48_000, 2),
        (".ogg", "VORBIS", 48_000, 44_100, 2),
        (".wav", "PCM_16", 22_050, 44_100, 1),
        (".wav", "PCM_16", 22_050, 48_000, 2),
        (".flac", "PCM_16", 96_000, 48_000, 2),
        (".wav", "PCM_16", 96_000, 44_100, 1),
    ],
)
def test_decode_audio_file_formats_rates_and_exact_metadata(
    tmp_path: Path,
    extension: str,
    subtype: str,
    src_sr: int,
    target_sr: int,
    channels: int,
) -> None:
    duration_s = 1.0
    src_frames = round(src_sr * duration_s)
    t = np.arange(src_frames, dtype=np.float64) / src_sr
    tone = 0.5 * np.sin(2.0 * np.pi * 1_000.0 * t)
    if channels == 2:
        data = np.stack([tone, 0.25 * np.sin(2.0 * np.pi * 1_000.0 * t)], axis=1).astype(np.float32)
    else:
        data = tone.astype(np.float32)

    file_path = tmp_path / f"sample_{src_sr}_{channels}ch{extension}"
    soundfile.write(str(file_path), data, src_sr, subtype=subtype)

    expected_sha256 = hashlib.sha256(file_path.read_bytes()).hexdigest()
    decoded = decode_audio_file(file_path, target_sample_rate_hz=target_sr, block_frames=2_048)

    assert decoded.sample_rate_hz == target_sr
    assert decoded.source_sample_rate_hz == src_sr
    assert decoded.channels == channels
    assert decoded.audio.dtype == np.float32
    assert decoded.audio.flags.c_contiguous
    assert decoded.audio.ndim == 2
    assert decoded.audio.shape == (decoded.total_frames, channels)
    assert np.all(np.isfinite(decoded.audio))
    assert decoded.source_sha256 == expected_sha256
    assert decoded.duration_seconds == pytest.approx(decoded.total_frames / target_sr, abs=1e-12)
    assert abs(decoded.duration_seconds - duration_s) < 0.015

    # Verify spectral frequency accuracy after decoding and resampling
    measured_hz = _measure_dominant_freq_hz(decoded.audio[:, 0], target_sr)
    assert abs(measured_hz - 1_000.0) < 2.0

    if src_sr == target_sr and extension != ".ogg":
        assert decoded.source_frames == src_frames
        assert decoded.total_frames == src_frames


def test_decode_audio_file_never_trusts_compressed_vbr_mp3_header_frame_count(
    tmp_path: Path,
) -> None:
    """VBR MP3 whose Xing header over-reports frames must decode exact streamed frame count."""
    sr = 48_000
    rng = np.random.default_rng(0)
    signal = np.concatenate(
        [
            0.45 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr, dtype=np.float64) / sr),
            0.35 * rng.standard_normal(sr),
        ]
    ).astype(np.float32)

    mp3_path = tmp_path / "vbr_bad_xing.mp3"
    soundfile.write(str(mp3_path), signal, sr, bitrate_mode="VARIABLE")
    raw = bytearray(mp3_path.read_bytes())
    xing_pos = raw.index(b"Xing")
    # Patch Xing MPEG frame count (field after 4-byte 'Xing' + 4-byte flags) to 500 frames (~12s)
    struct.pack_into(">I", raw, xing_pos + 8, 500)
    mp3_path.write_bytes(bytes(raw))

    # Compressed header metadata reports the inflated ~574k-frame estimate
    header_info = soundfile.info(str(mp3_path))
    assert header_info.frames > 500_000

    # Streaming decode ignores header_info.frames and returns exact ~2s decoded frame count
    decoded = decode_audio_file(mp3_path, target_sample_rate_hz=48_000, block_frames=1_024)
    assert decoded.source_format == "MP3"
    assert decoded.source_frames < 110_000
    assert decoded.source_frames > 90_000
    assert decoded.source_frames != header_info.frames
    assert decoded.total_frames == decoded.source_frames
    assert decoded.audio.shape == (decoded.total_frames, 1)
    assert decoded.duration_seconds == pytest.approx(decoded.total_frames / sr, abs=1e-9)


def test_resample_audio_non_standard_prime_rate_fallback() -> None:
    src_sr = 44_101  # coprime with 48_000 -> exceeds polyphase factor cap
    t = np.arange(src_sr, dtype=np.float64) / src_sr
    audio = (0.5 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)[:, np.newaxis]
    resampled = resample_audio(audio, src_sr, 48_000)

    assert resampled.dtype == np.float32
    assert resampled.shape == (48_000, 1)
    assert np.all(np.isfinite(resampled))
    assert abs(_measure_dominant_freq_hz(resampled[:, 0], 48_000) - 880.0) < 2.0


def test_decode_audio_file_error_paths(tmp_path: Path) -> None:
    valid_wav = tmp_path / "valid.wav"
    soundfile.write(str(valid_wav), np.zeros((1_024, 2), dtype=np.float32), 48_000)

    # Unsupported target sample rates
    for bad_sr in (22_050, 96_000, 0, -48_000):
        with pytest.raises(AudioProcessingError, match="sample_rate_hz"):
            decode_audio_file(valid_wav, target_sample_rate_hz=bad_sr)
    with pytest.raises(AudioProcessingError, match="sample_rate_hz"):
        decode_audio_file(valid_wav, target_sample_rate_hz=True)

    # Missing file and directory path
    with pytest.raises(AudioProcessingError, match="does not exist"):
        decode_audio_file(tmp_path / "missing.wav")
    with pytest.raises(AudioProcessingError, match="does not exist"):
        decode_audio_file(tmp_path)

    # Corrupt non-audio bytes
    corrupt_path = tmp_path / "not_audio.wav"
    corrupt_path.write_bytes(b"definitely not a valid wav file")
    with pytest.raises(AudioProcessingError, match="Failed to decode"):
        decode_audio_file(corrupt_path)

    # Zero-frame WAV file
    empty_wav = tmp_path / "empty.wav"
    soundfile.write(str(empty_wav), np.zeros((0, 2), dtype=np.float32), 48_000)
    with pytest.raises(AudioProcessingError, match="zero frames"):
        decode_audio_file(empty_wav)

    # Non-finite float WAV samples
    nan_wav = tmp_path / "nan.wav"
    bad_samples = np.array([[0.0, float("nan")], [0.1, 0.2]], dtype=np.float32)
    soundfile.write(str(nan_wav), bad_samples, 48_000, subtype="FLOAT")
    with pytest.raises(AudioProcessingError, match="NaN or infinite"):
        decode_audio_file(nan_wav)

    # Invalid block_frames
    with pytest.raises(AudioProcessingError, match="block_frames"):
        decode_audio_file(valid_wav, block_frames=0)


# ---------------------------------------------------------------------------
# 2. CPJKU/beat_this 22,050 Hz / 50 FPS Log-Mel Spectrogram Tests
# ---------------------------------------------------------------------------


def test_beat_this_log_mel_constants_and_slaney_filterbank() -> None:
    assert BEAT_THIS_SAMPLE_RATE_HZ == 22_050
    assert BEAT_THIS_N_FFT == 1_024
    assert BEAT_THIS_HOP_LENGTH == 441
    assert abs(BEAT_THIS_FPS - 50.0) < 1e-12
    assert BEAT_THIS_N_MELS == 128
    assert BEAT_THIS_F_MIN_HZ == 30.0
    assert BEAT_THIS_F_MAX_HZ == 11_000.0
    assert BEAT_THIS_LOG_MULTIPLIER == 1_000.0

    fb = slaney_mel_filterbank()
    assert fb.shape == (513, 128)
    assert np.all(np.isfinite(fb))
    assert np.all(fb >= 0.0)
    # Every single one of the 128 mel bands must have non-zero area (no dead filters)
    assert np.all(np.sum(fb, axis=0) > 0.0)

    # Filter center bins must increase monotonically across frequency
    peak_bins = np.argmax(fb, axis=0)
    assert np.all(np.diff(peak_bins) >= 0)
    assert peak_bins[0] < 5
    assert peak_bins[-1] > 490


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
def test_extract_beat_this_log_mel_50fps_and_spectral_localization(sample_rate_hz: int) -> None:
    duration_s = 2.0
    n_samples = round(sample_rate_hz * duration_s)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate_hz

    low_tone = (0.5 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
    high_tone = (0.5 * np.sin(2.0 * np.pi * 4_000.0 * t)).astype(np.float32)
    stereo_low = np.stack([low_tone, low_tone], axis=1)

    mel_low = extract_beat_this_log_mel(stereo_low, sample_rate_hz)
    mel_high = extract_beat_this_log_mel(high_tone, sample_rate_hz)

    expected_frames = 1 + (round(duration_s * BEAT_THIS_SAMPLE_RATE_HZ) // BEAT_THIS_HOP_LENGTH)
    assert expected_frames == 101  # 2.0 s * 50 FPS + 1 centered frame
    assert mel_low.shape == (expected_frames, 128)
    assert mel_high.shape == (expected_frames, 128)
    assert mel_low.dtype == np.float32
    assert mel_low.flags.c_contiguous
    assert np.all(np.isfinite(mel_low))
    assert np.all(mel_low >= 0.0)

    # Low tone peaks in bass mel bins; high tone peaks in upper mel bins
    low_peak_bin = int(np.argmax(np.mean(mel_low[10:-10], axis=0)))
    high_peak_bin = int(np.argmax(np.mean(mel_high[10:-10], axis=0)))
    assert low_peak_bin < 12
    assert high_peak_bin > 75


def test_extract_beat_this_log_mel_short_signal_and_error_paths() -> None:
    short = np.zeros(128, dtype=np.float32)
    short[32] = 0.8
    mel = extract_beat_this_log_mel(short, 48_000)
    assert mel.ndim == 2
    assert mel.shape[1] == 128
    assert mel.shape[0] >= 1
    assert np.all(np.isfinite(mel))

    with pytest.raises(AudioProcessingError, match="at least one"):
        extract_beat_this_log_mel(np.zeros(0, dtype=np.float32), 48_000)
    with pytest.raises(AudioProcessingError, match="floating-point"):
        extract_beat_this_log_mel(
            cast("NDArray[np.float32]", np.zeros(100, dtype=np.int16)), 48_000
        )
    with pytest.raises(AudioProcessingError, match="NaN or infinite"):
        extract_beat_this_log_mel(np.array([0.0, float("inf")], dtype=np.float32), 48_000)

    # Direct DSP activation validation on empty/invalid log-mel arrays
    empty_acts = estimate_dsp_beat_activations(np.zeros((0, 128), dtype=np.float32))
    assert empty_acts.beat_logits.shape == (0,)
    assert empty_acts.downbeat_logits.shape == (0,)
    with pytest.raises(AudioProcessingError, match="Expected log_mel"):
        estimate_dsp_beat_activations(np.zeros((10, 64), dtype=np.float32))


# ---------------------------------------------------------------------------
# 3. Shift-Tolerant Peak Picking, Pickup Fills, Variable Tempo, No DBN Rigidity
# ---------------------------------------------------------------------------


def test_decode_beat_activations_pickup_fill_and_subframe_deduplication() -> None:
    fps = 50.0
    num_frames = 500  # 10.0 seconds
    beat_logits = np.full(num_frames, -5.0, dtype=np.float32)
    downbeat_logits = np.full(num_frames, -5.0, dtype=np.float32)

    # 2 pickup beats at frames 10, 35 (0.20s, 0.70s), then 4/4 bars starting at frame 60 (1.20s)
    beat_frame_positions = [10, 35, 60, 85, 110, 135, 160, 185, 210, 235, 260]
    for pos in beat_frame_positions:
        beat_logits[pos] = 4.5
        beat_logits[pos - 1] = 1.0
        beat_logits[pos + 1] = 1.0
    # Add a flat-top 2-frame plateau at beat index 2 (frames 60 & 61 -> centroid 60.5)
    beat_logits[61] = 4.5

    # Downbeats on frames 61 (snaps to beat index 2 = Bar 1 Beat 1) and 161 (snaps to beat index 6)
    downbeat_logits[61] = 5.0
    downbeat_logits[161] = 5.0

    activations = BeatActivations(
        beat_logits=beat_logits,
        downbeat_logits=downbeat_logits,
        fps=fps,
    )
    events = decode_beat_activations(activations)
    assert len(events.beat_times_seconds) == len(beat_frame_positions)
    assert events.downbeat_indices == (2, 6)
    # Plateau centroid at frames 60 & 61 -> 60.5 / 50.0 == 1.21 s
    assert events.beat_times_seconds[2] == pytest.approx(60.5 / fps, abs=1e-6)

    grid = build_beat_grid_from_events(
        events,
        sample_rate_hz=48_000,
        total_frames=480_000,
        preset=BpmRangePreset.BPM_70_140,
    )
    _assert_beat_grid_invariants(grid)
    assert grid.nominal_bpm == pytest.approx(120.0, abs=1.0)
    assert grid.beats_per_bar == 4
    # Beats 0 and 1 are pickup beats (bar 0, beat 3 & 4, not downbeats)
    assert grid.beats[0].bar_index == 0
    assert grid.beats[0].beat_in_bar == 3
    assert grid.beats[0].is_downbeat is False
    assert grid.beats[1].bar_index == 0
    assert grid.beats[1].beat_in_bar == 4
    assert grid.beats[1].is_downbeat is False
    # Beat 2 is Bar 1 Beat 1 ("The 1")
    assert grid.beats[2].bar_index == 1
    assert grid.beats[2].beat_in_bar == 1
    assert grid.beats[2].is_downbeat is True
    assert grid.first_downbeat_frame == grid.beats[2].sample_frame
    # Beat 6 is Bar 2 Beat 1
    assert grid.beats[6].bar_index == 2
    assert grid.beats[6].beat_in_bar == 1
    assert grid.beats[6].is_downbeat is True


def test_decode_beat_activations_no_dbn_rigidity_variable_tempo_and_meter_change() -> None:
    """Shift-tolerant decoder tracks variable tempo and 4/4 -> 3/4 meter changes without DBN."""
    fps = 50.0
    # Tempo ramps from 100 BPM (0.60s) down to 0.44s (~136 BPM) + meter switch 4/4 -> 3/4
    ibis = [0.60, 0.58, 0.56, 0.54, 0.52, 0.50, 0.48, 0.46, 0.44, 0.44, 0.44]
    beat_times = [0.20]
    for dt in ibis:
        beat_times.append(beat_times[-1] + dt)
    downbeat_idxs = {0, 4, 8, 11}  # 4-beat bar, 4-beat bar, 3-beat bar

    num_frames = int((beat_times[-1] + 0.5) * fps)
    beat_logits = np.full(num_frames, -6.0, dtype=np.float32)
    db_logits = np.full(num_frames, -6.0, dtype=np.float32)
    for idx, t_sec in enumerate(beat_times):
        f_idx = round(t_sec * fps)
        beat_logits[f_idx] = 5.0
        if idx in downbeat_idxs:
            db_logits[f_idx] = 5.0

    events = decode_beat_activations(
        BeatActivations(beat_logits=beat_logits, downbeat_logits=db_logits, fps=fps)
    )
    assert events.downbeat_indices == (0, 4, 8, 11)
    for decoded_t, true_t in zip(events.beat_times_seconds, beat_times, strict=True):
        assert abs(decoded_t - true_t) < 0.015

    grid = build_beat_grid_from_events(
        events,
        sample_rate_hz=48_000,
        total_frames=round((beat_times[-1] + 0.5) * 48_000),
        preset=BpmRangePreset.BPM_70_140,
    )
    _assert_beat_grid_invariants(grid)
    assert grid.is_variable_tempo is True
    assert [i for i, b in enumerate(grid.beats) if b.is_downbeat] == [0, 4, 8, 11]


# ---------------------------------------------------------------------------
# 4. BeatThisTracker: Protocol, DSP Fallback, Real ONNX small0, & final0 GPU
# ---------------------------------------------------------------------------


def test_beat_this_tracker_protocol_and_track_b_checkpoints() -> None:
    tracker = BeatThisTracker()
    assert isinstance(tracker, BeatTracker)
    assert tracker.variant is BeatThisVariant.SMALL0
    assert tracker.resolved_backend is BeatThisBackend.DSP_FALLBACK

    assert BEAT_THIS_SMALL0_CHECKPOINT.weights_tier is ModelLicenseTier.MIT
    assert BEAT_THIS_FINAL0_CHECKPOINT.weights_tier is ModelLicenseTier.MIT
    assert BEAT_THIS_MODEL_SPECS[BeatThisVariant.SMALL0].approx_size_mb == pytest.approx(8.1)
    assert BEAT_THIS_MODEL_SPECS[BeatThisVariant.FINAL0].approx_size_mb == pytest.approx(78.0)
    for ref in BEAT_THIS_CHECKPOINTS.values():
        ref.assert_track_b_allowed()

    # Non-commercial checkpoints must be rejected under Licensing Track B
    disallowed = ModelCheckpointRef(
        model_id="madmom-dbn-v1",
        filename="madmom.pkl",
        sha256=hashlib.sha256(b"madmom").hexdigest(),
        code_license="BSD-2-Clause",
        weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
    )
    with pytest.raises(LicenseComplianceError):
        BeatThisTracker(checkpoint=disallowed)


def test_beat_this_tracker_dsp_steady_pickup_and_variable_tempo(tmp_path: Path) -> None:
    sr = 48_000
    tracker = BeatThisTracker(backend=BeatThisBackend.DSP_FALLBACK)

    # 1. Steady 120 BPM 4/4 drum groove with 2-beat pickup fill before Bar 1
    beat_times = [0.25 + (0.50 * i) for i in range(18)]  # 2 pickups + 4 full bars
    downbeat_idxs = {2, 6, 10, 14}
    pickup_idxs = {0, 1}
    audio_pickup = _synthesize_beat_track(
        beat_times,
        downbeat_idxs,
        sample_rate_hz=sr,
        duration_seconds=10.0,
        pickup_indices=pickup_idxs,
    )

    grid = tracker.analyze_beats(audio_pickup, sr, preset=BpmRangePreset.BPM_70_140)
    _assert_beat_grid_invariants(grid)
    assert grid.nominal_bpm == pytest.approx(120.0, abs=1.0)
    assert grid.is_variable_tempo is False
    assert len(grid.beats) == len(beat_times)
    # Bar-1 downbeat must land on beat index 2 (1.25 s), AFTER the 2 pickup hits
    assert abs((grid.first_downbeat_frame / sr) - 1.25) < 0.025
    assert grid.beats[0].is_downbeat is False
    assert grid.beats[1].is_downbeat is False
    assert grid.beats[2].is_downbeat is True
    assert grid.beats[2].bar_index == 1
    assert grid.beats[0].beat_in_bar == 3
    assert grid.beats[1].beat_in_bar == 4

    # 2. Variable-tempo drum groove ramping smoothly from 100 BPM (0.60 s) to 133 BPM (0.45 s)
    var_times = [0.25]
    for step in range(15):
        local_ibi = 0.60 - (0.15 * (step / 14.0))
        var_times.append(var_times[-1] + local_ibi)
    var_audio = _synthesize_beat_track(
        var_times,
        {0, 4, 8, 12},
        sample_rate_hz=sr,
        duration_seconds=var_times[-1] + 0.6,
    )
    var_grid = tracker.analyze_beats(var_audio, sr, preset=BpmRangePreset.BPM_70_140)
    _assert_beat_grid_invariants(var_grid)
    assert var_grid.is_variable_tempo is True
    assert len(var_grid.beats) == len(var_times)
    max_err_s = max(
        abs(b.time_seconds - true_t) for b, true_t in zip(var_grid.beats, var_times, strict=True)
    )
    assert max_err_s < 0.025

    # 3. End-to-end analyze_file() from real FLAC file
    flac_path = tmp_path / "groove_120.flac"
    soundfile.write(str(flac_path), audio_pickup, sr, subtype="PCM_24")
    decoded, file_grid = tracker.analyze_file(
        flac_path, target_sample_rate_hz=44_100, preset=BpmRangePreset.BPM_70_140
    )
    assert decoded.sample_rate_hz == 44_100
    assert file_grid.sample_rate_hz == 44_100
    assert file_grid.total_frames == decoded.total_frames
    assert file_grid.nominal_bpm == pytest.approx(120.0, abs=1.0)
    assert abs((file_grid.first_downbeat_frame / 44_100) - 1.25) < 0.025

    # 4. Silent audio returns a valid empty BeatGrid without crashing
    silent_grid = tracker.analyze_beats(np.zeros((sr, 2), dtype=np.float32), sr)
    _assert_beat_grid_invariants(silent_grid)
    assert silent_grid.beats == ()


@pytest.mark.parametrize("single_output", [False, True])
def test_beat_this_tracker_real_small0_onnx_session_end_to_end(
    tmp_path: Path,
    single_output: bool,
) -> None:
    """Execute a genuine ONNX model in onnxruntime.InferenceSession on real drum audio."""
    onnx_bytes = _build_real_beat_this_onnx_bytes(single_output=single_output)
    onnx_path = tmp_path / f"beat_this_small0_{'1out' if single_output else '2out'}.onnx"
    onnx_path.write_bytes(onnx_bytes)
    digest = compute_file_sha256(onnx_path)

    checkpoint = ModelCheckpointRef(
        model_id="cpjku-beat-this-small0",
        filename=onnx_path.name,
        sha256=digest,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
        attribution="CPJKU/beat_this test ONNX graph",
    )

    tracker = BeatThisTracker(
        variant=BeatThisVariant.SMALL0,
        backend=BeatThisBackend.ONNX,
        model_path=onnx_path,
        checkpoint=checkpoint,
        verify_sha256=True,
        prefer_gpu=False,
    )
    assert tracker.resolved_backend is BeatThisBackend.ONNX
    assert "CPUExecutionProvider" in tracker.active_providers
    assert tracker.fell_back_to_cpu is False

    # Synthesize 124 BPM drum groove (Bar 1 downbeat every 4 beats)
    sr = 48_000
    ibi = 60.0 / 124.0
    beat_times = [0.30 + (i * ibi) for i in range(16)]
    audio = _synthesize_beat_track(
        beat_times,
        {0, 4, 8, 12},
        sample_rate_hz=sr,
        duration_seconds=beat_times[-1] + 0.6,
    )

    grid = tracker.analyze_beats(audio, sr, preset=BpmRangePreset.BPM_70_140)
    _assert_beat_grid_invariants(grid)
    assert grid.nominal_bpm == pytest.approx(124.0, abs=1.0)
    assert len(grid.beats) == len(beat_times)
    assert len(grid.downbeats) == 4
    assert abs((grid.first_downbeat_frame / sr) - 0.30) < 0.025
    assert [i for i, b in enumerate(grid.beats) if b.is_downbeat] == [0, 4, 8, 12]


def test_onnx_corrupted_protobuf_and_invalid_graph_never_fallback_to_cpu(tmp_path: Path) -> None:
    """Real InvalidProtobuf and InvalidGraph raise CacheIntegrityError with zero CPU retries."""
    corrupt_proto_path = tmp_path / "truncated_small0.onnx"
    corrupt_proto_path.write_bytes(b"\x08\x08\x3a\xff\xff\x01corrupted-protobuf-payload")

    invalid_graph_path = tmp_path / "invalid_graph_small0.onnx"
    invalid_graph_path.write_bytes(_build_invalid_graph_onnx_bytes())

    empty_path = tmp_path / "empty_small0.onnx"
    empty_path.write_bytes(b"")

    # Empty file -> CacheIntegrityError immediately
    with pytest.raises(CacheIntegrityError, match="empty"):
        create_onnx_inference_session(empty_path)

    # Real onnxruntime InvalidProtobuf -> CacheIntegrityError, NEVER retries CPU fallback
    proto_attempts: list[list[str]] = []

    def tracking_ort_factory(
        path: str,
        *,
        sess_options: object,
        providers: list[str],
    ) -> object:
        proto_attempts.append(list(providers))
        return ort.InferenceSession(path, sess_options=sess_options, providers=providers)

    with pytest.raises(CacheIntegrityError, match="corrupted or has an invalid graph"):
        create_onnx_inference_session(
            corrupt_proto_path,
            preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
            allow_cpu_fallback=True,
            session_factory=tracking_ort_factory,
        )
    assert len(proto_attempts) == 1

    # Real onnxruntime InvalidGraph -> CacheIntegrityError, NEVER retries CPU fallback
    graph_attempts: list[list[str]] = []

    def tracking_graph_factory(
        path: str,
        *,
        sess_options: object,
        providers: list[str],
    ) -> object:
        graph_attempts.append(list(providers))
        return ort.InferenceSession(path, sess_options=sess_options, providers=providers)

    with pytest.raises(CacheIntegrityError, match="corrupted or has an invalid graph"):
        create_onnx_inference_session(
            invalid_graph_path,
            preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
            allow_cpu_fallback=True,
            session_factory=tracking_graph_factory,
        )
    assert len(graph_attempts) == 1

    # SHA-256 mismatch -> CacheIntegrityError before loading session
    valid_path = tmp_path / "valid_small0.onnx"
    valid_path.write_bytes(_build_real_beat_this_onnx_bytes())
    wrong_sha = "0" * 64
    with pytest.raises(CacheIntegrityError, match="SHA-256 mismatch"):
        create_onnx_inference_session(valid_path, expected_sha256=wrong_sha)


def test_onnx_hardware_ep_failure_falls_back_to_real_cpu_session_and_dml_options(
    tmp_path: Path,
) -> None:
    """Hardware EP failure falls back to CPU while configuring DirectML SessionOptions properly."""
    valid_path = tmp_path / "small0.onnx"
    valid_path.write_bytes(_build_real_beat_this_onnx_bytes())

    recorded_calls: list[tuple[list[str], bool, object]] = []

    def dml_failing_then_real_cpu_factory(
        path: str,
        *,
        sess_options: ort.SessionOptions,
        providers: list[str],
    ) -> ort.InferenceSession:
        recorded_calls.append(
            (list(providers), bool(sess_options.enable_mem_pattern), sess_options.execution_mode)
        )
        if "DmlExecutionProvider" in providers:
            capi = importlib.import_module("onnxruntime.capi.onnxruntime_pybind11_state")
            ep_fail_cls = capi.EPFail
            raise ep_fail_cls("Simulated DirectML adapter initialization failure")
        return ort.InferenceSession(path, sess_options=sess_options, providers=providers)

    handle = create_onnx_inference_session(
        valid_path,
        preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        allow_cpu_fallback=True,
        session_factory=dml_failing_then_real_cpu_factory,
    )
    assert handle.fell_back_to_cpu is True
    assert handle.fallback_reason is not None
    assert "EPFail" in handle.fallback_reason
    assert handle.active_providers == ("CPUExecutionProvider",)
    assert len(recorded_calls) == 2
    # First attempt targeted DirectML with mem_pattern disabled and ORT_SEQUENTIAL per SPEC.md
    assert recorded_calls[0][0] == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert recorded_calls[0][1] is False
    assert recorded_calls[0][2] == ort.ExecutionMode.ORT_SEQUENTIAL
    # Second attempt fell back strictly to CPUExecutionProvider
    assert recorded_calls[1][0] == ["CPUExecutionProvider"]


def test_select_onnx_providers_per_platform_and_final0_gpu_routing(tmp_path: Path) -> None:
    assert select_onnx_providers(
        prefer_gpu=True,
        platform_name="win32",
        available_providers=["CPUExecutionProvider", "DmlExecutionProvider"],
    ) == ("DmlExecutionProvider", "CPUExecutionProvider")
    assert select_onnx_providers(
        prefer_gpu=True,
        platform_name="darwin",
        available_providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
    ) == ("CoreMLExecutionProvider", "CPUExecutionProvider")
    assert select_onnx_providers(
        prefer_gpu=True,
        platform_name="linux",
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) == ("CUDAExecutionProvider", "CPUExecutionProvider")
    assert select_onnx_providers(
        prefer_gpu=False,
        platform_name="win32",
        available_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    ) == ("CPUExecutionProvider",)

    # final0 without GPU acceleration raises actionable AudioProcessingError recommending small0
    with pytest.raises(AudioProcessingError, match="final0"):
        BeatThisTracker(variant=BeatThisVariant.FINAL0)

    valid_onnx = tmp_path / "final0.onnx"
    valid_onnx.write_bytes(_build_real_beat_this_onnx_bytes())

    # final0 ONNX without any GPU EP fails cleanly when allow_cpu_fallback defaults to False
    with pytest.raises(AudioProcessingError, match="GPU ONNX"):
        BeatThisTracker(
            variant=BeatThisVariant.FINAL0,
            backend=BeatThisBackend.ONNX,
            model_path=valid_onnx,
            available_providers=["CPUExecutionProvider"],
        )

    # Explicit opt-in allow_cpu_fallback=True permits running the ONNX graph on CPU
    cpu_override = BeatThisTracker(
        variant=BeatThisVariant.FINAL0,
        backend=BeatThisBackend.ONNX,
        model_path=valid_onnx,
        allow_cpu_fallback=True,
        prefer_gpu=False,
    )
    assert cpu_override.resolved_backend is BeatThisBackend.ONNX
    assert cpu_override.variant is BeatThisVariant.FINAL0


def test_beat_this_tracker_injectable_inference_callable() -> None:
    observed_shapes: list[tuple[int, ...]] = []

    def custom_predictor(
        log_mel: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        observed_shapes.append(log_mel.shape)
        num_frames = log_mel.shape[0]
        beats = np.full(num_frames, -5.0, dtype=np.float32)
        dbs = np.full(num_frames, -5.0, dtype=np.float32)
        for beat_idx, frame in enumerate(range(25, num_frames, 25)):  # exact 120 BPM (0.5 s)
            beats[frame] = 4.0
            if beat_idx % 4 == 0:
                dbs[frame] = 4.0
        return beats, dbs

    tracker = BeatThisTracker(inference_fn=custom_predictor)
    assert tracker.resolved_backend is BeatThisBackend.CALLABLE
    sr = 48_000
    audio = np.zeros((sr * 4, 2), dtype=np.float32)
    grid = tracker.analyze_beats(audio, sr, preset=BpmRangePreset.BPM_70_140)

    assert observed_shapes == [(201, 128)]
    _assert_beat_grid_invariants(grid)
    assert grid.nominal_bpm == pytest.approx(120.0, abs=0.5)
    assert grid.first_downbeat_frame == round(0.5 * sr)


# ---------------------------------------------------------------------------
# 5. BPM Range-Folding Presets (70-140 vs 90-180)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_bpm", "preset", "expected_bpm", "expected_shift"),
    [
        (70.0, BpmRangePreset.BPM_70_140, 70.0, 0),
        (70.0, BpmRangePreset.BPM_90_180, 140.0, 1),
        (87.0, BpmRangePreset.BPM_70_140, 87.0, 0),
        (87.0, BpmRangePreset.BPM_90_180, 174.0, 1),
        (90.0, BpmRangePreset.BPM_90_180, 90.0, 0),
        (140.0, BpmRangePreset.BPM_70_140, 140.0, 0),
        (140.0, BpmRangePreset.BPM_90_180, 140.0, 0),
        (174.0, BpmRangePreset.BPM_70_140, 87.0, -1),
        (174.0, BpmRangePreset.BPM_90_180, 174.0, 0),
        (180.0, BpmRangePreset.BPM_90_180, 180.0, 0),
        (180.0, BpmRangePreset.BPM_70_140, 90.0, -1),
        (43.5, BpmRangePreset.BPM_70_140, 87.0, 1),
        (43.5, BpmRangePreset.BPM_90_180, 174.0, 2),
        (348.0, BpmRangePreset.BPM_70_140, 87.0, -2),
        (348.0, BpmRangePreset.BPM_90_180, 174.0, -1),
    ],
)
def test_fold_bpm_to_preset_boundaries_and_octaves(
    raw_bpm: float,
    preset: BpmRangePreset,
    expected_bpm: float,
    expected_shift: int,
) -> None:
    folded, shift = fold_bpm_to_preset(raw_bpm, preset)
    assert folded == pytest.approx(expected_bpm, abs=1e-9)
    assert shift == expected_shift


def test_fold_bpm_invalid_inputs_raise_contract_error() -> None:
    for bad_bpm in (0.0, -120.0, float("nan"), float("inf")):
        with pytest.raises(ContractValidationError):
            fold_bpm_to_preset(bad_bpm, BpmRangePreset.BPM_70_140)
    with pytest.raises(ContractValidationError):
        fold_bpm_to_preset(True, BpmRangePreset.BPM_70_140)


def test_beat_this_tracker_bpm_range_folding_87_vs_174_end_to_end() -> None:
    sr = 48_000
    tracker = BeatThisTracker(backend=BeatThisBackend.DSP_FALLBACK)

    # Synthesize an 87 BPM groove -> stays ~87 under 70-140, folds to ~174 under 90-180
    ibi_87 = 60.0 / 87.0
    times_87 = [0.30 + (i * ibi_87) for i in range(12)]
    audio_87 = _synthesize_beat_track(
        times_87, {0, 4, 8}, sample_rate_hz=sr, duration_seconds=times_87[-1] + 0.8
    )

    grid_70_140 = tracker.analyze_beats(audio_87, sr, preset=BpmRangePreset.BPM_70_140)
    grid_90_180 = tracker.analyze_beats(audio_87, sr, preset=BpmRangePreset.BPM_90_180)
    _assert_beat_grid_invariants(grid_70_140)
    _assert_beat_grid_invariants(grid_90_180)

    assert grid_70_140.range_preset is BpmRangePreset.BPM_70_140
    assert grid_90_180.range_preset is BpmRangePreset.BPM_90_180
    assert grid_70_140.nominal_bpm == pytest.approx(87.0, abs=1.0)
    assert grid_90_180.nominal_bpm == pytest.approx(174.0, abs=2.0)
    assert grid_90_180.nominal_bpm == pytest.approx(grid_70_140.nominal_bpm * 2.0, abs=1e-6)
    assert grid_90_180.first_downbeat_frame == grid_70_140.first_downbeat_frame
    assert len(grid_90_180.beats) >= (2 * len(grid_70_140.beats)) - 1

    # Synthesize a 174 BPM DnB groove -> stays ~174 under 90-180, folds to ~87 under 70-140
    ibi_174 = 60.0 / 174.0
    times_174 = [0.30 + (i * ibi_174) for i in range(24)]
    audio_174 = _synthesize_beat_track(
        times_174, {0, 4, 8, 12, 16, 20}, sample_rate_hz=sr, duration_seconds=times_174[-1] + 0.5
    )

    dnb_90_180 = tracker.analyze_beats(audio_174, sr, preset=BpmRangePreset.BPM_90_180)
    dnb_70_140 = tracker.analyze_beats(audio_174, sr, preset=BpmRangePreset.BPM_70_140)
    _assert_beat_grid_invariants(dnb_90_180)
    _assert_beat_grid_invariants(dnb_70_140)

    assert dnb_90_180.nominal_bpm == pytest.approx(174.0, abs=2.0)
    assert dnb_70_140.nominal_bpm == pytest.approx(87.0, abs=1.0)
    assert dnb_70_140.nominal_bpm == pytest.approx(dnb_90_180.nominal_bpm * 0.5, abs=1e-6)
    assert dnb_70_140.first_downbeat_frame == dnb_90_180.first_downbeat_frame


# ---------------------------------------------------------------------------
# 6. One-Click Grid Multipliers (x2, /2, /3x2) & Round-Trip Invariants
# ---------------------------------------------------------------------------


def _make_grid(
    *,
    bpm: float = 120.0,
    num_beats: int = 16,
    sample_rate_hz: int = 48_000,
    beats_per_bar: int = 4,
    pickup_count: int = 0,
    start_time_s: float = 0.0,
) -> BeatGrid:
    ibi = 60.0 / bpm
    total_frames = round((start_time_s + (num_beats * ibi)) * sample_rate_hz)
    markers: list[BeatMarker] = []
    for idx in range(num_beats):
        frame = round((start_time_s + (idx * ibi)) * sample_rate_hz)
        if idx < pickup_count:
            bar_idx = 0
            beat_in_bar = beats_per_bar - (pickup_count - idx) + 1
            is_db = False
        else:
            rel = idx - pickup_count
            bar_idx = (rel // beats_per_bar) + (1 if pickup_count > 0 else 0)
            beat_in_bar = (rel % beats_per_bar) + 1
            is_db = beat_in_bar == 1
        markers.append(
            BeatMarker(
                time_seconds=frame / sample_rate_hz,
                sample_frame=frame,
                beat_in_bar=beat_in_bar,
                bar_index=bar_idx,
                is_downbeat=is_db,
                confidence=0.95,
            )
        )
    first_db_frame = markers[pickup_count].sample_frame if markers else 0
    return BeatGrid(
        sample_rate_hz=sample_rate_hz,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=tuple(markers),
        beats_per_bar=beats_per_bar,
        first_downbeat_frame=first_db_frame,
        slip_offset_frames=0,
        range_preset=BpmRangePreset.BPM_70_140,
        is_variable_tempo=False,
    )


def test_grid_multiplier_double_half_and_exact_round_trips() -> None:
    original = _make_grid(bpm=120.0, num_beats=16, sample_rate_hz=48_000)

    doubled = apply_grid_multiplier(original, GridMultiplier.DOUBLE)
    _assert_beat_grid_invariants(doubled)
    assert doubled.nominal_bpm == pytest.approx(240.0)
    assert len(doubled.beats) == 32
    assert doubled.first_downbeat_frame == original.first_downbeat_frame
    assert doubled.beats[1].sample_frame == 12_000  # 0.25 s midpoint

    # Round-trip: x2 -> /2 recovers exact original grid beats and nominal BPM
    restored = apply_grid_multiplier(doubled, GridMultiplier.HALF)
    _assert_beat_grid_invariants(restored)
    assert restored.nominal_bpm == pytest.approx(original.nominal_bpm)
    assert len(restored.beats) == len(original.beats)
    assert [b.sample_frame for b in restored.beats] == [b.sample_frame for b in original.beats]
    assert [b.is_downbeat for b in restored.beats] == [b.is_downbeat for b in original.beats]
    assert restored.first_downbeat_frame == original.first_downbeat_frame

    # Reverse round-trip: /2 -> x2 recovers exact original steady grid beats
    halved = apply_grid_multiplier(original, GridMultiplier.HALF)
    _assert_beat_grid_invariants(halved)
    assert halved.nominal_bpm == pytest.approx(60.0)
    assert len(halved.beats) == 8
    assert halved.first_downbeat_frame == original.first_downbeat_frame

    re_doubled = apply_grid_multiplier(halved, GridMultiplier.DOUBLE)
    _assert_beat_grid_invariants(re_doubled)
    assert re_doubled.nominal_bpm == pytest.approx(original.nominal_bpm)
    assert len(re_doubled.beats) == len(original.beats)
    assert [b.sample_frame for b in re_doubled.beats] == [b.sample_frame for b in original.beats]


def test_grid_multiplier_two_thirds_triplet_rescaling_and_variable_tempo() -> None:
    # 180 BPM triplet grid -> /3x2 -> exact 120 BPM grid (every 3 beats -> 2 beats)
    triplet_180 = _make_grid(bpm=180.0, num_beats=12, sample_rate_hz=48_000)
    rescaled = apply_grid_multiplier(triplet_180, GridMultiplier.TWO_THIRDS)
    _assert_beat_grid_invariants(rescaled)
    assert rescaled.nominal_bpm == pytest.approx(120.0)
    assert rescaled.first_downbeat_frame == triplet_180.first_downbeat_frame
    assert len(rescaled.beats) == 8
    expected_frames = [i * 24_000 for i in range(8)]
    assert [b.sample_frame for b in rescaled.beats] == expected_frames
    assert [b.is_downbeat for b in rescaled.beats] == [
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]

    # Parse Unicode and ASCII string notations cleanly
    assert GridMultiplier.parse("\u00d72") is GridMultiplier.DOUBLE
    assert GridMultiplier.parse("x2") is GridMultiplier.DOUBLE
    assert GridMultiplier.parse("\u00f72") is GridMultiplier.HALF
    assert GridMultiplier.parse("/2") is GridMultiplier.HALF
    assert GridMultiplier.parse("\u00f73\u00d72") is GridMultiplier.TWO_THIRDS
    assert GridMultiplier.parse("/3x2") is GridMultiplier.TWO_THIRDS
    assert apply_grid_multiplier(triplet_180, "/3x2") == rescaled


def test_grid_multiplier_preserves_pickup_bar1_anchor_and_rejects_out_of_range() -> None:
    # 1 pickup beat before Bar 1 Beat 1 at 120 BPM stays sub-bar across x2, /2, /3x2
    single_pickup = _make_grid(
        bpm=120.0,
        num_beats=14,
        sample_rate_hz=48_000,
        pickup_count=1,
        start_time_s=0.25,
    )
    single_anchor = single_pickup.first_downbeat_frame
    assert single_anchor == round(0.75 * 48_000)

    for mult in (GridMultiplier.DOUBLE, GridMultiplier.HALF, GridMultiplier.TWO_THIRDS):
        transformed = apply_grid_multiplier(single_pickup, mult)
        _assert_beat_grid_invariants(transformed)
        assert transformed.first_downbeat_frame == single_anchor
        assert any(b.sample_frame == single_anchor and b.is_downbeat for b in transformed.beats)

    # 2 pickup beats before Bar 1 Beat 1: HALF & TWO_THIRDS keep anchor as first downbeat;
    # DOUBLE expands 2 pickup beats into a full 4-beat Bar 0 before the preserved Bar 1 anchor!
    with_pickup = _make_grid(
        bpm=120.0,
        num_beats=14,
        sample_rate_hz=48_000,
        pickup_count=2,
        start_time_s=0.25,
    )
    anchor_frame = with_pickup.first_downbeat_frame
    assert anchor_frame == round(1.25 * 48_000)

    for mult in (GridMultiplier.HALF, GridMultiplier.TWO_THIRDS):
        transformed = apply_grid_multiplier(with_pickup, mult)
        _assert_beat_grid_invariants(transformed)
        assert transformed.first_downbeat_frame == anchor_frame
        assert any(b.sample_frame == anchor_frame and b.is_downbeat for b in transformed.beats)

    doubled_pickup = apply_grid_multiplier(with_pickup, GridMultiplier.DOUBLE)
    _assert_beat_grid_invariants(doubled_pickup)
    assert any(b.sample_frame == anchor_frame and b.is_downbeat for b in doubled_pickup.beats)
    assert [b.beat_in_bar for b in doubled_pickup.beats[:8]] == [1, 2, 3, 4, 1, 2, 3, 4]
    assert [b.bar_index for b in doubled_pickup.beats[:8]] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert doubled_pickup.beats[4].sample_frame == anchor_frame

    # Fold with pickup beats preserves Bar-1 anchor
    folded_90_180 = fold_beat_grid_to_preset(
        _make_grid(bpm=87.0, num_beats=10, pickup_count=2, start_time_s=0.2),
        BpmRangePreset.BPM_90_180,
    )
    _assert_beat_grid_invariants(folded_90_180)
    assert folded_90_180.nominal_bpm == pytest.approx(174.0)
    assert folded_90_180.range_preset is BpmRangePreset.BPM_90_180

    # Out-of-range BPM results must raise ContractValidationError
    fast_grid = _make_grid(bpm=250.0, num_beats=8)
    with pytest.raises(ContractValidationError, match=str(MAX_BPM)):
        apply_grid_multiplier(fast_grid, GridMultiplier.DOUBLE)

    slow_grid = _make_grid(bpm=30.0, num_beats=4)
    with pytest.raises(ContractValidationError, match=str(MIN_BPM)):
        apply_grid_multiplier(slow_grid, GridMultiplier.HALF)

    very_slow_grid = _make_grid(bpm=25.0, num_beats=4)
    with pytest.raises(ContractValidationError, match=str(MIN_BPM)):
        apply_grid_multiplier(very_slow_grid, GridMultiplier.TWO_THIRDS)

    with pytest.raises(ContractValidationError, match="Unsupported grid multiplier"):
        apply_grid_multiplier(with_pickup, "x3")


def test_grid_multiplier_edge_cases_empty_single_and_3_4_waltz() -> None:
    empty_grid = BeatGrid(
        sample_rate_hz=48_000,
        total_frames=48_000,
        nominal_bpm=120.0,
        beats=(),
        beats_per_bar=4,
        first_downbeat_frame=0,
    )
    for mult in (GridMultiplier.DOUBLE, GridMultiplier.HALF, GridMultiplier.TWO_THIRDS):
        res = apply_grid_multiplier(empty_grid, mult)
        _assert_beat_grid_invariants(res)
        assert res.beats == ()
        assert res.nominal_bpm == pytest.approx(120.0 * mult.factor)

    single_beat = _make_grid(bpm=120.0, num_beats=1, sample_rate_hz=48_000)
    for mult in (GridMultiplier.DOUBLE, GridMultiplier.HALF, GridMultiplier.TWO_THIRDS):
        res = apply_grid_multiplier(single_beat, mult)
        _assert_beat_grid_invariants(res)
        assert res.first_downbeat_frame == single_beat.first_downbeat_frame

    waltz = _make_grid(bpm=150.0, num_beats=12, beats_per_bar=3)
    waltz_rescaled = apply_grid_multiplier(waltz, GridMultiplier.TWO_THIRDS)
    _assert_beat_grid_invariants(waltz_rescaled)
    assert waltz_rescaled.beats_per_bar == 3
    assert waltz_rescaled.nominal_bpm == pytest.approx(100.0)
    assert [i for i, b in enumerate(waltz_rescaled.beats) if b.is_downbeat] == [0, 3, 6]

    # Tightly spaced 1-frame-apart beats near total_frames boundary stay strictly monotonic
    tight_markers = tuple(
        BeatMarker(
            time_seconds=frame / 48_000,
            sample_frame=frame,
            beat_in_bar=(idx % 4) + 1,
            bar_index=idx // 4,
            is_downbeat=(idx % 4) == 0,
            confidence=0.9,
        )
        for idx, frame in enumerate(range(10, 18))
    )
    tight_grid = BeatGrid(
        sample_rate_hz=48_000,
        total_frames=20,
        nominal_bpm=120.0,
        beats=tight_markers,
        beats_per_bar=4,
        first_downbeat_frame=10,
    )
    for mult in (GridMultiplier.DOUBLE, GridMultiplier.HALF, GridMultiplier.TWO_THIRDS):
        _assert_beat_grid_invariants(apply_grid_multiplier(tight_grid, mult))


def test_models_dir_auto_discovery_and_extreme_raw_tempo_folding(tmp_path: Path) -> None:
    # Empty models_dir with allow_dsp_fallback=False fails clearly
    with pytest.raises(AudioProcessingError, match="No local ONNX checkpoint"):
        BeatThisTracker(
            variant=BeatThisVariant.SMALL0,
            models_dir=tmp_path,
            allow_dsp_fallback=False,
        )

    # Placing beat_this_small0.onnx in models_dir activates ONNX backend automatically
    auto_onnx = tmp_path / BEAT_THIS_SMALL0_CHECKPOINT.filename
    auto_onnx.write_bytes(_build_real_beat_this_onnx_bytes())
    tracker = BeatThisTracker(
        variant=BeatThisVariant.SMALL0,
        models_dir=tmp_path,
        prefer_gpu=False,
    )
    assert tracker.resolved_backend is BeatThisBackend.ONNX

    # Extreme raw pulse (15 BPM = 4.0 s spacing -> +3 octaves -> 120 BPM) scales beats 8x
    slow_events = decode_beat_activations(
        BeatActivations(
            beat_logits=np.array(
                [5.0 if i in (0, 200, 400) else -5.0 for i in range(450)], dtype=np.float32
            ),
            downbeat_logits=np.array(
                [5.0 if i == 0 else -5.0 for i in range(450)], dtype=np.float32
            ),
            fps=50.0,
        )
    )
    folded_grid = build_beat_grid_from_events(
        slow_events,
        sample_rate_hz=48_000,
        total_frames=48_000 * 10,
        preset=BpmRangePreset.BPM_70_140,
    )
    _assert_beat_grid_invariants(folded_grid)
    assert folded_grid.nominal_bpm == pytest.approx(120.0, abs=0.5)
    # 8 seconds at 120 BPM yields ~16+ beats (not stuck at 2x = 5 beats)
    assert len(folded_grid.beats) >= 16
    median_ibi = float(np.median(np.diff([b.time_seconds for b in folded_grid.beats])))
    assert median_ibi == pytest.approx(0.5, abs=0.02)


def test_onnx_silent_provider_drop_enforces_no_cpu_fallback_and_reports_fallback(
    tmp_path: Path,
) -> None:
    """When ORT silently drops unavailable hardware EPs to CPU, enforce allow_cpu_fallback."""
    valid_path = tmp_path / "silent_drop.onnx"
    valid_path.write_bytes(_build_real_beat_this_onnx_bytes())

    # Real ort.InferenceSession silently drops DmlExecutionProvider on Linux CPU-only builds:
    # with allow_cpu_fallback=False this MUST raise AudioProcessingError (never bypass GPU gate)
    with pytest.raises(AudioProcessingError, match="allow_cpu_fallback=False"):
        create_onnx_inference_session(
            valid_path,
            preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
            allow_cpu_fallback=False,
        )

    # With allow_cpu_fallback=True it succeeds and accurately reports fell_back_to_cpu=True
    handle = create_onnx_inference_session(
        valid_path,
        preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        allow_cpu_fallback=True,
    )
    assert handle.active_providers == ("CPUExecutionProvider",)
    assert handle.fell_back_to_cpu is True
    assert handle.fallback_reason is not None
    assert "DmlExecutionProvider" in handle.fallback_reason


def test_onnx_3d_single_frame_logits_do_not_collapse_to_0d(tmp_path: Path) -> None:
    """A 1-frame audio clip producing 3D (1, 1, 1) ONNX logits must not collapse to 0D."""
    onnx_path = tmp_path / "beat_this_3d.onnx"
    onnx_path.write_bytes(_build_real_beat_this_onnx_bytes(keep_3d_outputs=True))

    tracker = BeatThisTracker(
        variant=BeatThisVariant.SMALL0,
        backend=BeatThisBackend.ONNX,
        model_path=onnx_path,
        prefer_gpu=False,
    )
    # 100 samples at 48 kHz -> 46 samples at 22,050 Hz -> exactly 1 STFT frame (shape (1, 128))
    tiny_audio = np.zeros((100, 2), dtype=np.float32)
    tiny_audio[20, :] = 0.5
    mel = extract_beat_this_log_mel(tiny_audio, 48_000)
    assert mel.shape == (1, 128)

    grid = tracker.analyze_beats(tiny_audio, 48_000, preset=BpmRangePreset.BPM_70_140)
    _assert_beat_grid_invariants(grid)


@pytest.mark.parametrize(
    ("reverse_order", "output_names"),
    [
        (True, ("out_1", "downbeat_logits")),
        (True, ("beat_logits", "out_0")),
    ],
)
def test_onnx_asymmetric_output_names_never_duplicate_beat_and_downbeat(
    tmp_path: Path,
    reverse_order: bool,
    output_names: tuple[str, str],
) -> None:
    """Asymmetric 2-output names (e.g. ['downbeat_logits', 'out_1']) map to distinct slots."""
    onnx_path = tmp_path / f"asym_{output_names[0]}_{output_names[1]}.onnx"
    onnx_path.write_bytes(
        _build_real_beat_this_onnx_bytes(
            reverse_output_order=reverse_order,
            output_names=output_names,
        )
    )
    tracker = BeatThisTracker(
        variant=BeatThisVariant.SMALL0,
        backend=BeatThisBackend.ONNX,
        model_path=onnx_path,
        prefer_gpu=False,
    )

    sr = 48_000
    ibi = 60.0 / 124.0
    beat_times = [0.30 + (i * ibi) for i in range(16)]
    audio = _synthesize_beat_track(
        beat_times,
        {0, 4, 8, 12},
        sample_rate_hz=sr,
        duration_seconds=beat_times[-1] + 0.6,
    )

    grid = tracker.analyze_beats(audio, sr, preset=BpmRangePreset.BPM_70_140)
    _assert_beat_grid_invariants(grid)
    # If beat_idx and downbeat_idx collided, only the 4 downbeats would be detected (31 BPM)
    assert len(grid.beats) == len(beat_times)
    assert len(grid.downbeats) == 4
    assert grid.nominal_bpm == pytest.approx(124.0, abs=1.0)
    assert [i for i, b in enumerate(grid.beats) if b.is_downbeat] == [0, 4, 8, 12]


def test_decode_audio_file_downmixes_6ch_surround_and_decodes_m4a_via_ffmpeg(
    tmp_path: Path,
) -> None:
    """P1-4 & P2-6: 6ch WAV downmixes cleanly to stereo; .m4a decodes via LGPL ffmpeg fallback."""
    import shutil
    import subprocess

    sr = 48_000
    n_frames = sr // 2
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    fl = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    fr = (0.4 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    center = (0.2 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    lfe = np.zeros(n_frames, dtype=np.float32)
    sl = (0.1 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    sr_ch = (0.1 * np.sin(2.0 * np.pi * 350.0 * t)).astype(np.float32)
    six_ch = np.column_stack([fl, fr, center, lfe, sl, sr_ch])

    wav_6ch = tmp_path / "surround_5_1.wav"
    soundfile.write(str(wav_6ch), six_ch, sr, subtype="FLOAT")

    decoded_6ch = decode_audio_file(wav_6ch, target_sample_rate_hz=sr)
    assert decoded_6ch.audio.ndim == 2
    assert decoded_6ch.audio.shape == (n_frames, 2)
    assert decoded_6ch.channels == 2
    assert float(np.max(np.abs(decoded_6ch.audio))) > 0.1
    # L and R remain distinct (not mono collapsed)
    assert not np.allclose(decoded_6ch.audio[:, 0], decoded_6ch.audio[:, 1], atol=1e-2)

    # P2-6: .m4a (ALAC/AAC) decode fallback via LGPL ffmpeg
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        src_stereo = tmp_path / "stereo_for_m4a.wav"
        soundfile.write(str(src_stereo), np.column_stack([fl, fr]), sr, subtype="PCM_16")
        m4a_path = tmp_path / "roundtrip_export.stem.m4a"
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(src_stereo),
                "-c:a",
                "alac",
                str(m4a_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"ffmpeg ALAC encode failed: {proc.stderr}"
        decoded_m4a = decode_audio_file(m4a_path, target_sample_rate_hz=sr)
        assert decoded_m4a.audio.shape == (n_frames, 2)
        assert decoded_m4a.sample_rate_hz == sr
        assert float(np.max(np.abs(decoded_m4a.audio))) > 0.3


def test_h1_ffmpeg_decode_colon_filename_native_rate_mono_and_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H-1: ffmpeg fallback handles colons, preserves native SR/channels, & reports stderr."""
    import shutil
    import subprocess

    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None

    sr = 44_100
    n_frames = sr // 2
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    mono = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    src_wav = tmp_path / "src_mono_44k.wav"
    soundfile.write(str(src_wav), mono, sr, subtype="PCM_16")

    colon_m4a = tmp_path / "12:30_mix.m4a"
    enc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(src_wav),
            "-c:a",
            "alac",
            str(colon_m4a),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert enc.returncode == 0, f"ffmpeg ALAC encode failed: {enc.stderr}"

    # Native 44.1 kHz mono preserved when requesting 44.1 kHz (and source metadata exact at 48 kHz)
    decoded = decode_audio_file(colon_m4a, target_sample_rate_hz=44_100)
    assert decoded.source_sample_rate_hz == sr
    assert decoded.sample_rate_hz == sr
    assert decoded.channels == 1
    assert decoded.audio.shape == (n_frames, 1)
    assert decoded.source_frames == n_frames
    assert float(np.max(np.abs(decoded.audio))) > 0.25

    decoded_48k = decode_audio_file(colon_m4a, target_sample_rate_hz=48_000)
    assert decoded_48k.source_sample_rate_hz == 44_100
    assert decoded_48k.sample_rate_hz == 48_000
    assert decoded_48k.channels == 1

    # Corrupt .m4a surfaces ffmpeg stderr diagnostics in AudioProcessingError
    corrupt_m4a = tmp_path / "corrupt.m4a"
    corrupt_m4a.write_bytes(b"not valid m4a payload")
    with pytest.raises(AudioProcessingError, match="ffmpeg"):
        decode_audio_file(corrupt_m4a, target_sample_rate_hz=44_100)

    # Subprocess timeout surfaces clear diagnostic instead of generic decode error
    from typing import Any

    real_run: Any = subprocess.run

    def _timeout_ffmpeg(cmd: Sequence[str], *args: object, **kwargs: object) -> object:
        if cmd and Path(str(cmd[0])).name.startswith("ffmpeg"):
            raise subprocess.TimeoutExpired(cmd=list(cmd), timeout=120.0)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _timeout_ffmpeg)
    with pytest.raises(AudioProcessingError, match="timed out"):
        decode_audio_file(colon_m4a, target_sample_rate_hz=44_100)


def test_h2_beats_per_bar_validation_rejects_invalid_values() -> None:
    """H-2: beats_per_bar rejects <= 0, > 16, and bool values cleanly."""
    events = DecodedBeatEvents(
        beat_times_seconds=(0.0, 0.5, 1.0, 1.5),
        beat_confidences=(0.9, 0.9, 0.9, 0.9),
        downbeat_indices=(0,),
        downbeat_confidences=(0.95,),
    )
    for bad_bpb in (0, -4, 17, True, False):
        with pytest.raises(ContractValidationError, match="beats_per_bar"):
            build_beat_grid_from_events(
                events,
                sample_rate_hz=48_000,
                total_frames=96_000,
                beats_per_bar=bad_bpb,
            )


def test_h3_pickup_beats_ge_beats_per_bar_emits_clean_bars_no_duplicate_beat_2() -> None:
    """H-3: >= beats_per_bar pre-downbeat beats backfill full bars with valid 1..N markers."""
    sr = 48_000
    # 6 beats before the declared downbeat at index 6 (t=3.0 s) in 4/4 time
    beat_times = tuple(0.5 * i for i in range(14))
    events = DecodedBeatEvents(
        beat_times_seconds=beat_times,
        beat_confidences=(0.9,) * len(beat_times),
        downbeat_indices=(6, 10),
        downbeat_confidences=(0.95, 0.95),
    )
    grid = build_beat_grid_from_events(
        events,
        sample_rate_hz=sr,
        total_frames=sr * 8,
        beats_per_bar=4,
    )
    _assert_beat_grid_invariants(grid)
    # Index 0,1 = bar 0 beats 3,4; index 2,3,4,5 = bar 1 beats 1,2,3,4; index 6 = bar 2 beat 1
    assert [b.beat_in_bar for b in grid.beats[:10]] == [3, 4, 1, 2, 3, 4, 1, 2, 3, 4]
    assert [b.bar_index for b in grid.beats[:10]] == [0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
    assert [b.is_downbeat for b in grid.beats[:10]] == [
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]


def test_h4_onnx_session_and_beat_tracker_enforce_track_b_licensing(tmp_path: Path) -> None:
    """H-4: ONNX session creation and BeatThisTracker enforce full Track-B model policy."""
    onnx_bytes = _build_real_beat_this_onnx_bytes()

    for banned_name in ("becruily_beat.onnx", "htdemucs_v4.onnx", "madmom_rnn.onnx"):
        banned_path = tmp_path / banned_name
        banned_path.write_bytes(onnx_bytes)
        with pytest.raises(LicenseComplianceError):
            create_onnx_inference_session(banned_path, prefer_gpu=False)
        with pytest.raises(LicenseComplianceError):
            BeatThisTracker(
                backend=BeatThisBackend.ONNX,
                model_path=banned_path,
                prefer_gpu=False,
            )

    # GPL code_license rejected even with MIT weights_tier
    safe_path = tmp_path / "custom_beat_model.onnx"
    safe_path.write_bytes(onnx_bytes)
    sha = hashlib.sha256(onnx_bytes).hexdigest()
    gpl_code_ref = ModelCheckpointRef(
        model_id="gpl-code-beat",
        filename=safe_path.name,
        sha256=sha,
        code_license="GPL-3.0",
        weights_tier=ModelLicenseTier.MIT,
    )
    with pytest.raises(LicenseComplianceError):
        create_onnx_inference_session(safe_path, checkpoint=gpl_code_ref, prefer_gpu=False)

    # GPL_EXTERNAL_DATA requires explicit opt-in
    gpl_data_ref = ModelCheckpointRef(
        model_id="gpl-data-beat",
        filename=safe_path.name,
        sha256=sha,
        code_license="MIT",
        weights_tier=ModelLicenseTier.GPL_EXTERNAL_DATA,
    )
    with pytest.raises(LicenseComplianceError):
        create_onnx_inference_session(safe_path, checkpoint=gpl_data_ref, prefer_gpu=False)
    sess = create_onnx_inference_session(
        safe_path,
        checkpoint=gpl_data_ref,
        prefer_gpu=False,
        allow_gpl_external_data=True,
    )
    assert sess.active_providers == ("CPUExecutionProvider",)

    # UNSTATED_VERIFY requires explicit opt-in
    unstated_ref = ModelCheckpointRef(
        model_id="unstated-beat",
        filename=safe_path.name,
        sha256=sha,
        code_license="MIT",
        weights_tier=ModelLicenseTier.UNSTATED_VERIFY,
    )
    with pytest.raises(LicenseComplianceError):
        BeatThisTracker(
            backend=BeatThisBackend.ONNX,
            model_path=safe_path,
            checkpoint=unstated_ref,
            prefer_gpu=False,
        )


def test_m1_constant_dc_audio_produces_zero_phantom_beats_and_safe_single_sample_resample() -> None:
    """M-1: Constant DC audio produces zero phantom beats and length-1 resample stays finite."""
    # Single-sample resample must never return NaN (padtype='line' would NaN on len=1)
    single = np.array([0.5], dtype=np.float32)
    res_single = resample_audio(single, 48_000, 22_050)
    assert np.all(np.isfinite(res_single))
    assert float(res_single[0]) == pytest.approx(0.5, abs=1e-4)

    # Stereo DC resample must not ring wildly at edges
    dc_stereo = np.full((4_800, 2), 0.5, dtype=np.float32)
    res_dc = resample_audio(dc_stereo, 48_000, 22_050)
    assert np.all(np.isfinite(res_dc))
    assert float(np.max(np.abs(res_dc - 0.5))) < 1e-3

    # Constant DC audio at both 48 kHz and 44.1 kHz yields zero phantom beats
    tracker = BeatThisTracker(backend=BeatThisBackend.DSP_FALLBACK)
    for sr in (48_000, 44_100):
        dc_audio = np.full(sr * 4, 0.5, dtype=np.float32)
        grid = tracker.analyze_beats(dc_audio, sr)
        assert grid.beats == ()


def test_m2_multichannel_downmix_preserves_center_balance_and_5_0_surround_channels(
    tmp_path: Path,
) -> None:
    """M-2: BS.775 downmix balances Center equally in L/R and keeps 5.0 Ls/Rs unswapped."""
    sr = 48_000
    n_frames = 4_096
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    zeros = np.zeros(n_frames, dtype=np.float32)

    # 3ch (FL, FR, C): Center-only signal splits equally into L and R with BS.775 gain ~0.2071
    wav_3ch = tmp_path / "three_ch_center.wav"
    soundfile.write(str(wav_3ch), np.column_stack([zeros, zeros, tone]), sr, subtype="FLOAT")
    dec_3ch = decode_audio_file(wav_3ch, target_sample_rate_hz=sr)
    assert dec_3ch.audio.shape == (n_frames, 2)
    np.testing.assert_allclose(dec_3ch.audio[:, 0], dec_3ch.audio[:, 1], atol=1e-6)
    expected_3ch_center = 0.5 * (math.sqrt(0.5) / (1.0 + math.sqrt(0.5)))
    assert float(np.max(np.abs(dec_3ch.audio[:, 0]))) == pytest.approx(
        expected_3ch_center, abs=1e-3
    )

    # 5ch (5.0: FL, FR, C, Ls, Rs): Ls -> Left only, Rs -> Right only
    wav_5ch_ls = tmp_path / "five_ch_ls.wav"
    soundfile.write(
        str(wav_5ch_ls),
        np.column_stack([zeros, zeros, zeros, tone, zeros]),
        sr,
        subtype="FLOAT",
    )
    dec_5ch_ls = decode_audio_file(wav_5ch_ls, target_sample_rate_hz=sr)
    assert float(np.max(np.abs(dec_5ch_ls.audio[:, 0]))) > 0.12
    assert float(np.max(np.abs(dec_5ch_ls.audio[:, 1]))) < 1e-6

    wav_5ch_rs = tmp_path / "five_ch_rs.wav"
    soundfile.write(
        str(wav_5ch_rs),
        np.column_stack([zeros, zeros, zeros, zeros, tone]),
        sr,
        subtype="FLOAT",
    )
    dec_5ch_rs = decode_audio_file(wav_5ch_rs, target_sample_rate_hz=sr)
    assert float(np.max(np.abs(dec_5ch_rs.audio[:, 1]))) > 0.12
    assert float(np.max(np.abs(dec_5ch_rs.audio[:, 0]))) < 1e-6

    # 8ch (7.1: FL, FR, C, LFE, BL, BR, SL, SR): Center balanced across L & R
    wav_8ch = tmp_path / "eight_ch_center.wav"
    soundfile.write(
        str(wav_8ch),
        np.column_stack([zeros, zeros, tone, zeros, zeros, zeros, zeros, zeros]),
        sr,
        subtype="FLOAT",
    )
    dec_8ch = decode_audio_file(wav_8ch, target_sample_rate_hz=sr)
    assert dec_8ch.audio.shape == (n_frames, 2)
    np.testing.assert_allclose(dec_8ch.audio[:, 0], dec_8ch.audio[:, 1], atol=1e-6)
    assert float(np.max(np.abs(dec_8ch.audio[:, 0]))) > 0.10


def test_beat_this_onnx_chunks_tracks_longer_than_1500_frames() -> None:
    """Long tracks (>1500 frames / >30 s) are split into <=1500-frame ONNX chunks."""
    from mashup_studio.mir_rhythm import (
        BEAT_THIS_MAX_CHUNK_FRAMES,
        BEAT_THIS_N_MELS,
        _run_onnx_beat_inference,
    )

    class _NodeArg:
        def __init__(self, name: str, shape: list[object]) -> None:
            self.name = name
            self.shape = shape

    chunk_lengths: list[int] = []

    class _ChunkCheckingSession:
        def get_inputs(self) -> list[_NodeArg]:
            return [_NodeArg("mel", [1, "frames", BEAT_THIS_N_MELS])]

        def get_outputs(self) -> list[_NodeArg]:
            return [
                _NodeArg("beat_logits", [1, "frames"]),
                _NodeArg("downbeat_logits", [1, "frames"]),
            ]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(
            self,
            output_names: Sequence[str] | None,
            input_feed: Mapping[str, NDArray[np.float32]],
        ) -> list[NDArray[np.float32]]:
            del output_names
            arr = input_feed["mel"]
            frames = int(arr.shape[1])
            assert frames <= BEAT_THIS_MAX_CHUNK_FRAMES
            chunk_lengths.append(frames)
            # Echo bin 0 as beat logits and bin 1 as downbeat logits for exact stitch check
            return [arr[:, :, 0].copy(), arr[:, :, 1].copy()]

    total_frames = 3_400
    mel = np.zeros((total_frames, BEAT_THIS_N_MELS), dtype=np.float32)
    mel[:, 0] = np.arange(total_frames, dtype=np.float32) * 0.01
    mel[:, 1] = np.arange(total_frames, dtype=np.float32) * -0.02

    act = _run_onnx_beat_inference(_ChunkCheckingSession(), mel)
    assert len(chunk_lengths) >= 3
    assert all(n <= BEAT_THIS_MAX_CHUNK_FRAMES for n in chunk_lengths)
    np.testing.assert_allclose(act.beat_logits, mel[:, 0], atol=1e-6)
    np.testing.assert_allclose(act.downbeat_logits, mel[:, 1], atol=1e-6)


def test_b_mr_1_torch_gpu_checkpoint_chunks_long_spectrograms_with_keep_first_stitching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-MR-1: _run_torch_gpu_checkpoint chunks >1500-frame mels with 6-frame border trim."""
    import contextlib
    import sys
    from types import ModuleType

    from mashup_studio.mir_rhythm import (
        BEAT_THIS_CHUNK_BORDER_FRAMES,
        BEAT_THIS_MAX_CHUNK_FRAMES,
        _run_torch_gpu_checkpoint,
    )

    class _FakeTensor:
        def __init__(self, arr: NDArray[np.float32]) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def unsqueeze(self, axis: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self._arr, axis=axis))

        def squeeze(self, axis: int) -> _FakeTensor:
            return _FakeTensor(np.squeeze(self._arr, axis=axis))

        def to(self, _device: str) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> NDArray[np.float32]:
            return self._arr.copy()

    chunk_lengths: list[int] = []
    call_idx = 0

    def _fake_model(spect_tensor: _FakeTensor) -> dict[str, _FakeTensor]:
        nonlocal call_idx
        arr = spect_tensor.numpy()  # (1, T_chunk, 128)
        frames = int(arr.shape[1])
        assert frames <= BEAT_THIS_MAX_CHUNK_FRAMES
        chunk_lengths.append(frames)
        # Corrupt left/right border frames on interior edges to verify border trimming
        # and mark chunk index on bin 2 to verify keep-first aggregation in overlap region.
        beat_out = arr[:, :, 0].copy()
        db_out = arr[:, :, 1].copy()
        if call_idx > 0:
            beat_out[:, :BEAT_THIS_CHUNK_BORDER_FRAMES] = -999.0
        beat_out[:, -BEAT_THIS_CHUNK_BORDER_FRAMES:] = (
            beat_out[:, -BEAT_THIS_CHUNK_BORDER_FRAMES:] if call_idx == 2 else 999.0
        )
        call_idx += 1
        return {"beat": _FakeTensor(beat_out), "downbeat": _FakeTensor(db_out)}

    class _FakeTorchModule(ModuleType):
        def from_numpy(self, arr: NDArray[np.float32]) -> _FakeTensor:
            return _FakeTensor(arr)

        def inference_mode(self) -> contextlib.AbstractContextManager[None]:
            return contextlib.nullcontext()

    class _FakeBeatThisInferenceModule(ModuleType):
        def load_model(self, _path: str, device: str = "cuda") -> object:
            del device
            return _fake_model

    fake_torch = _FakeTorchModule("torch")
    fake_bt_pkg = ModuleType("beat_this")
    fake_bt_inf = _FakeBeatThisInferenceModule("beat_this.inference")

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "beat_this", fake_bt_pkg)
    monkeypatch.setitem(sys.modules, "beat_this.inference", fake_bt_inf)

    total_frames = 3_400
    mel = np.zeros((total_frames, BEAT_THIS_N_MELS), dtype=np.float32)
    mel[:, 0] = np.arange(total_frames, dtype=np.float32) * 0.01
    mel[:, 1] = np.arange(total_frames, dtype=np.float32) * -0.02

    ckpt = tmp_path / "beat_this_final0.ckpt"
    ckpt.write_bytes(b"fake-ckpt")
    act = _run_torch_gpu_checkpoint(ckpt, mel, device_name="cuda")
    assert len(chunk_lengths) == 3
    assert all(n <= BEAT_THIS_MAX_CHUNK_FRAMES for n in chunk_lengths)
    # No border corruption (-999 or +999) leaked into stitched activations!
    np.testing.assert_allclose(act.beat_logits, mel[:, 0], atol=1e-6)
    np.testing.assert_allclose(act.downbeat_logits, mel[:, 1], atol=1e-6)
