"""Comprehensive verification tests for sep_worker: cache, ONNX EPs, DSP, and subprocess pool."""

from __future__ import annotations

import hashlib
import importlib
import os
import time
from typing import TYPE_CHECKING, cast

import numpy as np
import onnxruntime as ort
import pytest
import soundfile

from mashup_studio.contracts import (
    AppDirectoryLayout,
    AudioProcessingError,
    CacheIntegrityError,
    ContractValidationError,
    LicenseComplianceError,
    ModelCheckpointRef,
    ModelLicenseTier,
    StemCacheKey,
    StemCacheStore,
    StemKind,
    StemSeparationParams,
    StemSeparator,
)
from mashup_studio.mir_rhythm import compute_file_sha256
from mashup_studio.model_manager import (
    UVR_MANDATORY_CREDIT,
    ModelCatalogEntry,
    ModelManager,
    ModelTask,
)
from mashup_studio.sep_worker import (
    DiskStemCacheStore,
    JobState,
    ModelInputDomain,
    OnnxStemEngine,
    OverlapMode,
    SeparationCancelledError,
    SeparationEngineConfig,
    SeparationInferenceTelemetry,
    SeparationJobResult,
    SeparationSessionTelemetry,
    SeparationWorkerPool,
    SubprocessStemSeparator,
    compute_sliding_window_starts,
    create_separation_onnx_session,
    numpy_istft,
    numpy_stft,
    raised_cosine_crossfade_weights,
    select_separation_onnx_providers,
    split_overlapping_chunks,
    stitch_crossfaded_chunks,
    validate_overlap,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Pure-Python Minimal Valid ONNX Protobuf Builders (Zero External Downloads)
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


def _onnx_attr_ints(name: str, values: Sequence[int]) -> bytes:
    return (
        _pb_field_str(1, name)
        + b"".join(_pb_field_varint(8, v) for v in values)
        + _pb_field_varint(20, 7)  # AttributeProto.INTS = 7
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


def _wrap_onnx_model(graph_proto: bytes, opset: int = 13) -> bytes:
    opset_import = _pb_field_str(1, "") + _pb_field_varint(2, opset)
    return (
        _pb_field_varint(1, 8)  # ir_version = 8
        + _pb_field_bytes(7, graph_proto)
        + _pb_field_bytes(8, opset_import)
    )


def _build_time_domain_mid_side_onnx(
    *,
    single_vocal_output: bool = False,
    inst_gain: float = 1.0,
) -> bytes:
    """Build a valid ONNX time-domain model extracting center vocals and side instrumental.

    Uses real 1x1 Conv1d weights:
      vocals = 0.5 * (L + R) duplicated to stereo
      instrumental = inst_gain * [0.5 * (L - R), 0.5 * (R - L)]
    When ``inst_gain == 1.0``, exact sum: vocals + instrumental == mix.
    """
    w_vocals = np.array(
        [[[0.5], [0.5]], [[0.5], [0.5]]],
        dtype=np.float32,
    )  # shape (2, 2, 1)
    w_inst = (
        np.array(
            [[[0.5], [-0.5]], [[-0.5], [0.5]]],
            dtype=np.float32,
        )
        * float(inst_gain)
    ).astype(np.float32)

    initializers = [_onnx_tensor_f32("W_vocals", w_vocals)]
    nodes = [_onnx_node("Conv", ["mix", "W_vocals"], ["vocals"], "conv_vocals")]
    outputs = [_onnx_value_info("vocals", [1, 2, "frames"])]

    if not single_vocal_output:
        initializers.append(_onnx_tensor_f32("W_inst", w_inst))
        nodes.append(_onnx_node("Conv", ["mix", "W_inst"], ["instrumental"], "conv_inst"))
        outputs.append(_onnx_value_info("instrumental", [1, 2, "frames"]))

    graph_parts = [_pb_field_bytes(1, node) for node in nodes]
    graph_parts.append(_pb_field_str(2, "time_mid_side_separator"))
    graph_parts.extend(_pb_field_bytes(5, init) for init in initializers)
    graph_parts.append(_pb_field_bytes(11, _onnx_value_info("mix", [1, 2, "frames"])))
    graph_parts.extend(_pb_field_bytes(12, out) for out in outputs)
    return _wrap_onnx_model(b"".join(graph_parts))


def _build_time_domain_boundary_conv_onnx(kernel_size: int = 129) -> bytes:
    """Build a zero-padded multi-tap Conv1d model whose window edges show zero-pad attenuation.

    Higher overlap factors (4..8) heavily downweight segment edges via the Hann window and
    therefore yield strictly better interior fidelity than draft overlap=2.
    """
    assert kernel_size % 2 == 1
    pad = kernel_size // 2
    # Uniform moving average normalized to unity gain on DC/low-frequency interior,
    # while zero-padded boundaries drop toward 0.5x amplitude at sample 0 and N-1.
    kernel = np.zeros((2, 2, kernel_size), dtype=np.float32)
    taps = np.full(kernel_size, 1.0 / float(kernel_size), dtype=np.float32)
    kernel[0, 0, :] = taps
    kernel[1, 1, :] = taps

    node = _onnx_node(
        "Conv",
        ["mix", "W_smooth"],
        ["vocals"],
        "conv_smooth",
        [_onnx_attr_ints("pads", [pad, pad])],
    )
    graph_proto = (
        _pb_field_bytes(1, node)
        + _pb_field_str(2, "edge_sensitive_conv")
        + _pb_field_bytes(5, _onnx_tensor_f32("W_smooth", kernel))
        + _pb_field_bytes(11, _onnx_value_info("mix", [1, 2, "frames"]))
        + _pb_field_bytes(12, _onnx_value_info("vocals", [1, 2, "frames"]))
    )
    return _wrap_onnx_model(graph_proto)


def _build_stft_band_mask_onnx(
    *,
    n_fft: int = 512,
    cutoff_bin: int = 12,
    drop_nyquist: bool = False,
) -> bytes:
    """Build a valid ONNX STFT-domain model applying real frequency masks to (1, 4, F, T)."""
    n_freqs = (n_fft // 2) if drop_nyquist else (n_fft // 2) + 1
    vocal_mask = np.zeros((1, 4, n_freqs, 1), dtype=np.float32)
    inst_mask = np.zeros((1, 4, n_freqs, 1), dtype=np.float32)
    vocal_mask[:, :, cutoff_bin:, :] = 1.0
    inst_mask[:, :, :cutoff_bin, :] = 1.0

    nodes = [
        _onnx_node("Mul", ["spec", "mask_vocals"], ["vocals"], "mul_vocals"),
        _onnx_node("Mul", ["spec", "mask_inst"], ["instrumental"], "mul_inst"),
    ]
    initializers = [
        _onnx_tensor_f32("mask_vocals", vocal_mask),
        _onnx_tensor_f32("mask_inst", inst_mask),
    ]
    freq_dim: int | str = n_freqs if drop_nyquist else "freq"
    graph_parts = [_pb_field_bytes(1, node) for node in nodes]
    graph_parts.append(_pb_field_str(2, "stft_band_mask_separator"))
    graph_parts.extend(_pb_field_bytes(5, init) for init in initializers)
    graph_parts.append(_pb_field_bytes(11, _onnx_value_info("spec", [1, 4, freq_dim, "time"])))
    graph_parts.append(_pb_field_bytes(12, _onnx_value_info("vocals", [1, 4, freq_dim, "time"])))
    graph_parts.append(
        _pb_field_bytes(12, _onnx_value_info("instrumental", [1, 4, freq_dim, "time"]))
    )
    return _wrap_onnx_model(b"".join(graph_parts))


def _build_heavy_conv_onnx(*, hidden_channels: int = 32, kernel_size: int = 31) -> bytes:
    """Build a genuine compute-intensive multi-layer Conv1d ONNX model for cancellation testing."""
    pad = kernel_size // 2
    rng = np.random.default_rng(123)
    w1 = (rng.standard_normal((hidden_channels, 2, kernel_size)) * 0.02).astype(np.float32)
    w2 = (rng.standard_normal((hidden_channels, hidden_channels, kernel_size)) * 0.01).astype(
        np.float32
    )
    w3 = (rng.standard_normal((2, hidden_channels, kernel_size)) * 0.02).astype(np.float32)

    nodes = [
        _onnx_node("Conv", ["mix", "W1"], ["h1"], "conv1", [_onnx_attr_ints("pads", [pad, pad])]),
        _onnx_node("Conv", ["h1", "W2"], ["h2"], "conv2", [_onnx_attr_ints("pads", [pad, pad])]),
        _onnx_node("Conv", ["h2", "W2"], ["h3"], "conv3", [_onnx_attr_ints("pads", [pad, pad])]),
        _onnx_node(
            "Conv", ["h3", "W3"], ["vocals"], "conv4", [_onnx_attr_ints("pads", [pad, pad])]
        ),
    ]
    initializers = [
        _onnx_tensor_f32("W1", w1),
        _onnx_tensor_f32("W2", w2),
        _onnx_tensor_f32("W3", w3),
    ]
    graph_parts = [_pb_field_bytes(1, node) for node in nodes]
    graph_parts.append(_pb_field_str(2, "heavy_conv_separator"))
    graph_parts.extend(_pb_field_bytes(5, init) for init in initializers)
    graph_parts.append(_pb_field_bytes(11, _onnx_value_info("mix", [1, 2, "frames"])))
    graph_parts.append(_pb_field_bytes(12, _onnx_value_info("vocals", [1, 2, "frames"])))
    return _wrap_onnx_model(b"".join(graph_parts))


def _build_drums_only_onnx() -> bytes:
    """Build a valid ONNX time-domain model emitting strictly a single 'drums' stem."""
    w_drums = np.array([[[0.8], [0.0]], [[0.0], [0.8]]], dtype=np.float32)
    node = _onnx_node("Conv", ["mix", "W_drums"], ["drums"], "conv_drums")
    graph_proto = (
        _pb_field_bytes(1, node)
        + _pb_field_str(2, "drums_only_separator")
        + _pb_field_bytes(5, _onnx_tensor_f32("W_drums", w_drums))
        + _pb_field_bytes(11, _onnx_value_info("mix", [1, 2, "frames"]))
        + _pb_field_bytes(12, _onnx_value_info("drums", [1, 2, "frames"]))
    )
    return _wrap_onnx_model(graph_proto)


def _build_invalid_graph_onnx() -> bytes:
    """Valid ModelProto protobuf containing an unknown operator to trigger real InvalidGraph."""
    bad_node = _onnx_node("NonExistentSeparationOp", ["mix"], ["vocals"], "bad_node")
    graph_proto = (
        _pb_field_bytes(1, bad_node)
        + _pb_field_str(2, "invalid_sep_graph")
        + _pb_field_bytes(11, _onnx_value_info("mix", [1, 2, "frames"]))
        + _pb_field_bytes(12, _onnx_value_info("vocals", [1, 2, "frames"]))
    )
    return _wrap_onnx_model(graph_proto)


def _register_and_install_onnx(
    manager: ModelManager,
    model_id: str,
    filename: str,
    onnx_bytes: bytes,
    *,
    output_stems: tuple[StemKind, ...] = (StemKind.VOCALS, StemKind.INSTRUMENTAL),
    tier: ModelLicenseTier = ModelLicenseTier.MIT,
    attribution: str | None = "Test MIT Model",
) -> tuple[ModelCheckpointRef, Path]:
    digest = hashlib.sha256(onnx_bytes).hexdigest()
    ref = ModelCheckpointRef(
        model_id=model_id,
        filename=filename,
        sha256=digest,
        code_license="MIT",
        weights_tier=tier,
        attribution=attribution,
    )
    entry = ModelCatalogEntry(
        checkpoint=ref,
        display_name=model_id,
        family="test_onnx",
        task=ModelTask.VOCAL_SEPARATION,
        output_stems=output_stems,
    )
    manager.register_model(entry, overwrite=True)
    installed = manager.download_model(
        model_id,
        downloader=lambda _e, dst: dst.write_bytes(onnx_bytes),
        overwrite=True,
    )
    return ref, installed.path


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ---------------------------------------------------------------------------
# 1. DiskStemCacheStore & StemCacheStore Protocol Conformance
# ---------------------------------------------------------------------------


def test_disk_stem_cache_store_protocol_memmap_and_quota(tmp_path: Path) -> None:
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
        cache_quota_bytes=20_000,  # fits 2 stems of 1,000 stereo float32 frames (8,000 B each)
    )
    store = DiskStemCacheStore(layout=layout)
    assert isinstance(store, StemCacheStore)
    assert store.cache_dir == layout.cache_dir
    assert store.cache_quota_bytes == 20_000

    src_sha = hashlib.sha256(b"track-alpha").hexdigest()
    model_sha = hashlib.sha256(b"model-v1").hexdigest()
    params = StemSeparationParams(model_id="kuielab-mdx-net-vocals", model_sha256=model_sha)

    key_vocals = StemCacheKey(source_audio_sha256=src_sha, stem_kind=StemKind.VOCALS, params=params)
    key_drums = StemCacheKey(source_audio_sha256=src_sha, stem_kind=StemKind.DRUMS, params=params)
    key_bass = StemCacheKey(source_audio_sha256=src_sha, stem_kind=StemKind.BASS, params=params)

    expected_path = layout.cache_dir / key_vocals.relative_cache_path(".f32")
    assert store.resolve_path(key_vocals) == expected_path
    assert expected_path.parent.parent == layout.stems_cache_dir
    assert store.contains(key_vocals) is False

    rng = np.random.default_rng(7)
    audio_v = rng.standard_normal((1_000, 2)).astype(np.float32)
    audio_d = rng.standard_normal((1_000, 2)).astype(np.float32)
    audio_b = rng.standard_normal((1_000, 2)).astype(np.float32)

    p_v = store.put_stem(key_vocals, audio_v)
    assert p_v == expected_path
    assert store.contains(key_vocals) is True

    mm_v = store.open_memmap(key_vocals)
    assert isinstance(mm_v, np.memmap)
    assert mm_v.dtype == np.float32
    assert mm_v.shape == (1_000, 2)
    assert mm_v.flags.writeable is False
    np.testing.assert_array_equal(mm_v, audio_v)

    # Set distinct older mtime on vocals so quota eviction is strictly deterministic
    os.utime(p_v, (1_000_000_000, 1_000_000_000))
    p_d = store.put_stem(key_drums, audio_d)
    os.utime(p_d, (1_500_000_000, 1_500_000_000))
    assert store.total_cache_bytes() == 16_000

    # Writing third 8,000 B stem pushes total to 24,000 > 20,000 -> evicts oldest (vocals)
    store.put_stem(key_bass, audio_b)
    assert store.total_cache_bytes() <= 20_000
    assert store.contains(key_vocals) is False
    assert store.contains(key_drums) is True
    assert store.contains(key_bass) is True

    # Single stem exceeding entire quota raises AudioProcessingError and leaves no file
    huge_audio = np.zeros((3_000, 2), dtype=np.float32)  # 24,000 B > 20,000 B quota
    key_other = StemCacheKey(source_audio_sha256=src_sha, stem_kind=StemKind.OTHER, params=params)
    with pytest.raises(AudioProcessingError, match="cache_quota_bytes"):
        store.put_stem(key_other, huge_audio)
    assert store.contains(key_other) is False


# ---------------------------------------------------------------------------
# 2. Vendor-Neutral ONNX Provider Priority & Corrupt-Model Discrimination
# ---------------------------------------------------------------------------


def test_select_separation_onnx_providers_cross_platform() -> None:
    # Windows: DirectML -> CUDA -> CPU
    assert select_separation_onnx_providers(
        prefer_gpu=True,
        platform_name="win32",
        available_providers=[
            "CPUExecutionProvider",
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
        ],
    ) == ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")

    assert select_separation_onnx_providers(
        prefer_gpu=True,
        platform_name="win32",
        available_providers=["CPUExecutionProvider", "CUDAExecutionProvider"],
    ) == ("CUDAExecutionProvider", "CPUExecutionProvider")

    # macOS: CoreML -> CPU
    assert select_separation_onnx_providers(
        prefer_gpu=True,
        platform_name="darwin",
        available_providers=["CPUExecutionProvider", "CoreMLExecutionProvider"],
    ) == ("CoreMLExecutionProvider", "CPUExecutionProvider")

    # Linux: CUDA -> CPU
    assert select_separation_onnx_providers(
        prefer_gpu=True,
        platform_name="linux",
        available_providers=["CPUExecutionProvider", "CUDAExecutionProvider"],
    ) == ("CUDAExecutionProvider", "CPUExecutionProvider")

    assert select_separation_onnx_providers(
        prefer_gpu=False,
        platform_name="win32",
        available_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    ) == ("CPUExecutionProvider",)


def test_corrupted_protobuf_and_invalid_graph_never_fallback_to_cpu(tmp_path: Path) -> None:
    corrupt_proto = tmp_path / "truncated.onnx"
    corrupt_proto.write_bytes(b"\x08\x08\x3a\xff\xff\x01corrupted-protobuf-bytes")

    invalid_graph = tmp_path / "invalid_graph.onnx"
    invalid_graph.write_bytes(_build_invalid_graph_onnx())

    empty_file = tmp_path / "empty.onnx"
    empty_file.write_bytes(b"")

    with pytest.raises(CacheIntegrityError, match="empty"):
        create_separation_onnx_session(empty_file)

    proto_calls: list[list[str]] = []

    def tracking_factory(
        path: str,
        *,
        sess_options: ort.SessionOptions,
        providers: list[str],
    ) -> ort.InferenceSession:
        proto_calls.append(list(providers))
        return ort.InferenceSession(path, sess_options=sess_options, providers=providers)

    # Real InvalidProtobuf raises CacheIntegrityError with ZERO CPU fallback retries
    with pytest.raises(CacheIntegrityError, match="corrupted protobuf or invalid graph"):
        create_separation_onnx_session(
            corrupt_proto,
            preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
            allow_cpu_fallback=True,
            session_factory=tracking_factory,
        )
    assert len(proto_calls) == 1

    # Real InvalidGraph raises CacheIntegrityError with ZERO CPU fallback retries
    graph_calls: list[list[str]] = []

    def tracking_graph_factory(
        path: str,
        *,
        sess_options: ort.SessionOptions,
        providers: list[str],
    ) -> ort.InferenceSession:
        graph_calls.append(list(providers))
        return ort.InferenceSession(path, sess_options=sess_options, providers=providers)

    with pytest.raises(CacheIntegrityError, match="corrupted protobuf or invalid graph"):
        create_separation_onnx_session(
            invalid_graph,
            preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
            allow_cpu_fallback=True,
            session_factory=tracking_graph_factory,
        )
    assert len(graph_calls) == 1

    # SHA-256 mismatch raises CacheIntegrityError before loading ONNX session
    valid_path = tmp_path / "valid.onnx"
    valid_path.write_bytes(_build_time_domain_mid_side_onnx())
    with pytest.raises(CacheIntegrityError, match="SHA-256 mismatch"):
        create_separation_onnx_session(valid_path, expected_sha256="0" * 64)


def test_directml_session_options_and_hardware_ep_cpu_fallback(tmp_path: Path) -> None:
    valid_path = tmp_path / "mid_side.onnx"
    valid_path.write_bytes(_build_time_domain_mid_side_onnx())

    observed_options: list[tuple[list[str], bool, object]] = []

    def dml_ep_fail_then_real_cpu(
        path: str,
        *,
        sess_options: ort.SessionOptions,
        providers: list[str],
    ) -> ort.InferenceSession:
        observed_options.append(
            (list(providers), bool(sess_options.enable_mem_pattern), sess_options.execution_mode)
        )
        if "DmlExecutionProvider" in providers:
            capi = importlib.import_module("onnxruntime.capi.onnxruntime_pybind11_state")
            raise capi.EPFail("Simulated DirectML device init failure")
        return ort.InferenceSession(path, sess_options=sess_options, providers=providers)

    handle = create_separation_onnx_session(
        valid_path,
        platform_name="win32",
        available_providers=[
            "DmlExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
        allow_cpu_fallback=True,
        session_factory=dml_ep_fail_then_real_cpu,
    )
    assert len(observed_options) == 2
    # First attempt targeted DirectML with enable_mem_pattern=False and ORT_SEQUENTIAL
    assert observed_options[0][0] == [
        "DmlExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert observed_options[0][1] is False
    assert observed_options[0][2] == ort.ExecutionMode.ORT_SEQUENTIAL

    # Second attempt fell back cleanly to real CPUExecutionProvider
    assert observed_options[1][0] == ["CPUExecutionProvider"]
    assert handle.telemetry.fell_back_to_cpu is True
    assert handle.telemetry.directml_configured is True
    assert handle.telemetry.active_providers == ("CPUExecutionProvider",)
    assert handle.telemetry.fallback_reason is not None
    assert "EPFail" in handle.telemetry.fallback_reason

    # Real ORT silent provider drop respects allow_cpu_fallback
    with pytest.raises(AudioProcessingError, match="allow_cpu_fallback=False"):
        create_separation_onnx_session(
            valid_path,
            preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
            allow_cpu_fallback=False,
        )

    silent_fallback = create_separation_onnx_session(
        valid_path,
        preferred_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        allow_cpu_fallback=True,
    )
    assert silent_fallback.telemetry.fell_back_to_cpu is True
    assert silent_fallback.telemetry.active_providers == ("CPUExecutionProvider",)


def test_hardware_ep_runtime_failure_falls_back_to_cpu(tmp_path: Path) -> None:
    valid_path = tmp_path / "mid_side.onnx"
    valid_path.write_bytes(_build_time_domain_mid_side_onnx())

    class _FlakyGpuSessionWrapper:
        def __init__(self, real_sess: ort.InferenceSession) -> None:
            self._real = real_sess

        def get_inputs(self) -> Sequence[object]:
            return cast("Sequence[object]", self._real.get_inputs())

        def get_outputs(self) -> Sequence[object]:
            return cast("Sequence[object]", self._real.get_outputs())

        def get_providers(self) -> Sequence[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def run(
            self,
            output_names: Sequence[str] | None,
            input_feed: Mapping[str, NDArray[np.float32]],
        ) -> Sequence[object]:
            _ = (output_names, input_feed)
            raise RuntimeError("CUDA out of memory during kernel launch")

    def runtime_failing_gpu_factory(
        path: str,
        *,
        sess_options: ort.SessionOptions,
        providers: list[str],
    ) -> object:
        real_sess = ort.InferenceSession(
            path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        if "CUDAExecutionProvider" in providers:
            return _FlakyGpuSessionWrapper(real_sess)
        return real_sess

    engine = OnnxStemEngine(
        valid_path,
        config=SeparationEngineConfig(
            segment_frames=1_024,
            chunk_frames=4_096,
            crossfade_frames=256,
            preferred_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
            allow_cpu_fallback=True,
        ),
        session_factory=runtime_failing_gpu_factory,
    )
    t = np.arange(2_048, dtype=np.float64) / 48_000.0
    vocal = (0.5 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32)
    mix = np.stack([vocal, vocal], axis=1)

    output = engine.separate_array(mix, stems=[StemKind.VOCALS], overlap=OverlapMode.DRAFT)
    assert output.telemetry.session_telemetry.fell_back_to_cpu is True
    assert output.telemetry.session_telemetry.active_providers == ("CPUExecutionProvider",)
    assert output.telemetry.session_telemetry.fallback_reason is not None
    assert "Runtime EP failure" in output.telemetry.session_telemetry.fallback_reason
    np.testing.assert_allclose(output.stems[StemKind.VOCALS], mix, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Overlap vs. Speed Selector & Partition-of-Unity Reconstruction
# ---------------------------------------------------------------------------


def test_overlap_validation_pass_counts_and_reconstruction_fidelity(tmp_path: Path) -> None:
    assert int(OverlapMode.DRAFT) == 2
    assert int(OverlapMode.BALANCED) == 4
    assert int(OverlapMode.HIGH) == 6
    assert int(OverlapMode.ULTRA) == 8

    for bad_ov in (0, 1, -2, 9, 16):
        with pytest.raises(ContractValidationError, match="overlap"):
            validate_overlap(bad_ov)
    with pytest.raises(ContractValidationError, match="overlap"):
        validate_overlap(True)

    # Pass counts scale directly with overlap factor (hop = segment_frames // overlap)
    hop2, starts2 = compute_sliding_window_starts(4_096, segment_frames=1_024, overlap=2)
    hop4, starts4 = compute_sliding_window_starts(4_096, segment_frames=1_024, overlap=4)
    hop8, starts8 = compute_sliding_window_starts(4_096, segment_frames=1_024, overlap=8)
    assert (hop2, hop4, hop8) == (512, 256, 128)
    assert len(starts2) == 7
    assert len(starts4) == 13
    assert len(starts8) == 25

    # Exact partition-of-unity across every sample (including edges) with real ONNX mid/side model
    mid_side_path = tmp_path / "mid_side.onnx"
    mid_side_path.write_bytes(_build_time_domain_mid_side_onnx())

    t = np.arange(5_000, dtype=np.float64) / 48_000.0
    vocal_mono = (0.45 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    inst_mono = (0.35 * np.cos(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    mix = np.stack([vocal_mono + inst_mono, vocal_mono - inst_mono], axis=1).astype(np.float32)
    expected_vocal = np.stack([vocal_mono, vocal_mono], axis=1)
    expected_inst = np.stack([inst_mono, -inst_mono], axis=1)

    engine = OnnxStemEngine(
        mid_side_path,
        config=SeparationEngineConfig(
            segment_frames=1_024,
            chunk_frames=8_192,
            crossfade_frames=256,
            prefer_gpu=False,
        ),
    )

    pass_counts: dict[OverlapMode, int] = {}
    for mode in (OverlapMode.DRAFT, OverlapMode.BALANCED, OverlapMode.HIGH, OverlapMode.ULTRA):
        out = engine.separate_array(
            mix,
            stems=[StemKind.VOCALS, StemKind.INSTRUMENTAL],
            overlap=mode,
        )
        pass_counts[mode] = out.telemetry.forward_passes
        assert out.telemetry.overlap == int(mode)
        assert out.telemetry.hop_frames == 1_024 // int(mode)
        np.testing.assert_allclose(out.stems[StemKind.VOCALS], expected_vocal, atol=1e-5)
        np.testing.assert_allclose(out.stems[StemKind.INSTRUMENTAL], expected_inst, atol=1e-5)

    assert (
        pass_counts[OverlapMode.DRAFT]
        < pass_counts[OverlapMode.BALANCED]
        < pass_counts[OverlapMode.HIGH]
        < pass_counts[OverlapMode.ULTRA]
    )

    # Higher overlap (4..8) strictly reduces segment-edge Conv1d artifacts vs draft overlap=2
    edge_model_path = tmp_path / "edge_conv.onnx"
    edge_model_path.write_bytes(_build_time_domain_boundary_conv_onnx(kernel_size=129))
    edge_engine = OnnxStemEngine(
        edge_model_path,
        config=SeparationEngineConfig(
            segment_frames=512,
            chunk_frames=4_096,
            crossfade_frames=256,
            prefer_gpu=False,
        ),
    )
    dc_signal = np.ones((2_048, 2), dtype=np.float32)
    out_draft = edge_engine.separate_array(dc_signal, stems=[StemKind.VOCALS], overlap=2)
    out_balanced = edge_engine.separate_array(dc_signal, stems=[StemKind.VOCALS], overlap=4)
    out_ultra = edge_engine.separate_array(dc_signal, stems=[StemKind.VOCALS], overlap=8)

    # Evaluate interior [512:1536] where true moving-average response of constant 1.0 is exactly 1.0
    rmse_draft = float(np.sqrt(np.mean((out_draft.stems[StemKind.VOCALS][512:1536] - 1.0) ** 2)))
    rmse_balanced = float(
        np.sqrt(np.mean((out_balanced.stems[StemKind.VOCALS][512:1536] - 1.0) ** 2))
    )
    rmse_ultra = float(np.sqrt(np.mean((out_ultra.stems[StemKind.VOCALS][512:1536] - 1.0) ** 2)))
    assert rmse_ultra < rmse_balanced < rmse_draft


def test_phase_exact_subtraction_overrides_softened_two_stem_direct_instrumental(
    tmp_path: Path,
) -> None:
    """Two-stem ONNX model with softened direct instrumental obeys phase_exact_subtraction flag."""
    softened_model = tmp_path / "softened_two_stem.onnx"
    softened_model.write_bytes(_build_time_domain_mid_side_onnx(inst_gain=0.5))

    t = np.arange(4_096, dtype=np.float64) / 48_000.0
    v_mono = (0.45 * np.sin(2.0 * np.pi * 800.0 * t)).astype(np.float32)
    i_mono = (0.40 * np.cos(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    mix = np.stack([v_mono + i_mono, v_mono - i_mono], axis=1).astype(np.float32)
    expected_full_inst = np.stack([i_mono, -i_mono], axis=1)

    engine = OnnxStemEngine(
        softened_model,
        config=SeparationEngineConfig(
            segment_frames=1_024,
            chunk_frames=4_096,
            crossfade_frames=256,
            prefer_gpu=False,
        ),
    )

    # With phase_exact_subtraction=True, polarity-inverted subtraction overrides softened direct out
    out_exact = engine.separate_array(
        mix,
        stems=[StemKind.VOCALS, StemKind.INSTRUMENTAL],
        overlap=OverlapMode.BALANCED,
        phase_exact_subtraction=True,
    )
    exact_sum = out_exact.stems[StemKind.VOCALS] + out_exact.stems[StemKind.INSTRUMENTAL]
    exact_null_err = float(np.max(np.abs(exact_sum - mix)))
    assert exact_null_err < 1e-5
    np.testing.assert_allclose(
        out_exact.stems[StemKind.INSTRUMENTAL], expected_full_inst, atol=1e-5
    )

    # With phase_exact_subtraction=False, direct neural instrumental (0.5x softened) is preserved
    out_direct = engine.separate_array(
        mix,
        stems=[StemKind.VOCALS, StemKind.INSTRUMENTAL],
        overlap=OverlapMode.BALANCED,
        phase_exact_subtraction=False,
    )
    direct_sum = out_direct.stems[StemKind.VOCALS] + out_direct.stems[StemKind.INSTRUMENTAL]
    direct_null_err = float(np.max(np.abs(direct_sum - mix)))
    assert direct_null_err == pytest.approx(0.20, abs=1e-4)
    np.testing.assert_allclose(
        out_direct.stems[StemKind.INSTRUMENTAL], 0.5 * expected_full_inst, atol=1e-5
    )


# ---------------------------------------------------------------------------
# 4. Raised-Cosine Crossfaded Chunk Stitching
# ---------------------------------------------------------------------------


def test_stitch_crossfaded_chunks_unity_sum_and_boundary_continuity() -> None:
    fade_in, fade_out = raised_cosine_crossfade_weights(512)
    assert fade_in.shape == (512,)
    assert fade_out.shape == (512,)
    np.testing.assert_allclose(fade_in + fade_out, np.ones(512, dtype=np.float64), atol=1e-12)
    assert fade_in[0] < 1e-4
    assert fade_in[-1] > 1.0 - 1e-4

    # Exact identity round-trip across arbitrary non-aligned lengths
    t = np.arange(10_337, dtype=np.float64) / 48_000.0
    stereo = np.stack(
        [0.6 * np.sin(2.0 * np.pi * 330.0 * t), 0.4 * np.cos(2.0 * np.pi * 550.0 * t)],
        axis=1,
    ).astype(np.float32)
    chunks = split_overlapping_chunks(stereo, chunk_frames=3_000, crossfade_frames=400)
    assert len(chunks) == 4
    stitched = stitch_crossfaded_chunks(
        [c.audio for c in chunks],
        crossfade_frames=400,
        total_frames=stereo.shape[0],
    )
    assert stitched.shape == stereo.shape
    assert stitched.dtype == np.float32
    np.testing.assert_allclose(stitched, stereo, atol=1e-6)

    # Boundary discontinuity comparison: crossfaded stitching vs uncrossfaded concatenation
    chunk_a = np.full((2_000, 2), 0.10, dtype=np.float32)
    chunk_b = np.full((2_000, 2), 0.35, dtype=np.float32)  # +0.25 step offset across chunks
    crossfade = 400

    # Uncrossfaded concatenation has a harsh 0.25 step click at the seam
    naive_concat = np.concatenate([chunk_a, chunk_b[crossfade:]], axis=0)
    naive_max_step = float(np.max(np.abs(np.diff(naive_concat[:, 0]))))
    assert naive_max_step == pytest.approx(0.25, abs=1e-6)

    # Raised-cosine crossfade eliminates the step discontinuity completely
    smooth = stitch_crossfaded_chunks([chunk_a, chunk_b], crossfade_frames=crossfade)
    assert smooth.shape == (3_600, 2)
    smooth_max_step = float(np.max(np.abs(np.diff(smooth[:, 0]))))
    assert smooth_max_step < 0.0012  # > 200x reduction vs 0.25 step jump
    assert smooth[0, 0] == pytest.approx(0.10, abs=1e-6)
    assert smooth[-1, 0] == pytest.approx(0.35, abs=1e-6)
    # Transition across the overlap region is strictly monotonic
    overlap_slice = smooth[1_600:2_000, 0]
    assert np.all(np.diff(overlap_slice) >= -1e-7)


# ---------------------------------------------------------------------------
# 5. Pure-NumPy STFT / iSTFT Framing & Real STFT-Domain ONNX Inference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("drop_nyquist", [False, True])
def test_pure_numpy_stft_istft_and_stft_domain_onnx_separation(
    tmp_path: Path,
    drop_nyquist: bool,
) -> None:
    sr = 48_000
    n_fft = 512
    hop = 128
    n_samples = 8_192
    t = np.arange(n_samples, dtype=np.float64) / sr

    # Low 280 Hz bass tone (bin ~3) + high 3,750 Hz vocal tone (bin ~40)
    low_tone = (0.45 * np.sin(2.0 * np.pi * 280.0 * t)).astype(np.float32)
    high_tone = (0.45 * np.sin(2.0 * np.pi * 3_750.0 * t)).astype(np.float32)
    bass_stereo = np.stack([low_tone, low_tone], axis=1)
    vocal_stereo = np.stack([high_tone, high_tone], axis=1)
    mix = (bass_stereo + vocal_stereo).astype(np.float32)

    # Pure-NumPy STFT -> iSTFT exact round-trip reconstruction
    spec = numpy_stft(mix, n_fft=n_fft, hop_length=hop, center=True)
    assert spec.dtype == np.complex64
    assert spec.shape[0] == 2
    assert spec.shape[1] == (n_fft // 2) + 1
    recon = numpy_istft(spec, n_fft=n_fft, hop_length=hop, length=n_samples, center=True)
    assert recon.shape == mix.shape
    assert recon.dtype == np.float32
    np.testing.assert_allclose(recon, mix, atol=1e-5)

    # Real STFT-domain ONNX model separates bass (< bin 12) from vocals (>= bin 12)
    stft_model_path = tmp_path / f"stft_mask_{'nyq_drop' if drop_nyquist else 'full'}.onnx"
    stft_model_path.write_bytes(
        _build_stft_band_mask_onnx(n_fft=n_fft, cutoff_bin=12, drop_nyquist=drop_nyquist)
    )
    engine = OnnxStemEngine(
        stft_model_path,
        config=SeparationEngineConfig(
            segment_frames=2_048,
            chunk_frames=4_096,
            crossfade_frames=512,
            input_domain=ModelInputDomain.AUTO,
            n_fft=n_fft,
            hop_length=hop,
            prefer_gpu=False,
        ),
    )
    assert engine.resolved_domain is ModelInputDomain.STFT

    output = engine.separate_array(
        mix,
        stems=[StemKind.VOCALS, StemKind.INSTRUMENTAL],
        overlap=OverlapMode.BALANCED,
    )
    assert output.telemetry.chunk_count == 3
    assert output.telemetry.input_domain is ModelInputDomain.STFT

    # Interior frames show strong separation between high vocal sine and low bass sine
    trim = 1_024
    v_diff = output.stems[StemKind.VOCALS][trim:-trim] - vocal_stereo[trim:-trim]
    i_diff = output.stems[StemKind.INSTRUMENTAL][trim:-trim] - bass_stereo[trim:-trim]
    v_err = float(np.sqrt(np.mean(v_diff**2)))
    i_err = float(np.sqrt(np.mean(i_diff**2)))
    assert v_err < 0.015
    assert i_err < 0.015


# ---------------------------------------------------------------------------
# 6. Spawned OS Subprocess End-to-End StemSeparator & Zero-Copy Memmap
# ---------------------------------------------------------------------------


def test_subprocess_stem_separator_end_to_end_and_zero_copy_memmap(tmp_path: Path) -> None:
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout)

    # Install a real MIT_ATTRIBUTION UVR-style ONNX model (single-output vocals + phase subtraction)
    onnx_bytes = _build_time_domain_mid_side_onnx(single_vocal_output=True)
    ref, _model_path = _register_and_install_onnx(
        model_mgr,
        "uvr-test-mdx-vocals",
        "UVR-Test-MDX-Vocals.onnx",
        onnx_bytes,
        output_stems=(StemKind.VOCALS,),
        tier=ModelLicenseTier.MIT_ATTRIBUTION,
        attribution=UVR_MANDATORY_CREDIT,
    )

    # Write real stereo WAV source track (center vocals + side instrumental)
    sr = 48_000
    n_frames = 12_000
    t = np.arange(n_frames, dtype=np.float64) / sr
    v_mono = (0.5 * np.sin(2.0 * np.pi * 700.0 * t)).astype(np.float32)
    i_mono = (0.4 * np.cos(2.0 * np.pi * 180.0 * t)).astype(np.float32)
    mix = np.stack([v_mono + i_mono, v_mono - i_mono], axis=1).astype(np.float32)

    wav_path = tmp_path / "mashup_source.wav"
    soundfile.write(str(wav_path), mix, sr, subtype="FLOAT")
    source_sha = compute_file_sha256(wav_path)

    params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=sr,
        overlap=int(OverlapMode.BALANCED),
        phase_exact_subtraction=True,
    )

    cfg = SeparationEngineConfig(
        segment_frames=2_048,
        chunk_frames=6_000,
        crossfade_frames=512,
        prefer_gpu=False,
    )

    with SubprocessStemSeparator(
        model_manager=model_mgr,
        cache_store=cache_store,
        engine_config=cfg,
        max_workers=2,
    ) as separator:
        assert isinstance(separator, StemSeparator)

        job = separator.submit_separation(
            wav_path,
            source_sha,
            params,
            [StemKind.VOCALS, StemKind.INSTRUMENTAL],
        )
        job_result = job.result(timeout=30.0)
        assert job.state is JobState.SUCCEEDED
        # Executed in a genuine separate OS subprocess (distinct PID)
        assert job_result.worker_pid != os.getpid()
        assert job_result.telemetry.chunk_count >= 2
        assert job_result.telemetry.overlap == 4

        # Verify stems via zero-copy numpy.memmap directly from DiskStemCacheStore
        v_key = job_result.stem_keys[StemKind.VOCALS]
        i_key = job_result.stem_keys[StemKind.INSTRUMENTAL]
        assert cache_store.contains(v_key)
        assert cache_store.contains(i_key)

        v_mm = cache_store.open_memmap(v_key)
        i_mm = cache_store.open_memmap(i_key)
        assert isinstance(v_mm, np.memmap)
        assert isinstance(i_mm, np.memmap)
        assert v_mm.shape == (n_frames, 2)
        assert i_mm.shape == (n_frames, 2)
        np.testing.assert_allclose(v_mm, np.stack([v_mono, v_mono], axis=1), atol=1e-5)
        np.testing.assert_allclose(i_mm, np.stack([i_mono, -i_mono], axis=1), atol=1e-5)
        # Vocal + phase-subtracted instrumental reconstructs original mix cleanly
        np.testing.assert_allclose(v_mm + i_mm, mix, atol=1e-5)

        # Calling Protocol method `separate(...)` hits disk cache immediately
        cached_keys = separator.separate(
            wav_path,
            source_sha,
            params,
            [StemKind.VOCALS, StemKind.INSTRUMENTAL],
        )
        assert cached_keys == {StemKind.VOCALS: v_key, StemKind.INSTRUMENTAL: i_key}

    assert separator.pool.is_closed is True


def test_subprocess_corrupt_model_and_blocked_model_propagate_domain_errors(tmp_path: Path) -> None:
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout)

    # Write a real InvalidGraph ONNX file whose SHA-256 matches its registered ref
    bad_graph_bytes = _build_invalid_graph_onnx()
    bad_ref, _ = _register_and_install_onnx(
        model_mgr,
        "broken-graph-test",
        "broken_graph_test.onnx",
        bad_graph_bytes,
    )

    wav_path = tmp_path / "short.wav"
    soundfile.write(str(wav_path), np.zeros((2_048, 2), dtype=np.float32), 48_000, subtype="FLOAT")
    src_sha = compute_file_sha256(wav_path)

    bad_params = StemSeparationParams(
        model_id=bad_ref.model_id,
        model_sha256=bad_ref.sha256,
        sample_rate_hz=48_000,
        overlap=2,
    )
    blocked_params = StemSeparationParams(
        model_id="htdemucs_ft",
        model_sha256=hashlib.sha256(b"blocked").hexdigest(),
        sample_rate_hz=48_000,
        overlap=2,
    )

    with SubprocessStemSeparator(
        model_manager=model_mgr,
        cache_store=cache_store,
        engine_config=SeparationEngineConfig(
            segment_frames=1_024, chunk_frames=4_096, crossfade_frames=256, prefer_gpu=False
        ),
        max_workers=1,
    ) as separator:
        # InvalidGraph inside spawned child raises CacheIntegrityError across IPC (no CPU fallback)
        with pytest.raises(CacheIntegrityError, match="corrupted protobuf or invalid graph"):
            separator.separate(wav_path, src_sha, bad_params, [StemKind.VOCALS])

        # Non-commercial HTDemucs raises LicenseComplianceError
        with pytest.raises(LicenseComplianceError):
            separator.separate(wav_path, src_sha, blocked_params, [StemKind.VOCALS])

        # Source audio SHA-256 mismatch raises CacheIntegrityError across IPC
        valid_ref, _ = _register_and_install_onnx(
            model_mgr,
            "valid-src-sha-check",
            "valid_src_sha_check.onnx",
            _build_time_domain_mid_side_onnx(),
        )
        valid_params = StemSeparationParams(
            model_id=valid_ref.model_id,
            model_sha256=valid_ref.sha256,
            sample_rate_hz=48_000,
            overlap=2,
        )
        wrong_src_sha = "f" * 64
        with pytest.raises(CacheIntegrityError, match="Source audio SHA-256 mismatch"):
            separator.separate(wav_path, wrong_src_sha, valid_params, [StemKind.VOCALS])


# ---------------------------------------------------------------------------
# 7. Real Mid-Flight OS Subprocess Cancellation & Pool Recovery
# ---------------------------------------------------------------------------


def test_real_mid_flight_subprocess_cancellation_and_pool_recovery(tmp_path: Path) -> None:
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout)

    heavy_ref, heavy_path = _register_and_install_onnx(
        model_mgr,
        "heavy-cancel-test",
        "heavy_cancel_test.onnx",
        _build_heavy_conv_onnx(hidden_channels=48, kernel_size=31),
        output_stems=(StemKind.VOCALS,),
    )
    fast_ref, fast_path = _register_and_install_onnx(
        model_mgr,
        "fast-recovery-test",
        "fast_recovery_test.onnx",
        _build_time_domain_mid_side_onnx(),
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )

    # 8-second stereo WAV: segment_frames=2048 & overlap=8 runs heavy Conv1d for seconds
    sr = 48_000
    long_frames = sr * 8
    rng = np.random.default_rng(99)
    long_mix = (0.25 * rng.standard_normal((long_frames, 2))).astype(np.float32)
    long_wav = tmp_path / "long_mix.wav"
    soundfile.write(str(long_wav), long_mix, sr, subtype="FLOAT")
    long_sha = compute_file_sha256(long_wav)

    short_t = np.arange(4_096, dtype=np.float64) / sr
    v_sig = (0.5 * np.sin(2.0 * np.pi * 500.0 * short_t)).astype(np.float32)
    short_mix = np.stack([v_sig, v_sig], axis=1)
    short_wav = tmp_path / "short_mix.wav"
    soundfile.write(str(short_wav), short_mix, sr, subtype="FLOAT")
    short_sha = compute_file_sha256(short_wav)

    heavy_params = StemSeparationParams(
        model_id=heavy_ref.model_id,
        model_sha256=heavy_ref.sha256,
        sample_rate_hz=sr,
        overlap=int(OverlapMode.ULTRA),
    )
    fast_params = StemSeparationParams(
        model_id=fast_ref.model_id,
        model_sha256=fast_ref.sha256,
        sample_rate_hz=sr,
        overlap=int(OverlapMode.DRAFT),
    )

    with SeparationWorkerPool(max_workers=1) as pool:
        # 1. Start heavy real ONNX job + enqueue a second job behind it
        running_job = pool.submit(
            source_path=long_wav,
            source_audio_sha256=long_sha,
            params=heavy_params,
            stems=[StemKind.VOCALS],
            model_path=heavy_path,
            model_checkpoint=heavy_ref,
            cache_dir=cache_store.cache_dir,
            config=SeparationEngineConfig(
                segment_frames=2_048,
                chunk_frames=sr * 4,
                crossfade_frames=512,
                prefer_gpu=False,
            ),
        )
        queued_job = pool.submit(
            source_path=short_wav,
            source_audio_sha256=short_sha,
            params=fast_params,
            stems=[StemKind.VOCALS],
            model_path=fast_path,
            model_checkpoint=fast_ref,
            cache_dir=cache_store.cache_dir,
            config=SeparationEngineConfig(
                segment_frames=1_024,
                chunk_frames=4_096,
                crossfade_frames=256,
                prefer_gpu=False,
            ),
        )

        # Cancel queued job before it ever spawns a process
        state_before_cancel = queued_job.state
        assert state_before_cancel is JobState.QUEUED
        assert queued_job.cancel() is True
        state_after_cancel = queued_job.state
        assert state_after_cancel is JobState.CANCELLED
        assert queued_job.worker_pid is None
        with pytest.raises(SeparationCancelledError):
            queued_job.result()

        # Wait for the real spawned child process of running_job to report live execution
        assert running_job.wait_until_running(timeout=20.0) is True
        child_pid = running_job.worker_pid
        assert child_pid is not None
        assert child_pid != os.getpid()
        assert _is_pid_alive(child_pid) is True

        # Cancel mid-flight!
        assert running_job.cancel(grace_seconds=1.0) is True
        assert running_job.state is JobState.CANCELLED
        with pytest.raises(SeparationCancelledError):
            running_job.result()

        # Verify child OS PID is completely dead and reaped (zero zombies)
        deadline = time.monotonic() + 2.0
        while _is_pid_alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert _is_pid_alive(child_pid) is False

        # Zero leftover temp files and pool slot cleanly freed
        leftover_tmps = (
            list(cache_store.stems_dir.rglob("*.tmp")) if cache_store.stems_dir.exists() else []
        )
        assert leftover_tmps == []
        assert pool.active_count == 0
        assert pool.queued_count == 0

        # 2. Pool remains completely healthy for subsequent jobs
        recovery_job = pool.submit(
            source_path=short_wav,
            source_audio_sha256=short_sha,
            params=fast_params,
            stems=[StemKind.VOCALS, StemKind.INSTRUMENTAL],
            model_path=fast_path,
            model_checkpoint=fast_ref,
            cache_dir=cache_store.cache_dir,
            config=SeparationEngineConfig(
                segment_frames=1_024,
                chunk_frames=4_096,
                crossfade_frames=256,
                prefer_gpu=False,
            ),
        )
        res = recovery_job.result(timeout=30.0)
        assert recovery_job.state is JobState.SUCCEEDED
        assert res.worker_pid != os.getpid()
        assert res.worker_pid != child_pid

        recovered_vocals = cache_store.open_memmap(res.stem_keys[StemKind.VOCALS])
        np.testing.assert_allclose(recovered_vocals, short_mix, atol=1e-5)

        # 3. Rapid immediate submit() -> cancel() completes cleanly without leaked SIGTERM handlers
        for _ in range(3):
            rapid_job = pool.submit(
                source_path=short_wav,
                source_audio_sha256=short_sha,
                params=fast_params,
                stems=[StemKind.VOCALS],
                model_path=fast_path,
                model_checkpoint=fast_ref,
                cache_dir=cache_store.cache_dir,
                config=SeparationEngineConfig(
                    segment_frames=1_024,
                    chunk_frames=4_096,
                    crossfade_frames=256,
                    prefer_gpu=False,
                ),
            )
            rapid_job.cancel(grace_seconds=0.5)
            assert rapid_job.is_done is True
            assert rapid_job.state in (JobState.CANCELLED, JobState.SUCCEEDED)
        assert pool.active_count == 0

        # Ensure cast import is clean if needed
        _ = cast("StemCacheStore", cache_store)


def test_child_entrypoint_restores_previous_sigterm_handler(tmp_path: Path) -> None:
    """_separation_child_entrypoint must restore prior SIGTERM handler in finally."""
    import multiprocessing
    import signal

    from mashup_studio.sep_worker import _separation_child_entrypoint, _WorkerTaskPayload

    prev_handler = signal.getsignal(signal.SIGTERM)
    parent_conn, child_conn = multiprocessing.Pipe(duplex=False)
    try:
        bad_payload = _WorkerTaskPayload(
            job_id="sigterm-restore-check",
            source_path=str(tmp_path / "nonexistent.wav"),
            source_audio_sha256="0" * 64,
            params=StemSeparationParams(
                model_id="kuielab-test",
                model_sha256="1" * 64,
                sample_rate_hz=48_000,
                overlap=2,
            ),
            stems=(StemKind.VOCALS,),
            model_path=str(tmp_path / "missing.onnx"),
            model_checkpoint=ModelCheckpointRef(
                model_id="kuielab-test",
                filename="missing.onnx",
                sha256="1" * 64,
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
            ),
            cache_dir=str(tmp_path / "cache"),
            cache_quota_bytes=None,
            config=SeparationEngineConfig(
                segment_frames=1_024, chunk_frames=4_096, crossfade_frames=256, prefer_gpu=False
            ),
            allow_gpl_external_data=False,
            allow_unstated_verify=False,
        )
        _separation_child_entrypoint(bad_payload, child_conn)
        assert signal.getsignal(signal.SIGTERM) == prev_handler
    finally:
        parent_conn.close()


def test_subprocess_two_stage_dry_vocal_and_bleed_gate_end_to_end(tmp_path: Path) -> None:
    """SubprocessStemSeparator wires two_stage_dry_vocal & bleed_gate_enabled with distinct keys."""
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout)

    # Identity-passthrough vocal extractor + side instrumental (model passes stereo vocal mix)
    # Build a 2-stem ONNX model where 'vocals' keeps center lead + stereo backing + reverb + bleed,
    # and 'instrumental' carries a quiet side instrument so both stages have genuine DSP signal.
    sr = 48_000
    n_frames = int(2.4 * sr)
    t = np.arange(n_frames, dtype=np.float64) / sr

    # Active lead vocal burst in [0.2s, 0.8s] (center-panned)
    lead_env = np.where((t >= 0.20) & (t <= 0.80), 1.0, 0.0)
    lead_sig = 0.45 * lead_env * np.sin(2.0 * np.pi * 620.0 * t)

    # Late decaying reverb tail in [0.82s, 1.35s] (center-panned, decaying exponentially)
    tail_t = np.maximum(0.0, t - 0.80)
    reverb_env = np.where((t > 0.80) & (t <= 1.35), 0.14 * np.exp(-tail_t / 0.25), 0.0)
    reverb_sig = reverb_env * np.sin(2.0 * np.pi * 620.0 * t)

    # Wide stereo backing harmony during [0.2s, 0.8s] (anti-phase L/R)
    backing_l = 0.25 * lead_env * np.sin(2.0 * np.pi * 930.0 * t)
    backing_r = -backing_l

    # Faint ghost hi-hat bleed during vocal pause [1.6s, 2.2s] (~-44 dBFS)
    pause_mask = (t >= 1.60) & (t <= 2.20)
    ghost_bleed = np.where(pause_mask, 0.004 * np.sin(2.0 * np.pi * 6_500.0 * t), 0.0)

    vocal_l = (lead_sig + reverb_sig + backing_l + ghost_bleed).astype(np.float32)
    vocal_r = (lead_sig + reverb_sig + backing_r + ghost_bleed).astype(np.float32)
    stereo_mix = np.stack([vocal_l, vocal_r], axis=1)

    wav_path = tmp_path / "vocal_post_source.wav"
    soundfile.write(str(wav_path), stereo_mix, sr, subtype="FLOAT")
    source_sha = compute_file_sha256(wav_path)

    # Identity 2-channel vocal model so extracted vocal == stereo_mix cleanly before post-processing
    w_ident = np.array([[[1.0], [0.0]], [[0.0], [1.0]]], dtype=np.float32)
    node = _onnx_node("Conv", ["mix", "W_id"], ["vocals"], "conv_id")
    graph_proto = (
        _pb_field_bytes(1, node)
        + _pb_field_str(2, "identity_vocal_extractor")
        + _pb_field_bytes(5, _onnx_tensor_f32("W_id", w_ident))
        + _pb_field_bytes(11, _onnx_value_info("mix", [1, 2, "frames"]))
        + _pb_field_bytes(12, _onnx_value_info("vocals", [1, 2, "frames"]))
    )
    ref, _ = _register_and_install_onnx(
        model_mgr,
        "vocal-post-onnx",
        "vocal_post_onnx.onnx",
        _wrap_onnx_model(graph_proto),
        output_stems=(StemKind.VOCALS,),
    )

    cfg = SeparationEngineConfig(
        segment_frames=8_192,
        chunk_frames=n_frames,
        crossfade_frames=512,
        prefer_gpu=False,
    )
    raw_params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=sr,
        overlap=2,
        two_stage_dry_vocal=False,
        bleed_gate_enabled=False,
    )
    dry_params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=sr,
        overlap=2,
        two_stage_dry_vocal=True,
        bleed_gate_enabled=False,
    )
    gate_params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=sr,
        overlap=2,
        two_stage_dry_vocal=False,
        bleed_gate_enabled=True,
    )
    both_params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=sr,
        overlap=2,
        two_stage_dry_vocal=True,
        bleed_gate_enabled=True,
    )

    with SubprocessStemSeparator(
        model_manager=model_mgr,
        cache_store=cache_store,
        engine_config=cfg,
        max_workers=2,
    ) as separator:
        # 1. Raw extraction baseline
        raw_keys = separator.separate(wav_path, source_sha, raw_params, [StemKind.VOCALS])
        raw_vocal = np.array(cache_store.open_memmap(raw_keys[StemKind.VOCALS]))

        # 2. two_stage_dry_vocal=True populates LEAD_VOCALS, VOCALS, and BACKING_VOCALS
        dry_keys = separator.separate(
            wav_path,
            source_sha,
            dry_params,
            [StemKind.VOCALS, StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS],
        )
        assert dry_keys[StemKind.VOCALS].digest() != raw_keys[StemKind.VOCALS].digest()
        dry_telemetry = separator.last_telemetry
        assert dry_telemetry is not None
        assert dry_telemetry.two_stage_dry_vocal is True
        assert dry_telemetry.bleed_gate_enabled is False

        dry_voc = np.array(cache_store.open_memmap(dry_keys[StemKind.VOCALS]))
        dry_lead = np.array(cache_store.open_memmap(dry_keys[StemKind.LEAD_VOCALS]))
        backing = np.array(cache_store.open_memmap(dry_keys[StemKind.BACKING_VOCALS]))
        # H-7: VOCALS preserves full Stage-0 vocal while LEAD_VOCALS holds the dry lead vocal
        np.testing.assert_allclose(dry_voc, raw_vocal, atol=1e-5)
        assert not np.allclose(dry_voc, dry_lead, atol=1e-2)

        # Reverb tail [0.95s..1.30s] is attenuated vs raw vocal; backing harmony captured separately
        tail_lo, tail_hi = int(0.95 * sr), int(1.30 * sr)
        raw_tail_rms = float(np.sqrt(np.mean(raw_vocal[tail_lo:tail_hi] ** 2)))
        dry_tail_rms = float(np.sqrt(np.mean(dry_lead[tail_lo:tail_hi] ** 2)))
        assert dry_tail_rms < raw_tail_rms * 0.75
        backing_active_rms = float(np.sqrt(np.mean(backing[int(0.30 * sr) : int(0.70 * sr)] ** 2)))
        assert backing_active_rms > 0.10

        # 3. bleed_gate_enabled=True attenuates faint vocal-pause ghost bleed under distinct key
        gate_keys = separator.separate(wav_path, source_sha, gate_params, [StemKind.VOCALS])
        assert gate_keys[StemKind.VOCALS].digest() not in {
            raw_keys[StemKind.VOCALS].digest(),
            dry_keys[StemKind.VOCALS].digest(),
        }
        gate_telemetry = separator.last_telemetry
        assert gate_telemetry is not None
        assert gate_telemetry.bleed_gate_enabled is True

        gated_voc = np.array(cache_store.open_memmap(gate_keys[StemKind.VOCALS]))
        pause_lo, pause_hi = int(1.75 * sr), int(2.15 * sr)
        raw_pause_rms = float(np.sqrt(np.mean(raw_vocal[pause_lo:pause_hi] ** 2)))
        gated_pause_rms = float(np.sqrt(np.mean(gated_voc[pause_lo:pause_hi] ** 2)))
        assert gated_pause_rms < raw_pause_rms * 0.25

        # Active lead vocal burst [0.35s..0.70s] remains strong
        act_lo, act_hi = int(0.35 * sr), int(0.70 * sr)
        gated_act_rms = float(np.sqrt(np.mean(gated_voc[act_lo:act_hi] ** 2)))
        assert gated_act_rms > 0.25

        # 4. Both flags enabled simultaneously produce a fourth distinct cached artifact
        both_keys = separator.separate(
            wav_path,
            source_sha,
            both_params,
            [StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS],
        )
        assert both_keys[StemKind.LEAD_VOCALS].digest() != dry_keys[StemKind.LEAD_VOCALS].digest()
        both_telemetry = separator.last_telemetry
        assert both_telemetry is not None
        assert both_telemetry.two_stage_dry_vocal is True
        assert both_telemetry.bleed_gate_enabled is True

        # 5. Interference-assisted bleed gating with a 2-stem model emitting INSTRUMENTAL
        two_stem_ref, _ = _register_and_install_onnx(
            model_mgr,
            "two-stem-bleed-onnx",
            "two_stem_bleed_onnx.onnx",
            _build_time_domain_mid_side_onnx(),
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
        )
        two_stem_gate_params = StemSeparationParams(
            model_id=two_stem_ref.model_id,
            model_sha256=two_stem_ref.sha256,
            sample_rate_hz=sr,
            overlap=2,
            bleed_gate_enabled=True,
        )
        two_stem_keys = separator.separate(
            wav_path,
            source_sha,
            two_stem_gate_params,
            [StemKind.VOCALS, StemKind.INSTRUMENTAL],
        )
        assert cache_store.contains(two_stem_keys[StemKind.VOCALS])
        assert cache_store.contains(two_stem_keys[StemKind.INSTRUMENTAL])
        two_stem_telemetry = separator.last_telemetry
        assert two_stem_telemetry is not None
        assert two_stem_telemetry.bleed_gate_enabled is True


def test_two_stage_dry_vocal_errors_when_model_produces_no_vocal_stem(tmp_path: Path) -> None:
    """two_stage_dry_vocal=True must raise AudioProcessingError before caching if no vocal stem."""
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout)

    drums_ref, _ = _register_and_install_onnx(
        model_mgr,
        "drums-only-onnx",
        "drums_only_onnx.onnx",
        _build_drums_only_onnx(),
        output_stems=(StemKind.DRUMS,),
    )

    wav_path = tmp_path / "drums_only.wav"
    soundfile.write(str(wav_path), np.ones((2_048, 2), dtype=np.float32) * 0.2, 48_000)
    src_sha = compute_file_sha256(wav_path)

    params = StemSeparationParams(
        model_id=drums_ref.model_id,
        model_sha256=drums_ref.sha256,
        sample_rate_hz=48_000,
        overlap=2,
        two_stage_dry_vocal=True,
    )

    with (
        SubprocessStemSeparator(
            model_manager=model_mgr,
            cache_store=cache_store,
            engine_config=SeparationEngineConfig(
                segment_frames=1_024, chunk_frames=4_096, crossfade_frames=256, prefer_gpu=False
            ),
            max_workers=1,
        ) as separator,
        pytest.raises(AudioProcessingError, match="two_stage_dry_vocal=True"),
    ):
        separator.separate(wav_path, src_sha, params, [StemKind.DRUMS])

    # Nothing was written to DiskStemCacheStore before the error
    assert cache_store.total_cache_bytes() == 0


def test_concurrent_spawned_workers_share_tight_cache_quota_safely(tmp_path: Path) -> None:
    """Two concurrent spawned workers sharing a tight cache_quota_bytes never race or exceed it."""
    # Each 2,048-frame stereo float32 stem is 16,384 bytes -> quota 36,000 fits at most 2 stems.
    quota_bytes = 36_000
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
        cache_quota_bytes=quota_bytes,
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout)

    ref, model_path = _register_and_install_onnx(
        model_mgr,
        "quota-race-onnx",
        "quota_race_onnx.onnx",
        _build_time_domain_mid_side_onnx(),
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )

    sr = 48_000
    wav_paths: list[tuple[Path, str]] = []
    for idx in range(2):
        rng = np.random.default_rng(idx + 10)
        sig = (0.3 * rng.standard_normal((2_048, 2))).astype(np.float32)
        wp = tmp_path / f"track_{idx}.wav"
        soundfile.write(str(wp), sig, sr, subtype="FLOAT")
        wav_paths.append((wp, compute_file_sha256(wp)))

    params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=sr,
        overlap=2,
    )
    cfg = SeparationEngineConfig(
        segment_frames=1_024, chunk_frames=4_096, crossfade_frames=256, prefer_gpu=False
    )

    with SeparationWorkerPool(max_workers=2) as pool:
        jobs = [
            pool.submit(
                source_path=wp,
                source_audio_sha256=sha,
                params=params,
                stems=[StemKind.VOCALS, StemKind.INSTRUMENTAL],
                model_path=model_path,
                model_checkpoint=ref,
                cache_dir=cache_store.cache_dir,
                cache_quota_bytes=quota_bytes,
                config=cfg,
            )
            for wp, sha in wav_paths
        ]
        results = [job.result(timeout=30.0) for job in jobs]

    assert len(results) == 2
    assert all(j.state is JobState.SUCCEEDED for j in jobs)
    assert cache_store.total_cache_bytes() <= quota_bytes
    assert cache_store.total_cache_bytes() > 0


def _build_static_mdx_net_4d_onnx(
    *,
    dim_f: int = 2048,
    dim_t: int = 256,
    scale: float = 0.5,
) -> bytes:
    """Build a valid static-shape (1, 4, dim_f, dim_t) MDX-Net STFT ONNX graph."""
    gain = np.full((1, 4, 1, 1), float(scale), dtype=np.float32)
    node = _onnx_node("Mul", ["input", "gain"], ["output"], "mul_mdx")
    graph_proto = (
        _pb_field_bytes(1, node)
        + _pb_field_str(2, "static_mdx_net_4d")
        + _pb_field_bytes(5, _onnx_tensor_f32("gain", gain))
        + _pb_field_bytes(11, _onnx_value_info("input", [1, 4, dim_f, dim_t]))
        + _pb_field_bytes(12, _onnx_value_info("output", [1, 4, dim_f, dim_t]))
    )
    return _wrap_onnx_model(graph_proto)


def test_onnx_stem_engine_supports_real_static_4d_mdx_net_checkpoint(tmp_path: Path) -> None:
    """P0-4: Static (1, 4, 2048, 256) MDX-Net ONNX runs cleanly without INVALID_ARGUMENT."""
    onnx_path = tmp_path / "UVR-MDX-NET-Inst_HQ_3.onnx"
    onnx_path.write_bytes(_build_static_mdx_net_4d_onnx(dim_f=2048, dim_t=256, scale=0.5))

    sr = 44_100
    n_frames = 44_100
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    sig_l = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sig_r = (0.3 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    mix = np.ascontiguousarray(np.column_stack([sig_l, sig_r]), dtype=np.float32)

    engine = OnnxStemEngine(
        onnx_path,
        config=SeparationEngineConfig(
            prefer_gpu=False,
            compensate=1.035,
        ),
    )
    assert engine.resolved_domain is ModelInputDomain.STFT
    # Must infer MDX-Net dim_f=2048 -> n_fft=6144, hop=1024, static dim_t=256!
    assert engine.stft_n_fft == 6144
    assert engine.stft_hop_length == 1024
    assert engine.stft_dim_f == 2048
    assert engine.stft_dim_t == 256

    out = engine.separate_array(
        mix,
        stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
    )
    stems = out.stems
    assert set(stems.keys()) == {StemKind.VOCALS, StemKind.INSTRUMENTAL}
    assert stems[StemKind.VOCALS].shape == mix.shape
    assert stems[StemKind.INSTRUMENTAL].shape == mix.shape
    # Phase-exact null sum holds even on static MDX-Net with compensate gain!
    null_residual = float(
        np.max(np.abs((stems[StemKind.VOCALS] + stems[StemKind.INSTRUMENTAL]) - mix))
    )
    assert null_residual < 1e-5
    # Vocal interior amplitude reflects scale * compensate (0.5 * 1.035 ≈ 0.5175)
    interior_ratio = float(np.max(np.abs(stems[StemKind.VOCALS][8192:-8192, 0]))) / 0.4
    assert interior_ratio == pytest.approx(0.5 * 1.035, abs=0.03)


def test_phase_exact_null_sum_holds_with_bleed_gate_and_cache_hit_skips_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-12: Bleed gate runs BEFORE phase-exact subtraction; cache hit skips worker subprocess."""
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout)

    ref, model_path = _register_and_install_onnx(
        model_mgr,
        "phase-gate-cache-test",
        "phase_gate_cache_test.onnx",
        _build_time_domain_mid_side_onnx(),
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )

    sr = 48_000
    n_frames = sr // 2
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    # Quiet vocal burst in first half + silent vocal in second half so bleed gate triggers!
    vox = np.where(
        t < 0.25,
        0.35 * np.sin(2.0 * np.pi * 500.0 * t),
        1e-4 * np.sin(2.0 * np.pi * 500.0 * t),
    )
    inst = 0.25 * np.sin(2.0 * np.pi * 120.0 * t)
    mix = np.ascontiguousarray(
        np.column_stack([(vox + inst).astype(np.float32), (vox - inst).astype(np.float32)]),
        dtype=np.float32,
    )
    wav_path = tmp_path / "gate_mix.wav"
    soundfile.write(str(wav_path), mix, sr, subtype="FLOAT")
    src_sha = compute_file_sha256(wav_path)

    # 1. OnnxStemEngine with bleed_gate_enabled=True + phase_exact keeps null < 1e-5!
    engine = OnnxStemEngine(
        model_path,
        config=SeparationEngineConfig(
            segment_frames=2_048,
            chunk_frames=8_192,
            crossfade_frames=256,
            prefer_gpu=False,
        ),
    )
    out = engine.separate_array(
        mix,
        stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        bleed_gate_enabled=True,
    )
    stems = out.stems
    residual = float(np.max(np.abs((stems[StemKind.VOCALS] + stems[StemKind.INSTRUMENTAL]) - mix)))
    assert residual < 1e-5

    params_gated = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        overlap=2,
        sample_rate_hz=sr,
        phase_exact_subtraction=True,
        bleed_gate_enabled=True,
    )

    # 2. SubprocessStemSeparator returns immediately from disk cache on second submission
    with SubprocessStemSeparator(
        model_manager=model_mgr,
        cache_store=cache_store,
        engine_config=SeparationEngineConfig(
            segment_frames=2_048,
            chunk_frames=8_192,
            crossfade_frames=256,
            prefer_gpu=False,
        ),
        max_workers=1,
    ) as separator:
        job1 = separator.submit_separation(
            wav_path,
            src_sha,
            params_gated,
            [StemKind.VOCALS, StemKind.INSTRUMENTAL],
        )
        res1 = job1.result(timeout=30.0)
        assert job1.worker_pid is not None
        assert job1.worker_pid > 0

        # Ensure pool.submit is NEVER called on cache hit!
        def _fail_if_spawned(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("Subprocess pool should not spawn on full disk cache hit!")

        monkeypatch.setattr(separator.pool, "submit", _fail_if_spawned)
        job2 = separator.submit_separation(
            wav_path,
            src_sha,
            params_gated,
            [StemKind.VOCALS, StemKind.INSTRUMENTAL],
        )
        assert job2.state is JobState.SUCCEEDED
        assert job2.worker_pid == 0
        res2 = job2.result(timeout=1.0)
        assert res2.stem_keys == res1.stem_keys


def test_two_stage_dry_vocal_lead_backing_null_sum_and_1out_karaoke_complement(
    tmp_path: Path,
) -> None:
    """Two-stage dry vocal with LEAD+BACKING+INST maintains exact null sum and 1-out models work."""
    sr = 48_000
    n_frames = sr // 2
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    vox_lead = 0.30 * np.sin(2.0 * np.pi * 520.0 * t)
    vox_back_l = 0.12 * np.sin(2.0 * np.pi * 780.0 * t)
    vox_back_r = -0.12 * np.sin(2.0 * np.pi * 780.0 * t)
    inst = 0.25 * np.sin(2.0 * np.pi * 110.0 * t)
    mix = np.ascontiguousarray(
        np.column_stack(
            [
                (vox_lead + vox_back_l + inst).astype(np.float32),
                (vox_lead + vox_back_r - inst).astype(np.float32),
            ]
        ),
        dtype=np.float32,
    )

    # 1. Requesting (LEAD_VOCALS, BACKING_VOCALS, INSTRUMENTAL) with two_stage_dry_vocal + gate
    # must satisfy LEAD_VOCALS + BACKING_VOCALS + INSTRUMENTAL == mix (< 1e-5), AND work on a
    # 1-output INSTRUMENTAL-primary model (like UVR-MDX-NET-Inst_HQ_3.onnx)!
    inst_1out_path = tmp_path / "inst_1out.onnx"
    inst_1out_path.write_bytes(_build_static_mdx_net_4d_onnx(dim_f=64, dim_t=16, scale=0.4))
    eng_inst = OnnxStemEngine(
        inst_1out_path,
        config=SeparationEngineConfig(
            n_fft=256,
            hop_length=64,
            prefer_gpu=False,
            output_stem_order=(StemKind.INSTRUMENTAL,),
        ),
    )
    out_dry = eng_inst.separate_array(
        mix,
        stems=(StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS, StemKind.INSTRUMENTAL),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        two_stage_dry_vocal=True,
        bleed_gate_enabled=True,
    )
    assert set(out_dry.stems.keys()) == {
        StemKind.LEAD_VOCALS,
        StemKind.BACKING_VOCALS,
        StemKind.INSTRUMENTAL,
    }
    summed = (
        out_dry.stems[StemKind.LEAD_VOCALS]
        + out_dry.stems[StemKind.BACKING_VOCALS]
        + out_dry.stems[StemKind.INSTRUMENTAL]
    )
    assert float(np.max(np.abs(summed - mix))) < 1e-5

    # 2. 1-output Karaoke model synthesizes BACKING_VOCALS = mix - LEAD_VOCALS cleanly
    eng_kara = OnnxStemEngine(
        inst_1out_path,
        config=SeparationEngineConfig(
            n_fft=256,
            hop_length=64,
            prefer_gpu=False,
            output_stem_order=(StemKind.LEAD_VOCALS,),
        ),
    )
    out_kara = eng_kara.separate_array(
        mix,
        stems=(StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
    )
    kara_sum = out_kara.stems[StemKind.LEAD_VOCALS] + out_kara.stems[StemKind.BACKING_VOCALS]
    assert float(np.max(np.abs(kara_sum - mix))) < 1e-5

    # 3. Vocal-only request with bleed_gate_enabled=True on 1-output vocal model runs cleanly
    eng_vox = OnnxStemEngine(
        inst_1out_path,
        config=SeparationEngineConfig(
            n_fft=256,
            hop_length=64,
            prefer_gpu=False,
            output_stem_order=(StemKind.VOCALS,),
        ),
    )
    out_vox_only = eng_vox.separate_array(
        mix,
        stems=(StemKind.VOCALS,),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        bleed_gate_enabled=True,
    )
    assert set(out_vox_only.stems.keys()) == {StemKind.VOCALS}
    assert np.all(np.isfinite(out_vox_only.stems[StemKind.VOCALS]))


def _build_static_4stem_stft_onnx(
    *,
    dim_f: int = 2048,
    dim_t: int = 32,
    gains: tuple[float, float, float, float] = (0.30, 0.25, 0.20, 0.10),
) -> bytes:
    """Build a static (1, 4, dim_f, dim_t) 4-stem STFT ONNX model with non-unit stem sum."""
    stem_names = ("vocals", "drums", "bass", "other")
    nodes = b""
    inits = b""
    outputs = b""
    for name, scale in zip(stem_names, gains, strict=True):
        gain_name = f"gain_{name}"
        gain_arr = np.full((1, 4, 1, 1), float(scale), dtype=np.float32)
        nodes += _pb_field_bytes(1, _onnx_node("Mul", ["input", gain_name], [name], f"mul_{name}"))
        inits += _pb_field_bytes(5, _onnx_tensor_f32(gain_name, gain_arr))
        outputs += _pb_field_bytes(12, _onnx_value_info(name, [1, 4, dim_f, dim_t]))
    graph_proto = (
        nodes
        + _pb_field_str(2, "static_4stem_stft_4d")
        + inits
        + _pb_field_bytes(11, _onnx_value_info("input", [1, 4, dim_f, dim_t]))
        + outputs
    )
    return _wrap_onnx_model(graph_proto)


def test_four_stem_static_onnx_two_stage_dry_vocal_phase_exact_null_sum(
    tmp_path: Path,
) -> None:
    """Static 4-stem (1,4,2048,32) ONNX + two_stage_dry_vocal + phase_exact keeps <1e-5 sum."""
    sr = 44_100
    n_frames = 36_000
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    lead = 0.28 * np.sin(2.0 * np.pi * 520.0 * t)
    backing_l = 0.14 * np.sin(2.0 * np.pi * 780.0 * t)
    backing_r = -0.14 * np.sin(2.0 * np.pi * 780.0 * t)
    drums = 0.22 * np.sin(2.0 * np.pi * 90.0 * t)
    other = 0.18 * np.sin(2.0 * np.pi * 1_600.0 * t)
    mix = np.ascontiguousarray(
        np.column_stack(
            [
                (lead + backing_l + drums + other).astype(np.float32),
                (lead + backing_r + drums - other).astype(np.float32),
            ]
        ),
        dtype=np.float32,
    )

    model_path = tmp_path / "static_4stem_2048x32.onnx"
    model_path.write_bytes(_build_static_4stem_stft_onnx(dim_f=2048, dim_t=32))
    engine = OnnxStemEngine(
        model_path,
        config=SeparationEngineConfig(prefer_gpu=False),
    )
    assert engine.resolved_domain is ModelInputDomain.STFT
    assert engine.stft_dim_f == 2048
    assert engine.stft_dim_t == 32

    requested_split = (
        StemKind.LEAD_VOCALS,
        StemKind.BACKING_VOCALS,
        StemKind.DRUMS,
        StemKind.BASS,
        StemKind.OTHER,
    )

    # 1. With phase_exact_subtraction=True and two_stage_dry_vocal=True -> OTHER absorbs residual
    out_exact = engine.separate_array(
        mix,
        stems=requested_split,
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        two_stage_dry_vocal=True,
        bleed_gate_enabled=False,
    )
    assert set(out_exact.stems.keys()) == set(requested_split)
    total_exact = np.zeros_like(mix, dtype=np.float64)
    for stem_arr in out_exact.stems.values():
        total_exact += stem_arr.astype(np.float64)
    assert float(np.max(np.abs(total_exact - mix.astype(np.float64)))) < 1e-5

    # 2. Same with bleed_gate_enabled=True ALSO preserves < 1e-5 null sum
    out_gated = engine.separate_array(
        mix,
        stems=requested_split,
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        two_stage_dry_vocal=True,
        bleed_gate_enabled=True,
    )
    total_gated = np.zeros_like(mix, dtype=np.float64)
    for stem_arr in out_gated.stems.values():
        total_gated += stem_arr.astype(np.float64)
    assert float(np.max(np.abs(total_gated - mix.astype(np.float64)))) < 1e-5

    # 3. With phase_exact_subtraction=False, raw model non-unit gains leave large residual (> 0.05)
    out_raw = engine.separate_array(
        mix,
        stems=requested_split,
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=False,
        two_stage_dry_vocal=True,
        bleed_gate_enabled=False,
    )
    total_raw = np.zeros_like(mix, dtype=np.float64)
    for stem_arr in out_raw.stems.values():
        total_raw += stem_arr.astype(np.float64)
    assert float(np.max(np.abs(total_raw - mix.astype(np.float64)))) > 0.05

    # 4. Standard 4-stem (VOCALS, DRUMS, BASS, OTHER) with phase_exact_subtraction=True -> < 1e-5
    out_four = engine.separate_array(
        mix,
        stems=(StemKind.VOCALS, StemKind.DRUMS, StemKind.BASS, StemKind.OTHER),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        two_stage_dry_vocal=False,
    )
    total_four = np.zeros_like(mix, dtype=np.float64)
    for stem_arr in out_four.stems.values():
        total_four += stem_arr.astype(np.float64)
    assert float(np.max(np.abs(total_four - mix.astype(np.float64)))) < 1e-5

    # 5. 6-stem ONNX with split vocals + bleed gate + phase_exact_subtraction -> < 1e-5
    six_names = ("vocals", "drums", "bass", "other", "guitar", "keys")
    six_gains = (0.20, 0.15, 0.15, 0.10, 0.08, 0.07)
    nodes6 = b""
    inits6 = b""
    outs6 = b""
    for name, scale in zip(six_names, six_gains, strict=True):
        gname = f"g6_{name}"
        garr = np.full((1, 4, 1, 1), float(scale), dtype=np.float32)
        nodes6 += _pb_field_bytes(1, _onnx_node("Mul", ["input", gname], [name], f"mul6_{name}"))
        inits6 += _pb_field_bytes(5, _onnx_tensor_f32(gname, garr))
        outs6 += _pb_field_bytes(12, _onnx_value_info(name, [1, 4, 2048, 32]))
    graph6 = (
        nodes6
        + _pb_field_str(2, "static_6stem_stft_4d")
        + inits6
        + _pb_field_bytes(11, _onnx_value_info("input", [1, 4, 2048, 32]))
        + outs6
    )
    model6_path = tmp_path / "static_6stem_2048x32.onnx"
    model6_path.write_bytes(_wrap_onnx_model(graph6))
    eng6 = OnnxStemEngine(model6_path, config=SeparationEngineConfig(prefer_gpu=False))
    req6 = (
        StemKind.LEAD_VOCALS,
        StemKind.BACKING_VOCALS,
        StemKind.DRUMS,
        StemKind.BASS,
        StemKind.GUITAR,
        StemKind.KEYS,
        StemKind.OTHER,
    )
    out6 = eng6.separate_array(
        mix,
        stems=req6,
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        two_stage_dry_vocal=True,
        bleed_gate_enabled=True,
    )
    assert set(out6.stems.keys()) == set(req6)
    total6 = np.zeros_like(mix, dtype=np.float64)
    for stem_arr in out6.stems.values():
        total6 += stem_arr.astype(np.float64)
    assert float(np.max(np.abs(total6 - mix.astype(np.float64)))) < 1e-5


def test_c3_put_stems_atomic_batch_quota_check_and_sibling_protection(tmp_path: Path) -> None:
    """C-3: put_stems checks total batch size against quota and never evicts sibling stems."""
    sr = 48_000
    n_frames = 4_096
    stem_bytes = n_frames * 2 * 4  # 32,768 bytes per stereo float32 stem
    # Quota fits 2 stems comfortably, but NOT 4 stems!
    cache_store = DiskStemCacheStore(
        cache_dir=tmp_path / "cache",
        cache_quota_bytes=stem_bytes * 2 + 4_096,
    )
    params = StemSeparationParams(
        model_id="quota-test",
        model_sha256="a" * 64,
        sample_rate_hz=sr,
        overlap=2,
    )
    audio = np.full((n_frames, 2), 0.1, dtype=np.float32)

    # Seed one pre-existing stem
    old_key = StemCacheKey("0" * 64, StemKind.OTHER, params)
    cache_store.put_stem(old_key, audio)
    assert cache_store.contains(old_key)

    # 4-stem batch exceeding quota fails atomically & preserves pre-existing stem
    four_items = {
        StemCacheKey("1" * 64, stem, params): audio
        for stem in (StemKind.VOCALS, StemKind.DRUMS, StemKind.BASS, StemKind.OTHER)
    }
    with pytest.raises(AudioProcessingError, match="exceeds configured cache_quota_bytes"):
        cache_store.put_stems(four_items)
    assert cache_store.contains(old_key)
    for k in four_items:
        assert not cache_store.contains(k)

    # 2-stem batch fits quota: evicts old_key while keeping BOTH sibling stems alive!
    two_items = {
        StemCacheKey("2" * 64, StemKind.VOCALS, params): audio,
        StemCacheKey("2" * 64, StemKind.INSTRUMENTAL, params): np.ascontiguousarray(
            audio * 0.5, dtype=np.float32
        ),
    }
    paths = cache_store.put_stems(two_items)
    assert len(paths) == 2
    assert not cache_store.contains(old_key)
    for k in two_items:
        assert cache_store.contains(k)


def test_c4_corrupted_nan_inf_memmap_rejected_and_recomputed(tmp_path: Path) -> None:
    """C-4: NaN/Inf corrupted .f32 cache files fail open_memmap, evict on contains, & recompute."""
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout)
    ref, _ = _register_and_install_onnx(
        model_mgr,
        "c4-nan-test",
        "c4_nan_test.onnx",
        _build_time_domain_mid_side_onnx(),
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )

    sr = 48_000
    t = np.arange(4_096, dtype=np.float64) / float(sr)
    mix = np.column_stack(
        [0.4 * np.sin(2.0 * np.pi * 440.0 * t), 0.4 * np.sin(2.0 * np.pi * 440.0 * t)]
    ).astype(np.float32)
    wav_path = tmp_path / "c4_mix.wav"
    soundfile.write(str(wav_path), mix, sr, subtype="FLOAT")
    source_sha = compute_file_sha256(wav_path)
    params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=sr,
        overlap=2,
    )
    cfg = SeparationEngineConfig(segment_frames=2_048, prefer_gpu=False)

    with SubprocessStemSeparator(
        model_manager=model_mgr,
        cache_store=cache_store,
        engine_config=cfg,
        max_workers=1,
    ) as separator:
        keys = separator.separate(wav_path, source_sha, params, [StemKind.VOCALS])
        voc_key = keys[StemKind.VOCALS]
        f32_path = cache_store.resolve_path(voc_key)

        # Corrupt cached .f32 in-place with NaN preserving exact byte size
        corrupted = np.array(cache_store.open_memmap(voc_key), copy=True)
        corrupted[100, 0] = np.nan
        f32_path.write_bytes(corrupted.tobytes())

        with pytest.raises(CacheIntegrityError, match="NaN or infinite"):
            cache_store.open_memmap(voc_key)

        # contains() treats corrupted .f32 as cache miss and unlinks it
        assert cache_store.contains(voc_key) is False
        assert not f32_path.exists()

        # Re-running separate() recomputes clean finite audio (not a cache hit!)
        recomputed_keys = separator.separate(wav_path, source_sha, params, [StemKind.VOCALS])
        assert separator.last_telemetry is not None
        assert separator.last_telemetry.forward_passes > 0
        clean_voc = np.array(cache_store.open_memmap(recomputed_keys[StemKind.VOCALS]))
        assert np.all(np.isfinite(clean_voc))

        # Inf corruption also rejected
        corrupted_inf = clean_voc.copy()
        corrupted_inf[200, 1] = np.inf
        f32_path.write_bytes(corrupted_inf.tobytes())
        with pytest.raises(CacheIntegrityError, match="NaN or infinite"):
            cache_store.open_memmap(voc_key)


def test_h6_stft_cola_hop_validation_trailing_samples_and_short_center_roundtrip() -> None:
    """H-6: hop_length > n_fft // 2 rejected; center=False keeps tail; short center=True clean."""
    sig = np.sin(np.linspace(0.0, 40.0 * np.pi, 2_300, dtype=np.float64)).astype(np.float32)

    with pytest.raises(ContractValidationError, match="hop_length"):
        SeparationEngineConfig(n_fft=4_096, hop_length=2_049)
    with pytest.raises(ContractValidationError, match="hop_length"):
        numpy_stft(sig, n_fft=4_096, hop_length=2_049)
    with pytest.raises(ContractValidationError, match="hop_length"):
        numpy_istft(np.zeros((2_049, 4), dtype=np.complex64), n_fft=4_096, hop_length=2_049)

    # center=False preserves trailing samples beyond the last unpadded frame boundary (2048..2300)
    spec_nc = numpy_stft(sig, n_fft=2_048, hop_length=512, center=False)
    rec_nc = numpy_istft(spec_nc, n_fft=2_048, hop_length=512, center=False, length=len(sig))
    assert rec_nc.shape == (len(sig), 1)
    rec_nc_1d = rec_nc[:, 0]
    # Tail samples [2048:2300] must NOT be truncated to zeros!
    assert float(np.max(np.abs(rec_nc_1d[2_048:]))) > 0.5
    assert float(np.max(np.abs(rec_nc_1d[1_024:2_250] - sig[1_024:2_250]))) < 1e-4

    # center=True edge lengths where num_samples < hop_length (e.g. 2047 < 2048, 4095 < 4096)
    for n_fft, hop, n_len in ((4_096, 2_048, 2_047), (8_192, 4_096, 4_095)):
        short_sig = np.sin(np.linspace(0.0, 20.0 * np.pi, n_len, dtype=np.float64)).astype(
            np.float32
        )
        spec_c = numpy_stft(short_sig, n_fft=n_fft, hop_length=hop, center=True)
        rec_c = numpy_istft(spec_c, n_fft=n_fft, hop_length=hop, center=True, length=n_len)
        assert np.all(np.isfinite(rec_c))
        assert float(np.max(np.abs(rec_c[:, 0] - short_sig))) < 1e-5


def test_h7_two_stage_dry_vocal_phase_exact_subtraction_preserves_vocals_and_clean_inst(
    tmp_path: Path,
) -> None:
    """H-7: two_stage_dry_vocal keeps full VOCALS and never leaks backing/reverb into INST."""
    sr = 48_000
    n_frames = 16_384
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    # Mix = center lead vocal + wide stereo backing vocal (panned L/R) + instrumental bass
    lead = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    backing_l = (0.25 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    backing_r = (-0.25 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    # Model extracts 0.5 * input as "vocals"
    model_path = tmp_path / "h7_scale_vocal.onnx"
    scale_arr = np.full((1, 2, 1), 0.5, dtype=np.float32)
    graph = (
        _pb_field_bytes(1, _onnx_node("Mul", ["input", "g"], ["vocals"], "mul_v"))
        + _pb_field_str(2, "h7_vocal_scale")
        + _pb_field_bytes(5, _onnx_tensor_f32("g", scale_arr))
        + _pb_field_bytes(11, _onnx_value_info("input", [1, 2, "T"]))
        + _pb_field_bytes(12, _onnx_value_info("vocals", [1, 2, "T"]))
    )
    model_path.write_bytes(_wrap_onnx_model(graph))
    mix = np.column_stack([lead + backing_l, lead + backing_r]).astype(np.float32)
    engine = OnnxStemEngine(
        model_path,
        config=SeparationEngineConfig(segment_frames=4_096, prefer_gpu=False),
    )

    out = engine.separate_array(
        mix,
        stems=(
            StemKind.VOCALS,
            StemKind.LEAD_VOCALS,
            StemKind.BACKING_VOCALS,
            StemKind.INSTRUMENTAL,
        ),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        two_stage_dry_vocal=True,
    )
    expected_raw_vocal = mix * 0.5
    expected_inst = mix - expected_raw_vocal
    # VOCALS keeps full Stage-0 vocal (distinct from dry LEAD_VOCALS)
    np.testing.assert_allclose(out.stems[StemKind.VOCALS], expected_raw_vocal, atol=1e-5)
    assert not np.allclose(out.stems[StemKind.VOCALS], out.stems[StemKind.LEAD_VOCALS], atol=1e-2)
    # INSTRUMENTAL == mix - raw_stage0_vocals (NOT polluted by stripped backing vocals!)
    np.testing.assert_allclose(out.stems[StemKind.INSTRUMENTAL], expected_inst, atol=1e-5)


def test_h8_installing_karaoke_onnx_invalidates_two_stage_dsp_cache_key(tmp_path: Path) -> None:
    """H-8: Installing a karaoke ONNX model changes the StemCacheKey digest vs DSP fallback."""
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout)
    ref, _ = _register_and_install_onnx(
        model_mgr,
        "h8-sep-model",
        "h8_sep_model.onnx",
        _build_time_domain_mid_side_onnx(),
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )

    sr = 48_000
    t = np.arange(8_192, dtype=np.float64) / float(sr)
    mix = np.column_stack(
        [0.4 * np.sin(2.0 * np.pi * 440.0 * t), 0.4 * np.sin(2.0 * np.pi * 440.0 * t)]
    ).astype(np.float32)
    wav_path = tmp_path / "h8_mix.wav"
    soundfile.write(str(wav_path), mix, sr, subtype="FLOAT")
    source_sha = compute_file_sha256(wav_path)

    params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=sr,
        overlap=2,
        two_stage_dry_vocal=True,
    )
    cfg = SeparationEngineConfig(segment_frames=4_096, prefer_gpu=False)

    with SubprocessStemSeparator(
        model_manager=model_mgr,
        cache_store=cache_store,
        engine_config=cfg,
        max_workers=1,
    ) as separator:
        dsp_keys = separator.separate(wav_path, source_sha, params, [StemKind.LEAD_VOCALS])
        dsp_digest = dsp_keys[StemKind.LEAD_VOCALS].digest()
        assert dict(dsp_keys[StemKind.LEAD_VOCALS].params.extra_options)["karaoke_stage"] == "dsp"

        # Now install a custom karaoke ONNX model into ModelManager
        scale_arr = np.full((1, 2, 1), 0.25, dtype=np.float32)
        kara_graph = (
            _pb_field_bytes(1, _onnx_node("Mul", ["input", "g"], ["lead"], "mul_kara"))
            + _pb_field_str(2, "h8_kara_scale")
            + _pb_field_bytes(5, _onnx_tensor_f32("g", scale_arr))
            + _pb_field_bytes(11, _onnx_value_info("input", [1, 2, "T"]))
            + _pb_field_bytes(12, _onnx_value_info("lead", [1, 2, "T"]))
        )
        kara_src = tmp_path / "custom_karaoke_h8.onnx"
        kara_src.write_bytes(_wrap_onnx_model(kara_graph))
        installed_kara = model_mgr.install_custom_onnx(
            kara_src,
            task=ModelTask.KARAOKE_LEAD_BACKING,
        )

        # Identical caller StemSeparationParams must produce a NEW cache key & miss DSP cache!
        onnx_keys = separator.separate(wav_path, source_sha, params, [StemKind.LEAD_VOCALS])
        onnx_digest = onnx_keys[StemKind.LEAD_VOCALS].digest()
        assert onnx_digest != dsp_digest
        assert (
            dict(onnx_keys[StemKind.LEAD_VOCALS].params.extra_options)["karaoke_stage"]
            == f"onnx:{installed_kara.checkpoint.sha256}"
        )
        assert separator.last_telemetry is not None
        assert separator.last_telemetry.forward_passes > 0


def test_m5_static_3d_time_onnx_infers_segment_frames(tmp_path: Path) -> None:
    """M-5: Static 3D TIME-domain ONNX models (1, 2, 4096) & (1, 4096, 2) auto-infer segment."""
    sr = 48_000
    n_frames = 10_000
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    mix = np.column_stack(
        [0.4 * np.sin(2.0 * np.pi * 440.0 * t), 0.3 * np.sin(2.0 * np.pi * 660.0 * t)]
    ).astype(np.float32)

    for label, dims, scale_shape in (
        ("nct", [1, 2, 4_096], (1, 2, 1)),
        ("ntc", [1, 4_096, 2], (1, 1, 2)),
    ):
        garr = np.full(scale_shape, 0.5, dtype=np.float32)
        graph = (
            _pb_field_bytes(1, _onnx_node("Mul", ["input", "g"], ["vocals"], f"mul_{label}"))
            + _pb_field_str(2, f"static_3d_{label}")
            + _pb_field_bytes(5, _onnx_tensor_f32("g", garr))
            + _pb_field_bytes(11, _onnx_value_info("input", dims))
            + _pb_field_bytes(12, _onnx_value_info("vocals", dims))
        )
        mpath = tmp_path / f"static_3d_{label}.onnx"
        mpath.write_bytes(_wrap_onnx_model(graph))
        engine = OnnxStemEngine(
            mpath,
            config=SeparationEngineConfig(prefer_gpu=False),
        )
        assert engine.resolved_domain is ModelInputDomain.TIME
        out = engine.separate_array(mix, stems=(StemKind.VOCALS,), sample_rate_hz=sr, overlap=2)
        np.testing.assert_allclose(out.stems[StemKind.VOCALS], mix * 0.5, atol=1e-4)


def test_m6_worker_pool_bounded_teardown_join_terminates_hung_child(tmp_path: Path) -> None:
    """M-6: Hung child after emitting 'done' is terminated within teardown_join_seconds."""
    import contextlib
    import subprocess
    import sys

    class _HungAfterDoneProcess:
        """Real OS child sleeping 60 s after immediately sending 'done' over the IPC pipe."""

        def __init__(self, child_conn: object, job_result: SeparationJobResult) -> None:
            self._child_conn = child_conn
            self._job_result = job_result
            self._subproc: subprocess.Popen[bytes] | None = None
            self.pid: int | None = None
            self.exitcode: int | None = None

        def start(self) -> None:
            from typing import Protocol

            class _Sender(Protocol):
                def send(self, obj: object) -> None: ...

            self._subproc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60.0)"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.pid = self._subproc.pid
            conn = cast("_Sender", self._child_conn)
            conn.send(("started", self.pid))
            conn.send(("done", self._job_result))

        def is_alive(self) -> bool:
            if self._subproc is None:
                return False
            rc = self._subproc.poll()
            if rc is not None:
                self.exitcode = rc
                return False
            return True

        def join(self, timeout: float | None = None) -> None:
            if self._subproc is None:
                return
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.exitcode = self._subproc.wait(timeout=timeout)

        def terminate(self) -> None:
            if self._subproc is not None and self._subproc.poll() is None:
                self._subproc.terminate()

        def kill(self) -> None:
            if self._subproc is not None and self._subproc.poll() is None:
                self._subproc.kill()

        def close(self) -> None:
            if self._subproc is not None and self._subproc.poll() is None:
                self._subproc.kill()
                self._subproc.wait(timeout=2.0)

    sr = 48_000
    wav_path = tmp_path / "m6.wav"
    soundfile.write(str(wav_path), np.zeros((1_024, 2), dtype=np.float32), sr)
    sha = compute_file_sha256(wav_path)
    model_path = tmp_path / "m6.onnx"
    model_bytes = _build_time_domain_mid_side_onnx()
    model_path.write_bytes(model_bytes)
    ref = ModelCheckpointRef(
        model_id="m6-test",
        filename=model_path.name,
        sha256=hashlib.sha256(model_bytes).hexdigest(),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=sr,
        overlap=2,
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    voc_key = StemCacheKey(source_audio_sha256=sha, stem_kind=StemKind.VOCALS, params=params)
    fake_telemetry = SeparationInferenceTelemetry(
        forward_passes=1,
        chunk_count=1,
        overlap=2,
        segment_frames=1_024,
        hop_frames=512,
        input_domain=ModelInputDomain.TIME,
        session_telemetry=SeparationSessionTelemetry(
            requested_providers=("CPUExecutionProvider",),
            active_providers=("CPUExecutionProvider",),
            fell_back_to_cpu=False,
            fallback_reason=None,
            directml_configured=False,
            enable_mem_pattern=True,
            execution_mode="ORT_PARALLEL",
        ),
    )

    spawned: list[_HungAfterDoneProcess] = []
    with SeparationWorkerPool(max_workers=1, teardown_join_seconds=0.25) as pool:
        real_ctx = pool._mp_ctx

        class _ProxyCtx:
            def Pipe(self, *, duplex: bool = False) -> tuple[object, object]:
                return real_ctx.Pipe(duplex=duplex)

            def Process(
                self,
                *,
                target: object,
                args: tuple[object, ...],
                name: str,
                daemon: bool,
            ) -> object:
                del target, name, daemon
                payload_arg = args[0]
                child_conn = args[1]
                job_id = str(getattr(payload_arg, "job_id", "m6-job"))
                job_res = SeparationJobResult(
                    job_id=job_id,
                    worker_pid=os.getpid(),
                    stem_keys={StemKind.VOCALS: voc_key},
                    cache_paths={StemKind.VOCALS: cache_dir / "fake.f32"},
                    telemetry=fake_telemetry,
                )
                proc = _HungAfterDoneProcess(child_conn, job_res)
                spawned.append(proc)
                return proc

        from typing import Any

        cast("Any", pool)._mp_ctx = _ProxyCtx()
        t0 = time.monotonic()
        handle = pool.submit(
            source_path=wav_path,
            source_audio_sha256=sha,
            params=params,
            stems=[StemKind.VOCALS],
            model_path=model_path,
            model_checkpoint=ref,
            cache_dir=cache_dir,
            config=SeparationEngineConfig(prefer_gpu=False),
        )
        res = handle.result(timeout=5.0)
        elapsed = time.monotonic() - t0
        assert StemKind.VOCALS in res.stem_keys
        # Completed well before the 60s child sleep thanks to bounded teardown_join_seconds!
        assert elapsed < 4.0
        assert len(spawned) == 1
        assert spawned[0].is_alive() is False


def test_pass2_post_stage_path_validation_and_unlimited_quota_put_stems_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass-2 #7: Validate post-stage paths under Track B; rollback put_stems when quota is None."""
    import mashup_studio.sep_worker as sep_mod

    # 1. SeparationEngineConfig rejects excluded Track-B post-stage paths immediately
    with pytest.raises(LicenseComplianceError):
        SeparationEngineConfig(karaoke_model_path="/models/htdemucs/karaoke.onnx")
    with pytest.raises(LicenseComplianceError):
        SeparationEngineConfig(dereverb_model_path="/models/madmom_dereverb.onnx")
    with pytest.raises(ContractValidationError):
        SeparationEngineConfig(karaoke_model_path="   ")

    # 2. _resolve_effective_params_and_config validates paths BEFORE hashing (even if bypassed)
    layout = AppDirectoryLayout(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        config_dir=tmp_path / "config",
    )
    model_mgr = ModelManager(layout=layout)
    cache_store = DiskStemCacheStore(layout=layout, cache_quota_bytes=None)
    ref, _model_path = _register_and_install_onnx(
        model_mgr,
        "p2-sep-model",
        "p2_sep_model.onnx",
        _build_time_domain_mid_side_onnx(),
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )
    installed = model_mgr.activate_model(ref.model_id)
    params = StemSeparationParams(
        model_id=ref.model_id,
        model_sha256=ref.sha256,
        sample_rate_hz=48_000,
        overlap=2,
        two_stage_dry_vocal=True,
    )
    with SubprocessStemSeparator(
        model_manager=model_mgr,
        cache_store=cache_store,
        engine_config=SeparationEngineConfig(prefer_gpu=False),
        max_workers=1,
    ) as separator:
        bypassed_kara = SeparationEngineConfig(prefer_gpu=False)
        object.__setattr__(bypassed_kara, "karaoke_model_path", "/nonexistent/htdemucs/kara.onnx")
        # Must raise LicenseComplianceError before hashing (not CacheIntegrityError)
        with pytest.raises(LicenseComplianceError):
            separator._resolve_effective_params_and_config(installed, params, bypassed_kara)

        bypassed_derev = SeparationEngineConfig(prefer_gpu=False)
        object.__setattr__(bypassed_derev, "dereverb_model_path", "/nonexistent/madmom/derev.onnx")
        with pytest.raises(LicenseComplianceError):
            separator._resolve_effective_params_and_config(installed, params, bypassed_derev)

    # 3. DiskStemCacheStore.put_stems rolls back newly created files when cache_quota_bytes is None
    unlimited_store = DiskStemCacheStore(
        cache_dir=tmp_path / "unlimited_cache",
        cache_quota_bytes=None,
    )
    audio = np.full((1_024, 2), 0.25, dtype=np.float32)
    existing_key = StemCacheKey("e" * 64, StemKind.OTHER, params)
    unlimited_store.put_stem(existing_key, audio)
    assert unlimited_store.contains(existing_key)

    from mashup_studio.mixer import write_stem_memmap as real_write

    key1 = StemCacheKey("f" * 64, StemKind.VOCALS, params)
    key2 = StemCacheKey("f" * 64, StemKind.INSTRUMENTAL, params)
    call_count = 0

    def _fail_on_second(
        path: Path,
        buf: NDArray[np.float32],
        *,
        ensure_stereo: bool = True,
    ) -> Path:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("simulated disk full on second stem")
        return real_write(path, buf, ensure_stereo=ensure_stereo)

    monkeypatch.setattr(sep_mod, "write_stem_memmap", _fail_on_second)
    with pytest.raises(OSError, match="simulated disk full"):
        unlimited_store.put_stems({key1: audio, key2: audio})

    # Newly written first stem was rolled back; pre-existing stem remains untouched!
    assert not unlimited_store.resolve_path(key1).exists()
    assert not unlimited_store.resolve_path(key2).exists()
    assert unlimited_store.contains(existing_key)


def test_scnet_rect_ortho_stft_standardization_resampling_and_invert_primary(
    tmp_path: Path,
) -> None:
    """Verify SCNet rect/ortho STFT, 48->44.1->48 kHz resampling, and Karaoke inversion."""
    sr = 48_000
    n_frames = 8_192
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    sig = np.column_stack(
        [0.4 * np.sin(2.0 * np.pi * 440.0 * t), 0.3 * np.sin(2.0 * np.pi * 660.0 * t)]
    ).astype(np.float32)

    # 1. Rectangular ortho STFT/iSTFT round-trip matches torch.stft(..., normalized=True)
    spec = numpy_stft(
        sig,
        n_fft=1_024,
        hop_length=256,
        center=True,
        window_type="rect",
        normalized=True,
    )
    rec = numpy_istft(
        spec,
        n_fft=1_024,
        hop_length=256,
        length=n_frames,
        center=True,
        window_type="rect",
        normalized=True,
    )
    assert rec.shape == sig.shape
    np.testing.assert_allclose(rec, sig, atol=1e-5)

    # 2. STFT standardization + 48->44.1->48 kHz resampling + invert_primary_output
    dummy_onnx = tmp_path / "kara_scale_stft.onnx"
    scale = np.full((1, 4, 1, 1), 0.25, dtype=np.float32)
    graph = (
        _pb_field_bytes(1, _onnx_node("Mul", ["input", "k"], ["output"], "mul_k"))
        + _pb_field_str(2, "kara_scale_stft")
        + _pb_field_bytes(5, _onnx_tensor_f32("k", scale))
        + _pb_field_bytes(11, _onnx_value_info("input", [1, 4, 513, "T"]))
        + _pb_field_bytes(12, _onnx_value_info("output", [1, 4, 513, "T"]))
    )
    dummy_onnx.write_bytes(_wrap_onnx_model(graph))

    engine = OnnxStemEngine(
        dummy_onnx,
        config=SeparationEngineConfig(
            segment_frames=4_096,
            n_fft=1_024,
            hop_length=256,
            model_sample_rate_hz=44_100,
            stft_window="rect",
            stft_normalized=True,
            stft_standardize=True,
            invert_primary_output=True,
            output_stem_order=(StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS),
            prefer_gpu=False,
        ),
    )
    out = engine.separate_array(
        sig,
        stems=(StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
    )
    lead = out.stems[StemKind.LEAD_VOCALS]
    backing = out.stems[StemKind.BACKING_VOCALS]
    assert lead.shape == sig.shape
    assert backing.shape == sig.shape
    # Backing got the 0.25x neural output; lead got mix - backing (~0.75x)
    assert float(np.sqrt(np.mean(lead**2))) > float(np.sqrt(np.mean(backing**2))) * 2.0
    np.testing.assert_allclose(lead + backing, sig, atol=1e-4)

    # 3. DryVocalPipeline Stage 1 honors karaoke_invert_primary_output=True + 44.1 kHz resampling
    from mashup_studio.stem_post import DryVocalPipeline

    dry_pipe = DryVocalPipeline(
        karaoke_model_path=dummy_onnx,
        karaoke_n_fft=1_024,
        karaoke_hop_length=256,
        karaoke_compensate=1.0,
        karaoke_invert_primary_output=True,
        karaoke_model_sample_rate_hz=44_100,
        prefer_gpu=False,
    )
    dry_res = dry_pipe.process(sig, sample_rate_hz=sr)
    assert dry_res.stage1_lead_vocals.shape == sig.shape
    assert dry_res.backing_vocals.shape == sig.shape
    assert float(np.sqrt(np.mean(dry_res.stage1_lead_vocals**2))) > (
        float(np.sqrt(np.mean(dry_res.backing_vocals**2))) * 2.0
    )
    np.testing.assert_allclose(dry_res.stage1_lead_vocals + dry_res.backing_vocals, sig, atol=1e-5)


# ---------------------------------------------------------------------------
# Slice B Regression Tests (B-SW-1 .. B-SW-5)
# ---------------------------------------------------------------------------


def test_b_sw_1_create_separation_onnx_session_blocks_excluded_paths_without_checkpoint(
    tmp_path: Path,
) -> None:
    """B-SW-1: Excluded non-commercial filenames/paths blocked even when checkpoint is None."""
    blocked_paths = (
        tmp_path / "htdemucs.onnx",
        tmp_path / "htdemucs_ft.onnx",
        tmp_path / "becruily_mel_band_roformer.onnx",
        tmp_path / "sucial_dereverb.onnx",
        tmp_path / "deformer_v2.onnx",
        tmp_path / "madmom_beats.onnx",
        tmp_path / "htdemucs" / "clean_name.onnx",
    )
    for bad_path in blocked_paths:
        with pytest.raises(LicenseComplianceError):
            create_separation_onnx_session(bad_path, checkpoint=None, prefer_gpu=False)


def test_b_sw_2_stage3_other_residual_full_partition_and_no_vocal_double_subtraction(
    tmp_path: Path,
) -> None:
    """B-SW-2: OTHER residual only on full partition, never double-subtracting dry vocals."""
    # Build a 4-stem time-domain ONNX model emitting DRUMS(0.2x), BASS(0.15x), OTHER(0.25x),
    # VOCALS(0.30x) -> sum=0.90x so residual (0.35x) differs clearly from direct OTHER (0.25x).
    k_drums = np.full((1, 1, 1), 0.20, dtype=np.float32)
    k_bass = np.full((1, 1, 1), 0.15, dtype=np.float32)
    k_other = np.full((1, 1, 1), 0.25, dtype=np.float32)
    k_vocals = np.full((1, 1, 1), 0.30, dtype=np.float32)
    graph = (
        _pb_field_bytes(1, _onnx_node("Mul", ["mix", "kd"], ["drums"], "mul_d"))
        + _pb_field_bytes(1, _onnx_node("Mul", ["mix", "kb"], ["bass"], "mul_b"))
        + _pb_field_bytes(1, _onnx_node("Mul", ["mix", "ko"], ["other"], "mul_o"))
        + _pb_field_bytes(1, _onnx_node("Mul", ["mix", "kv"], ["vocals"], "mul_v"))
        + _pb_field_str(2, "four_stem_gain")
        + _pb_field_bytes(5, _onnx_tensor_f32("kd", k_drums))
        + _pb_field_bytes(5, _onnx_tensor_f32("kb", k_bass))
        + _pb_field_bytes(5, _onnx_tensor_f32("ko", k_other))
        + _pb_field_bytes(5, _onnx_tensor_f32("kv", k_vocals))
        + _pb_field_bytes(11, _onnx_value_info("mix", [1, 2, "T"]))
        + _pb_field_bytes(12, _onnx_value_info("drums", [1, 2, "T"]))
        + _pb_field_bytes(12, _onnx_value_info("bass", [1, 2, "T"]))
        + _pb_field_bytes(12, _onnx_value_info("other", [1, 2, "T"]))
        + _pb_field_bytes(12, _onnx_value_info("vocals", [1, 2, "T"]))
    )
    model_path = tmp_path / "four_stem_gain.onnx"
    model_path.write_bytes(_wrap_onnx_model(graph))

    sr = 48_000
    n_frames = 4_096
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    mix = np.column_stack(
        [0.4 * np.sin(2.0 * np.pi * 440.0 * t), 0.4 * np.sin(2.0 * np.pi * 440.0 * t)]
    ).astype(np.float32)

    engine = OnnxStemEngine(
        model_path,
        config=SeparationEngineConfig(segment_frames=4_096, prefer_gpu=False),
    )

    # 1. Partial subset (DRUMS, OTHER) omitting BASS/VOCALS MUST NOT absorb BASS/VOCALS into OTHER
    partial_1 = engine.separate_array(
        mix,
        stems=(StemKind.DRUMS, StemKind.OTHER),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
    )
    np.testing.assert_allclose(partial_1.stems[StemKind.OTHER], mix * 0.25, atol=1e-4)

    # 2. Partial subset (DRUMS, BASS, OTHER) omitting VOCALS MUST NOT absorb VOCALS into OTHER
    partial_2 = engine.separate_array(
        mix,
        stems=(StemKind.DRUMS, StemKind.BASS, StemKind.OTHER),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
    )
    np.testing.assert_allclose(partial_2.stems[StemKind.OTHER], mix * 0.25, atol=1e-4)

    # 3. Full partition (DRUMS, BASS, OTHER, VOCALS) recomputes OTHER as phase-exact mix residual
    full = engine.separate_array(
        mix,
        stems=(StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.VOCALS),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
    )
    np.testing.assert_allclose(full.stems[StemKind.OTHER], mix * 0.35, atol=1e-4)
    np.testing.assert_allclose(
        full.stems[StemKind.DRUMS]
        + full.stems[StemKind.BASS]
        + full.stems[StemKind.OTHER]
        + full.stems[StemKind.VOCALS],
        mix,
        atol=1e-5,
    )

    # 4. two_stage_dry_vocal=True with VOCALS + LEAD_VOCALS + BACKING_VOCALS: NO double-subtraction
    dry_all = engine.separate_array(
        mix,
        stems=(
            StemKind.DRUMS,
            StemKind.BASS,
            StemKind.OTHER,
            StemKind.VOCALS,
            StemKind.LEAD_VOCALS,
            StemKind.BACKING_VOCALS,
        ),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        two_stage_dry_vocal=True,
    )
    np.testing.assert_allclose(dry_all.stems[StemKind.OTHER], mix * 0.35, atol=1e-4)
    np.testing.assert_allclose(
        dry_all.stems[StemKind.DRUMS]
        + dry_all.stems[StemKind.BASS]
        + dry_all.stems[StemKind.OTHER]
        + dry_all.stems[StemKind.VOCALS],
        mix,
        atol=1e-5,
    )

    # 5. two_stage_dry_vocal=True with VOCALS + LEAD_VOCALS: also subtracts ONE vocal partition
    dry_voc_lead = engine.separate_array(
        mix,
        stems=(
            StemKind.DRUMS,
            StemKind.BASS,
            StemKind.OTHER,
            StemKind.VOCALS,
            StemKind.LEAD_VOCALS,
        ),
        sample_rate_hz=sr,
        overlap=2,
        phase_exact_subtraction=True,
        two_stage_dry_vocal=True,
    )
    np.testing.assert_allclose(dry_voc_lead.stems[StemKind.OTHER], mix * 0.35, atol=1e-4)


def test_b_sw_3_b_sw_4_b_sw_5_separator_profile_clamp_mono_store_and_cache_telemetry(
    tmp_path: Path,
) -> None:
    """B-SW-3, B-SW-4, B-SW-5: hop_length clamp, channels==2 guard, and DiskCacheHit telemetry."""
    from mashup_studio.model_manager import ModelInferenceProfile

    models_dir = tmp_path / "models"
    mgr = ModelManager(models_dir=models_dir)
    model_bytes = _wrap_onnx_model(
        _pb_field_bytes(1, _onnx_node("Identity", ["mix"], ["vocals"], "id_v"))
        + _pb_field_str(2, "id_model")
        + _pb_field_bytes(11, _onnx_value_info("mix", [1, 2, "T"]))
        + _pb_field_bytes(12, _onnx_value_info("vocals", [1, 2, "T"]))
    )
    model_sha = hashlib.sha256(model_bytes).hexdigest()

    # B-SW-4: Mono DiskStemCacheStore is rejected by SubprocessStemSeparator.__init__
    mono_store = DiskStemCacheStore(cache_dir=tmp_path / "mono_cache", channels=1)
    with pytest.raises(ContractValidationError, match="channels=2"):
        SubprocessStemSeparator(model_manager=mgr, cache_store=mono_store)

    # B-SW-3: Profile hop_length > n_fft // 2 is never adopted / clamped cleanly
    stereo_store = DiskStemCacheStore(cache_dir=tmp_path / "stereo_cache", channels=2)
    entry_big_hop = ModelCatalogEntry(
        checkpoint=ModelCheckpointRef(
            model_id="profile-big-hop",
            filename="profile_big_hop.onnx",
            sha256=model_sha,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        ),
        display_name="Profile Big Hop",
        family="mdx_net",
        task=ModelTask.VOCAL_SEPARATION,
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
        inference_profile=ModelInferenceProfile(n_fft=4_096, hop_length=1_024),
    )
    entry_small_fft = ModelCatalogEntry(
        checkpoint=ModelCheckpointRef(
            model_id="profile-small-fft",
            filename="profile_small_fft.onnx",
            sha256=model_sha,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        ),
        display_name="Profile Small FFT",
        family="mdx_net",
        task=ModelTask.VOCAL_SEPARATION,
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
        inference_profile=ModelInferenceProfile(n_fft=512, hop_length=None),
    )
    mgr.register_model(entry_big_hop)
    mgr.register_model(entry_small_fft)
    inst_big = mgr.download_model(
        entry_big_hop.model_id, downloader=lambda _e, dst: dst.write_bytes(model_bytes)
    )
    inst_small = mgr.download_model(
        entry_small_fft.model_id, downloader=lambda _e, dst: dst.write_bytes(model_bytes)
    )

    params_big = StemSeparationParams(
        model_id=entry_big_hop.model_id,
        model_sha256=model_sha,
        sample_rate_hz=48_000,
        overlap=2,
    )
    params_small = StemSeparationParams(
        model_id=entry_small_fft.model_id,
        model_sha256=model_sha,
        sample_rate_hz=48_000,
        overlap=2,
    )

    with SubprocessStemSeparator(
        model_manager=mgr,
        cache_store=stereo_store,
        max_workers=1,
    ) as sep:
        # Caller sets n_fft=1024 with default hop_length=512 while profile wants hop=1024
        _, resolved_big = sep._resolve_effective_params_and_config(
            inst_big,
            params_big,
            SeparationEngineConfig(n_fft=1_024, hop_length=512, prefer_gpu=False),
        )
        assert resolved_big.n_fft == 1_024
        assert resolved_big.hop_length <= resolved_big.n_fft // 2

        # Profile narrows n_fft=512 while default hop_length=512 -> clamped to 256
        _, resolved_small = sep._resolve_effective_params_and_config(
            inst_small,
            params_small,
            SeparationEngineConfig(prefer_gpu=False),
        )
        assert resolved_small.n_fft == 512
        assert resolved_small.hop_length == 256

        # B-SW-5: separate() updates last_telemetry with DiskCacheHit on cache hit
        src_wav = tmp_path / "src.wav"
        tone = np.full((1_024, 2), 0.1, dtype=np.float32)
        soundfile.write(str(src_wav), tone, 48_000, subtype="FLOAT")
        src_sha = compute_file_sha256(src_wav)
        key_voc = StemCacheKey(src_sha, StemKind.VOCALS, params_big)
        stereo_store.put_stem(key_voc, tone)

        initial_telemetry = sep.last_telemetry
        assert initial_telemetry is None
        keys = sep.separate(src_wav, src_sha, params_big, (StemKind.VOCALS,))
        assert keys == {StemKind.VOCALS: key_voc}
        cache_telemetry = sep.last_telemetry
        assert cache_telemetry is not None
        assert cache_telemetry.session_telemetry.active_providers == ("DiskCacheHit",)
        assert cache_telemetry.session_telemetry.execution_mode == "CACHE"
        assert cache_telemetry.forward_passes == 0


def test_p2_b_3_resolve_stem_kind_token_boundaries_and_precedence() -> None:
    """P2-B-3: Token-boundary regexes prioritize compound aliases and avoid substring collisions."""
    from mashup_studio.sep_worker import _resolve_stem_kind_from_output_name

    # Compound vocal aliases must match before "vocals"/"vocal"
    assert _resolve_stem_kind_from_output_name("no_vocals") is StemKind.INSTRUMENTAL
    assert _resolve_stem_kind_from_output_name("out_no_vocals") is StemKind.INSTRUMENTAL
    assert _resolve_stem_kind_from_output_name("stem-no-vocals-0") is StemKind.INSTRUMENTAL
    assert _resolve_stem_kind_from_output_name("out_lead_vocals") is StemKind.LEAD_VOCALS
    assert _resolve_stem_kind_from_output_name("stem_backing_vocals_1") is StemKind.BACKING_VOCALS
    assert _resolve_stem_kind_from_output_name("out_vocals_0") is StemKind.VOCALS
    assert _resolve_stem_kind_from_output_name("vocal_track") is StemKind.VOCALS

    # Unrelated words containing alias substrings must NOT false-match
    assert _resolve_stem_kind_from_output_name("another_out") is None
    assert _resolve_stem_kind_from_output_name("instance_0") is None
    assert _resolve_stem_kind_from_output_name("leader_head") is None
    assert _resolve_stem_kind_from_output_name("keyboard_0") is None


def _p2_identity_onnx_bytes() -> bytes:
    return _wrap_onnx_model(
        _pb_field_bytes(1, _onnx_node("Identity", ["mix"], ["vocals"], "id_v"))
        + _pb_field_str(2, "p2_id_model")
        + _pb_field_bytes(11, _onnx_value_info("mix", [1, 2, "T"]))
        + _pb_field_bytes(12, _onnx_value_info("vocals", [1, 2, "T"]))
    )


def test_p2_b_4_multi_output_mapping_never_overwrites_or_drops(tmp_path: Path) -> None:
    """P2-B-4: Mixed named + unnamed multi-output tensors never overwrite or drop stems."""
    from types import SimpleNamespace
    from typing import Any

    dummy_onnx = tmp_path / "identity_2stem.onnx"
    dummy_onnx.write_bytes(_p2_identity_onnx_bytes())
    engine = OnnxStemEngine(
        dummy_onnx,
        config=SeparationEngineConfig(
            segment_frames=16,
            chunk_frames=64,
            crossfade_frames=0,
            prefer_gpu=False,
        ),
    )

    # Time domain: output 0 is named "instrumental", output 1 is unnamed "out_1"
    raw_0 = np.full((1, 2, 16), 0.2, dtype=np.float32)
    raw_1 = np.full((1, 2, 16), 0.8, dtype=np.float32)
    metas_rev: list[Any] = [SimpleNamespace(name="instrumental"), SimpleNamespace(name="out_1")]
    mapped_time = engine._map_time_outputs(
        [raw_0, raw_1],
        metas_rev,
        seg_len=16,
        channels=2,
        channels_last=False,
        requested_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )
    assert set(mapped_time.keys()) == {StemKind.INSTRUMENTAL, StemKind.VOCALS}
    np.testing.assert_allclose(mapped_time[StemKind.INSTRUMENTAL], 0.2, atol=1e-6)
    np.testing.assert_allclose(mapped_time[StemKind.VOCALS], 0.8, atol=1e-6)

    # STFT domain: output 0 is unnamed "out_0", output 1 is explicitly named "vocals".
    # Two-pass mapping reserves explicitly named "vocals" first so unnamed "out_0" never steals it.
    spec_0 = np.full((1, 4, 9, 4), 0.3, dtype=np.float32)
    spec_1 = np.full((1, 4, 9, 4), 0.7, dtype=np.float32)
    metas_mixed: list[Any] = [SimpleNamespace(name="out_0"), SimpleNamespace(name="vocals")]
    mapped_stft = engine._map_stft_outputs(
        [spec_0, spec_1],
        metas_mixed,
        channels=2,
        requested_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )
    assert set(mapped_stft.keys()) == {StemKind.VOCALS, StemKind.INSTRUMENTAL}
    np.testing.assert_allclose(mapped_stft[StemKind.VOCALS].real, 0.7, atol=1e-6)
    np.testing.assert_allclose(mapped_stft[StemKind.INSTRUMENTAL].real, 0.3, atol=1e-6)

    # 4-stem time domain: ["out_0", "bass", "other", "vocals"] -> out_0 takes unclaimed DRUMS
    t0 = np.full((1, 2, 16), 0.1, dtype=np.float32)
    t1 = np.full((1, 2, 16), 0.2, dtype=np.float32)
    t2 = np.full((1, 2, 16), 0.3, dtype=np.float32)
    t3 = np.full((1, 2, 16), 0.4, dtype=np.float32)
    metas_4: list[Any] = [
        SimpleNamespace(name="out_0"),
        SimpleNamespace(name="bass"),
        SimpleNamespace(name="other"),
        SimpleNamespace(name="vocals"),
    ]
    mapped_4 = engine._map_time_outputs(
        [t0, t1, t2, t3],
        metas_4,
        seg_len=16,
        channels=2,
        channels_last=False,
        requested_stems=(StemKind.VOCALS, StemKind.DRUMS, StemKind.BASS, StemKind.OTHER),
    )
    assert set(mapped_4.keys()) == {StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.VOCALS}
    np.testing.assert_allclose(mapped_4[StemKind.DRUMS], 0.1, atol=1e-6)
    np.testing.assert_allclose(mapped_4[StemKind.BASS], 0.2, atol=1e-6)
    np.testing.assert_allclose(mapped_4[StemKind.OTHER], 0.3, atol=1e-6)
    np.testing.assert_allclose(mapped_4[StemKind.VOCALS], 0.4, atol=1e-6)


def test_p2_b_5_separate_array_forwards_ep_config_to_extract_dry_lead_vocal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-B-5: OnnxStemEngine.separate_array forwards EP config to extract_dry_lead_vocal."""
    from types import SimpleNamespace

    import mashup_studio.sep_worker as sw

    dummy_onnx = tmp_path / "forward_ep.onnx"
    dummy_onnx.write_bytes(_p2_identity_onnx_bytes())

    captured: dict[str, object] = {}

    def _spy_extract_dry_lead_vocal(
        vocal_stem: NDArray[np.float32],
        *,
        sample_rate_hz: int = 48_000,
        **kwargs: object,
    ) -> object:
        captured["sample_rate_hz"] = sample_rate_hz
        captured.update(kwargs)
        zeros = np.zeros_like(vocal_stem, dtype=np.float32)
        return SimpleNamespace(
            dry_lead_vocals=vocal_stem.copy(),
            backing_vocals=zeros,
        )

    monkeypatch.setattr(sw, "extract_dry_lead_vocal", _spy_extract_dry_lead_vocal)

    cfg = SeparationEngineConfig(
        segment_frames=64,
        chunk_frames=128,
        crossfade_frames=0,
        prefer_gpu=False,
        preferred_providers=("CPUExecutionProvider",),
        allow_cpu_fallback=False,
    )
    engine = OnnxStemEngine(dummy_onnx, config=cfg)
    audio = np.full((64, 2), 0.1, dtype=np.float32)
    out = engine.separate_array(
        audio,
        stems=(StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS),
        sample_rate_hz=48_000,
        overlap=2,
        two_stage_dry_vocal=True,
    )
    assert StemKind.LEAD_VOCALS in out.stems
    assert captured["prefer_gpu"] is False
    assert captured["preferred_providers"] == ("CPUExecutionProvider",)
    assert captured["allow_cpu_fallback"] is False


def test_p2_b_6_karaoke_dereverb_config_validation_and_hop_clamping(tmp_path: Path) -> None:
    """P2-B-6: Karaoke/dereverb fields validate in config and clamp hops during profile merge."""
    from typing import Any

    from mashup_studio.model_manager import ModelInferenceProfile

    # Direct validation failures in SeparationEngineConfig.__post_init__
    invalid_kwargs: list[dict[str, Any]] = [
        {"karaoke_n_fft": 0},
        {"karaoke_n_fft": 1023},
        {"karaoke_n_fft": True},
        {"karaoke_hop_length": 0},
        {"karaoke_hop_length": False},
        {"karaoke_n_fft": 1024, "karaoke_hop_length": 1024},
        {"karaoke_compensate": 0.0},
        {"karaoke_compensate": float("nan")},
        {"karaoke_compensate": float("inf")},
        {"karaoke_compensate": True},
        {"karaoke_model_sample_rate_hz": 0},
        {"karaoke_model_sample_rate_hz": True},
        {"dereverb_n_fft": -4},
        {"dereverb_n_fft": 513},
        {"dereverb_hop_length": -1},
        {"dereverb_n_fft": 512, "dereverb_hop_length": 512},
        {"dereverb_compensate": -1.0},
        {"dereverb_compensate": float("nan")},
        {"dereverb_model_sample_rate_hz": -44_100},
    ]
    for bad in invalid_kwargs:
        with pytest.raises(ContractValidationError):
            SeparationEngineConfig(**bad)

    # Profile hop clamping for karaoke & dereverb in _resolve_effective_params_and_config
    models_dir = tmp_path / "models"
    cache_dir = tmp_path / "cache"
    mgr = ModelManager(models_dir=models_dir)
    store = DiskStemCacheStore(cache_dir=cache_dir)

    model_bytes = _p2_identity_onnx_bytes()
    model_sha = hashlib.sha256(model_bytes).hexdigest()

    primary_entry = ModelCatalogEntry(
        checkpoint=ModelCheckpointRef(
            model_id="p2-primary-vocal",
            filename="p2_primary.onnx",
            sha256=model_sha,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        ),
        display_name="Primary",
        family="custom_onnx",
        task=ModelTask.VOCAL_SEPARATION,
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )
    kara_entry = ModelCatalogEntry(
        checkpoint=ModelCheckpointRef(
            model_id="p2-kara-big-hop",
            filename="p2_kara.onnx",
            sha256=model_sha,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        ),
        display_name="Kara Big Hop",
        family="custom_onnx",
        task=ModelTask.KARAOKE_LEAD_BACKING,
        output_stems=(StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS),
        inference_profile=ModelInferenceProfile(n_fft=4_096, hop_length=1_024),
    )
    derev_entry = ModelCatalogEntry(
        checkpoint=ModelCheckpointRef(
            model_id="p2-derev-small-fft",
            filename="p2_derev.onnx",
            sha256=model_sha,
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        ),
        display_name="Derev Small FFT",
        family="custom_onnx",
        task=ModelTask.DEREVERB,
        output_stems=(StemKind.LEAD_VOCALS,),
        inference_profile=ModelInferenceProfile(n_fft=512, hop_length=512),
    )
    for entry in (primary_entry, kara_entry, derev_entry):
        mgr.register_model(entry)
        mgr.download_model(entry.model_id, downloader=lambda _e, dst: dst.write_bytes(model_bytes))

    inst_primary = mgr.activate_model(primary_entry.model_id)
    params = StemSeparationParams(
        model_id=primary_entry.model_id,
        model_sha256=model_sha,
        sample_rate_hz=48_000,
        overlap=2,
        two_stage_dry_vocal=True,
    )

    with SubprocessStemSeparator(model_manager=mgr, cache_store=store, max_workers=1) as sep:
        _, resolved = sep._resolve_effective_params_and_config(
            inst_primary,
            params,
            SeparationEngineConfig(
                karaoke_n_fft=1_024,
                prefer_gpu=False,
            ),
        )
        assert resolved.karaoke_n_fft == 1_024
        assert resolved.karaoke_hop_length == 512
        assert resolved.dereverb_n_fft == 512
        assert resolved.dereverb_hop_length == 256

        # Pass-3: unconditional hop clamping even when karaoke/dereverb paths are explicit
        # (bypassing profile resolution), plus n_fft < 16 and hop > DEFAULT_STFT_N_FFT // 2 guards.
        with pytest.raises(ContractValidationError, match=">= 16"):
            SeparationEngineConfig(karaoke_n_fft=8, karaoke_hop_length=4)
        with pytest.raises(ContractValidationError, match="karaoke_hop_length"):
            SeparationEngineConfig(karaoke_hop_length=2_048)

        _, resolved_explicit = sep._resolve_effective_params_and_config(
            inst_primary,
            params,
            SeparationEngineConfig(
                karaoke_model_path=str(mgr.models_dir / kara_entry.filename),
                karaoke_n_fft=512,
                dereverb_model_path=str(mgr.models_dir / derev_entry.filename),
                dereverb_n_fft=512,
                prefer_gpu=False,
            ),
        )
        assert resolved_explicit.karaoke_n_fft == 512
        assert resolved_explicit.karaoke_hop_length == 256
        assert resolved_explicit.dereverb_n_fft == 512
        assert resolved_explicit.dereverb_hop_length == 256


def test_large_model_cpu_low_memory_session_options_and_sigkill_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large checkpoints (>=256 MiB) enable low-memory CPU ORT options and clear SIGKILL errors."""
    from types import SimpleNamespace

    import mashup_studio.sep_worker as sw

    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.enable_mem_pattern = True
            self.enable_cpu_mem_arena = True
            self.execution_mode: object = "ORT_PARALLEL"
            self.graph_optimization_level: object = "ORT_ENABLE_ALL"
            self.config_entries: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str) -> None:
            self.config_entries[key] = value

    class _FakeExecMode:
        ORT_SEQUENTIAL: object = "ORT_SEQUENTIAL"

    class _FakeOptLevel:
        ORT_DISABLE_ALL: object = "ORT_DISABLE_ALL"

    class _FakeOrt:
        ExecutionMode: sw._OnnxExecutionModeProtocol = _FakeExecMode()
        GraphOptimizationLevel = _FakeOptLevel()

        @staticmethod
        def get_available_providers() -> list[str]:
            return ["CPUExecutionProvider"]

        @staticmethod
        def SessionOptions() -> _FakeSessionOptions:
            return _FakeSessionOptions()

        @staticmethod
        def InferenceSession(
            path_or_bytes: str,
            sess_options: object | None = None,
            providers: Sequence[str] | None = None,
        ) -> sw._OnnxInferenceSessionProtocol:
            del path_or_bytes, sess_options, providers
            raise AssertionError("not called")

    fake_ort = _FakeOrt()

    # Small model (<256 MiB) on CPU keeps fast defaults (arena & graph opts untouched)
    small_opts, _, small_mem_pat, _ = sw._configure_session_options(
        fake_ort,
        ("CPUExecutionProvider",),
        model_size_bytes=64 * 1024 * 1024,
    )
    assert isinstance(small_opts, _FakeSessionOptions)
    assert small_mem_pat is True
    assert small_opts.enable_cpu_mem_arena is True
    assert small_opts.graph_optimization_level == "ORT_ENABLE_ALL"
    assert small_opts.config_entries == {}

    # Large model (>=256 MiB, e.g. 953 MB RoFormer) on CPU engages low-memory mode (~4 GB peak)
    large_opts, _, large_mem_pat, exec_mode = sw._configure_session_options(
        fake_ort,
        ("CPUExecutionProvider",),
        model_size_bytes=sw.LARGE_MODEL_LOW_MEM_BYTES,
    )
    assert isinstance(large_opts, _FakeSessionOptions)
    assert large_mem_pat is False
    assert exec_mode == "ORT_SEQUENTIAL"
    assert large_opts.enable_cpu_mem_arena is False
    assert large_opts.graph_optimization_level == "ORT_DISABLE_ALL"
    assert large_opts.config_entries.get("session.disable_prepacking") == "1"

    # Large model on GPU keeps GPU graph optimizations enabled (only CPU-only uses ORT_DISABLE_ALL)
    gpu_opts, _, gpu_mem_pat, _ = sw._configure_session_options(
        fake_ort,
        ("CUDAExecutionProvider", "CPUExecutionProvider"),
        model_size_bytes=sw.LARGE_MODEL_LOW_MEM_BYTES,
    )
    assert isinstance(gpu_opts, _FakeSessionOptions)
    assert gpu_mem_pat is True
    assert gpu_opts.enable_cpu_mem_arena is True
    assert gpu_opts.graph_optimization_level == "ORT_ENABLE_ALL"

    # release_session() frees handle, preserves telemetry, and recreates cleanly on next call
    model_path = tmp_path / "dummy_large_stub.onnx"
    model_path.write_bytes(b"onnx-stub")
    created_count = 0

    class _FakeTimeSess:
        def get_inputs(self) -> list[object]:
            return [SimpleNamespace(name="mix", shape=(1, 2, 16))]

        def get_outputs(self) -> list[object]:
            return [SimpleNamespace(name="sources", shape=(1, 2, 2, 16))]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(
            self,
            _outs: object,
            feed: dict[str, NDArray[np.float32]],
        ) -> list[NDArray[np.float32]]:
            x = feed["mix"]
            return [np.stack([x * 0.5, x * 0.5], axis=1)]

    def _fake_factory(*_args: object, **_kwargs: object) -> _FakeTimeSess:
        nonlocal created_count
        created_count += 1
        return _FakeTimeSess()

    engine = OnnxStemEngine(
        model_path,
        config=SeparationEngineConfig(
            segment_frames=16, chunk_frames=32, crossfade_frames=0, prefer_gpu=False
        ),
        session_factory=_fake_factory,
    )
    assert created_count == 1
    engine.release_session()
    assert engine.telemetry.active_providers == ("CPUExecutionProvider",)
    out = engine.separate_array(
        np.zeros((16, 2), dtype=np.float32),
        stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
        sample_rate_hz=48_000,
        overlap=2,
    )
    assert created_count == 2
    assert set(out.stems.keys()) == {StemKind.VOCALS, StemKind.INSTRUMENTAL}

    # Silent-drop-to-CPU rebuild on large checkpoints re-creates session with low-mem CPU opts
    # and maps rebuild errors cleanly to AudioProcessingError (never leaking raw exceptions).
    monkeypatch.setattr(sw, "LARGE_MODEL_LOW_MEM_BYTES", 4)
    seen_calls: list[tuple[bool, list[str]]] = []

    def _silent_drop_factory(
        _path: str,
        *,
        sess_options: object = None,
        providers: list[str] | None = None,
    ) -> _FakeTimeSess:
        mem_pat = bool(getattr(sess_options, "enable_mem_pattern", True))
        seen_calls.append((mem_pat, list(providers or [])))
        return _FakeTimeSess()

    rebuilt = sw.create_separation_onnx_session(
        model_path,
        preferred_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        allow_cpu_fallback=True,
        session_factory=_silent_drop_factory,
    )
    assert len(seen_calls) == 2
    assert seen_calls[0][1] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert seen_calls[1] == (False, ["CPUExecutionProvider"])
    assert rebuilt.telemetry.fell_back_to_cpu is True
    assert rebuilt.telemetry.enable_mem_pattern is False

    fail_calls = 0

    def _failing_rebuild_factory(
        _path: str,
        *,
        sess_options: object = None,
        providers: list[str] | None = None,
    ) -> _FakeTimeSess:
        nonlocal fail_calls
        del sess_options, providers
        fail_calls += 1
        if fail_calls == 2:
            raise RuntimeError("simulated rebuild boom")
        return _FakeTimeSess()

    with pytest.raises(AudioProcessingError, match="rebuilding low-memory CPUExecutionProvider"):
        sw.create_separation_onnx_session(
            model_path,
            preferred_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
            allow_cpu_fallback=True,
            session_factory=_failing_rebuild_factory,
        )

    # Large checkpoint with two_stage_dry_vocal=True releases Stage-0 session before Stage-1
    engine_large = OnnxStemEngine(
        model_path,
        config=SeparationEngineConfig(
            segment_frames=16, chunk_frames=32, crossfade_frames=0, prefer_gpu=False
        ),
        session_factory=_fake_factory,
    )
    from mashup_studio.stem_post import extract_dry_lead_vocal as orig_dry

    released_before_stage1: list[bool] = []

    def _spy_dry(
        vocal_audio: NDArray[np.float32],
        **kwargs: object,
    ) -> object:
        released_before_stage1.append(engine_large._handle is None)
        return orig_dry(vocal_audio, sample_rate_hz=int(str(kwargs.get("sample_rate_hz", 48_000))))

    monkeypatch.setattr(sw, "extract_dry_lead_vocal", _spy_dry)
    engine_large.separate_array(
        np.zeros((16, 2), dtype=np.float32),
        stems=(StemKind.LEAD_VOCALS, StemKind.INSTRUMENTAL),
        sample_rate_hz=48_000,
        overlap=2,
        two_stage_dry_vocal=True,
    )
    assert released_before_stage1 == [True]

    # SIGKILL (exitcode=-9) surfaces an actionable OOM message instead of a bare exitcode
    class _FakeKilledProc:
        pid = 99999
        exitcode = -9

        def start(self) -> None:
            return None

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float | None = None) -> None:
            del timeout

    class _FakePipe:
        def poll(self, timeout: float = 0.0) -> bool:
            del timeout
            return False

        def close(self) -> None:
            return None

    class _FakeCtx:
        def Pipe(self, duplex: bool = False) -> tuple[_FakePipe, _FakePipe]:
            del duplex
            return (_FakePipe(), _FakePipe())

        def Process(self, **_kwargs: object) -> _FakeKilledProc:
            return _FakeKilledProc()

    import multiprocessing

    monkeypatch.setattr(multiprocessing, "get_context", lambda _m: _FakeCtx())
    chk = ModelCheckpointRef(
        model_id="kim-mel-band-roformer-vocals",
        filename=model_path.name,
        sha256="b" * 64,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    with sw.SeparationWorkerPool(max_workers=1) as pool:
        job = pool.submit(
            source_path=model_path,
            source_audio_sha256="a" * 64,
            params=StemSeparationParams(
                model_id="kim-mel-band-roformer-vocals",
                model_sha256="b" * 64,
                sample_rate_hz=48_000,
                overlap=2,
            ),
            stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            model_path=model_path,
            model_checkpoint=chk,
            cache_dir=tmp_path,
            config=SeparationEngineConfig(prefer_gpu=False),
        )
        with pytest.raises(AudioProcessingError, match=r"SIGKILL / exitcode=-9.*RAM"):
            job.result(timeout=5.0)
