"""Comprehensive verification tests for mashup-specific stem post-processing."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from scipy.signal import fftconvolve

from mashup_studio.contracts import (
    AudioProcessingError,
    CacheIntegrityError,
    ContractValidationError,
    LicenseComplianceError,
    ModelCheckpointRef,
    ModelLicenseTier,
)
from mashup_studio.model_manager import (
    BUILTIN_MODEL_CATALOG,
    UVR_MANDATORY_CREDIT,
    ModelManager,
    ModelTask,
)
from mashup_studio.stem_post import (
    UVR_DEECHO_DEREVERB_CHECKPOINT,
    UVR_MANDATORY_ATTRIBUTION,
    UVR_MDXNET_KARA_2_CHECKPOINT,
    DryVocalPipeline,
    DryVocalStageBackend,
    SubtractionMode,
    VocalNullMetrics,
    WienerBleedGateConfig,
    apply_wiener_bleed_gate,
    extract_dry_lead_vocal,
    subtract_vocal_phase_exact,
    validate_track_b_model,
    validate_track_b_model_path,
    verify_vocal_subtraction_null,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Pure-Python Minimal ONNX Protobuf Builders (Zero External Downloads/Mocks)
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
    parts.append(_pb_field_varint(2, 1))  # TensorProto.FLOAT
    parts.append(_pb_field_str(8, name))
    parts.append(_pb_field_bytes(9, arr.tobytes()))
    return b"".join(parts)


def _onnx_node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str,
) -> bytes:
    parts = [_pb_field_str(1, inp) for inp in inputs]
    parts.extend(_pb_field_str(2, out) for out in outputs)
    parts.append(_pb_field_str(3, name))
    parts.append(_pb_field_str(4, op_type))
    return b"".join(parts)


def _build_scale_onnx_bytes(
    *,
    input_dims: Sequence[int | str],
    scale: float,
    graph_name: str,
) -> bytes:
    """Build a valid ONNX (IR 8, opset 13) Mul scaling graph for real ORT execution."""
    scale_init = _onnx_tensor_f32("scale_factor", np.array([scale], dtype=np.float32))
    mul_node = _onnx_node("Mul", ["audio_in", "scale_factor"], ["audio_out"], "mul_scale")
    graph_proto = (
        _pb_field_bytes(1, mul_node)
        + _pb_field_str(2, graph_name)
        + _pb_field_bytes(5, scale_init)
        + _pb_field_bytes(11, _onnx_value_info("audio_in", input_dims))
        + _pb_field_bytes(12, _onnx_value_info("audio_out", input_dims))
    )
    opset_import = _pb_field_str(1, "") + _pb_field_varint(2, 13)
    return (
        _pb_field_varint(1, 8) + _pb_field_bytes(7, graph_proto) + _pb_field_bytes(8, opset_import)
    )


# ---------------------------------------------------------------------------
# Deterministic Synthetic Audio Helpers
# ---------------------------------------------------------------------------


def _rms(audio: NDArray[np.float32] | NDArray[np.float64]) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    return float(math.sqrt(float(np.mean(arr * arr))))


def _db(value: float, ref: float = 1.0) -> float:
    return 20.0 * math.log10(max(value, 1e-12) / max(ref, 1e-12))


def _synthesize_multicomponent_stereo_mix(
    *,
    sample_rate_hz: int = 48_000,
    duration_seconds: float = 4.0,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], list[int]]:
    """Build stereo (source_mix, vocals, true_instrumental, drum_peak_indices)."""
    n_frames = round(duration_seconds * sample_rate_hz)
    t = np.arange(n_frames, dtype=np.float64) / sample_rate_hz
    rng = np.random.default_rng(12345)

    # 1. Sharp transient kick & snare impulses every 0.5 s (120 BPM).
    drums = np.zeros((n_frames, 2), dtype=np.float64)
    peak_indices: list[int] = []
    hit_len = round(0.08 * sample_rate_hz)
    t_hit = np.arange(hit_len, dtype=np.float64) / sample_rate_hz
    for beat_idx in range(round(duration_seconds * 2)):
        start = round((0.25 + 0.5 * beat_idx) * sample_rate_hz)
        if start + hit_len >= n_frames:
            break
        if beat_idx % 2 == 0:
            # Punchy kick transient with sharp click spike at sample 0..4
            freq = 50.0 + 110.0 * np.exp(-t_hit * 45.0)
            phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate_hz
            hit = 0.55 * np.sin(phase) * np.exp(-t_hit * 20.0)
            hit[0] += 0.40
            hit[1] += 0.25
            drums[start : start + hit_len, 0] += hit
            drums[start : start + hit_len, 1] += hit
        else:
            # Crisp snare transient
            snare = 0.35 * np.sin(2.0 * np.pi * 220.0 * t_hit) * np.exp(-t_hit * 35.0)
            crack = 0.30 * rng.standard_normal(hit_len) * np.exp(-t_hit * 65.0)
            hit = snare + crack
            hit[0] += 0.35
            drums[start : start + hit_len, 0] += hit
            drums[start : start + hit_len, 1] += 0.92 * hit
        peak_indices.append(start)

    # 2. Sub-bass + stereo melody synth
    bass_mono = 0.22 * np.sin(2.0 * np.pi * 65.41 * t) + 0.08 * np.sin(2.0 * np.pi * 130.81 * t)
    mel_l = 0.14 * np.sin(2.0 * np.pi * 440.0 * t) + 0.10 * np.sin(2.0 * np.pi * 659.25 * t)
    mel_r = 0.14 * np.sin(2.0 * np.pi * 440.0 * t + 0.4) + 0.10 * np.sin(2.0 * np.pi * 554.37 * t)
    true_inst = np.stack([drums[:, 0] + bass_mono + mel_l, drums[:, 1] + bass_mono + mel_r], axis=1)

    # 3. Expressive vocal stem (harmonic vibrato)
    vibrato = 5.0 * np.sin(2.0 * np.pi * 5.5 * t)
    v_phase = 2.0 * np.pi * np.cumsum(330.0 + vibrato) / sample_rate_hz
    v_env = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.clip(t / duration_seconds, 0.0, 1.0)))
    voc_mono = v_env * (
        0.20 * np.sin(v_phase) + 0.10 * np.sin(2.0 * v_phase) + 0.05 * np.sin(3.0 * v_phase)
    )
    vocals = np.stack([voc_mono, voc_mono * 0.98], axis=1)

    source_mix = true_inst + vocals
    peak = float(np.max(np.abs(source_mix)))
    if peak > 0.95:
        scale = 0.95 / peak
        source_mix *= scale
        true_inst *= scale
        vocals *= scale

    return (
        np.ascontiguousarray(source_mix, dtype=np.float32),
        np.ascontiguousarray(vocals, dtype=np.float32),
        np.ascontiguousarray(true_inst, dtype=np.float32),
        peak_indices,
    )


# ---------------------------------------------------------------------------
# 1. MANDATORY Polarity-Inversion Vocal-Null & Hybrid Subtraction Tests
# ---------------------------------------------------------------------------


def test_polarity_inversion_vocal_null_and_transient_preservation() -> None:
    """Mandatory CI check: polarity-inverted vocal subtraction nulls against original mix."""
    source_mix, vocals, true_inst, drum_peaks = _synthesize_multicomponent_stereo_mix(
        sample_rate_hz=48_000, duration_seconds=4.0
    )

    instrumental = subtract_vocal_phase_exact(
        source_mix, vocals, mode=SubtractionMode.POLARITY_INVERTED
    )
    assert instrumental.dtype == np.float32
    assert instrumental.shape == source_mix.shape
    assert instrumental.flags.c_contiguous
    assert np.all(np.isfinite(instrumental))

    # Quantitative null verification: instrumental + vocal_stem nulls against source_mix.
    metrics = verify_vocal_subtraction_null(source_mix, vocals, instrumental)
    assert isinstance(metrics, VocalNullMetrics)
    assert metrics.passes is True
    assert metrics.max_abs_error < 1e-6
    assert metrics.rms_error < 1e-6
    assert metrics.null_depth_db < -120.0

    # Independently verify residual directly in float64.
    direct_residual = (
        instrumental.astype(np.float64) + vocals.astype(np.float64)
    ) - source_mix.astype(np.float64)
    assert float(np.max(np.abs(direct_residual))) < 1e-6

    # Verify crisp kick & snare drum transient peak fidelity is preserved sample-exactly.
    for peak_idx in drum_peaks:
        np.testing.assert_allclose(
            instrumental[peak_idx],
            true_inst[peak_idx],
            atol=1e-6,
            rtol=1e-6,
        )

    # Confirm verify_vocal_subtraction_null rejects non-nulling / degraded instrumentals.
    degraded_inst = (instrumental * 0.92).astype(np.float32)
    failed_metrics = verify_vocal_subtraction_null(source_mix, vocals, degraded_inst)
    assert failed_metrics.passes is False
    assert failed_metrics.max_abs_error > 1e-3
    assert failed_metrics.null_depth_db > -60.0


def test_subtract_vocal_phase_exact_mono_and_silent_null() -> None:
    sr = 44_100
    t = np.arange(sr, dtype=np.float64) / sr
    inst_true = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    vocal = (0.3 * np.sin(2.0 * np.pi * 550.0 * t)).astype(np.float32)
    mix = (inst_true + vocal).astype(np.float32)

    inst = subtract_vocal_phase_exact(mix, vocal)
    assert inst.ndim == 1
    assert inst.shape == mix.shape
    metrics = verify_vocal_subtraction_null(mix, vocal, inst)
    assert metrics.passes is True
    assert metrics.max_abs_error < 1e-6
    assert metrics.null_depth_db < -120.0

    # Exact silent mix produces -inf dB null and passes.
    zeros = np.zeros((1_024, 2), dtype=np.float32)
    z_inst = subtract_vocal_phase_exact(zeros, zeros)
    z_metrics = verify_vocal_subtraction_null(zeros, zeros, z_inst)
    assert z_metrics.passes is True
    assert z_metrics.max_abs_error == 0.0
    assert z_metrics.null_depth_db == -math.inf


def test_subtract_vocal_hybrid_magnitude_with_subtraction_phase() -> None:
    """Hybrid mode fuses neural instrumental magnitude with phase-exact subtraction phase."""
    sr = 48_000
    source_mix, vocals, true_inst, drum_peaks = _synthesize_multicomponent_stereo_mix(
        sample_rate_hz=sr, duration_seconds=2.0
    )

    # Simulate a neural direct instrumental whose magnitude spectrum matches true_inst
    # (unit-gain all-pass phase dispersion within STFT frames), softening drum impulse peaks
    # without altering spectral energy.
    n_fft = 2_048
    hop = 512
    n_frames = true_inst.shape[0]
    freqs = np.fft.rfftfreq(n_frames, d=1.0 / sr)
    # Unit-magnitude full-band all-pass phase dispersion (constant shift + quadratic group delay
    # <= 6 ms, well within the 42 ms STFT window) so magnitude spectrum matches true_inst while
    # phase and sharp drum impulse peaks are distorted.
    norm_f = freqs / (0.5 * sr)
    allpass_h = np.exp(-1j * (1.35 + 36.0 * (norm_f**2)))
    smeared_l = np.fft.irfft(
        np.fft.rfft(true_inst[:, 0].astype(np.float64)) * allpass_h, n=n_frames
    )
    smeared_r = np.fft.irfft(
        np.fft.rfft(true_inst[:, 1].astype(np.float64)) * allpass_h, n=n_frames
    )
    direct_inst = np.ascontiguousarray(np.stack([smeared_l, smeared_r], axis=1), dtype=np.float32)

    hybrid = subtract_vocal_phase_exact(
        source_mix,
        vocals,
        mode=SubtractionMode.MAGNITUDE_WITH_SUBTRACTION_PHASE,
        direct_instrumental=direct_inst,
        n_fft=n_fft,
        hop_length=hop,
    )
    assert hybrid.dtype == np.float32
    assert hybrid.shape == source_mix.shape
    assert np.all(np.isfinite(hybrid))

    # Hybrid output restores waveform phase coherence and exact drum transient samples vs
    # the all-pass phase-dispersed neural direct_inst estimate.
    smeared_err = _rms(direct_inst - true_inst)
    hybrid_err = _rms(hybrid - true_inst)
    assert smeared_err > 0.10
    assert hybrid_err < 0.15 * smeared_err

    smeared_peak_err = float(
        np.mean([abs(float(direct_inst[p, 0]) - float(true_inst[p, 0])) for p in drum_peaks])
    )
    hybrid_peak_err = float(
        np.mean([abs(float(hybrid[p, 0]) - float(true_inst[p, 0])) for p in drum_peaks])
    )
    assert smeared_peak_err > 0.10
    assert hybrid_peak_err < 0.20 * smeared_peak_err

    smeared_corr = float(np.corrcoef(direct_inst[:, 0], true_inst[:, 0])[0, 1])
    hybrid_corr = float(np.corrcoef(hybrid[:, 0], true_inst[:, 0])[0, 1])
    assert abs(smeared_corr) < 0.35
    assert hybrid_corr > 0.98

    # Also verify exact magnitude preservation on a clean stationary tone with inverted phase.
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    voc_zero = np.zeros_like(tone)
    # Direct estimate has 0.6x magnitude and flipped phase (-0.6 * tone); hybrid takes 0.6x
    # magnitude with subtraction's positive phase (+0.6 * tone)!
    direct_flipped = (-0.6 * tone).astype(np.float32)
    restored = subtract_vocal_phase_exact(
        tone,
        voc_zero,
        mode=SubtractionMode.MAGNITUDE_WITH_SUBTRACTION_PHASE,
        direct_instrumental=direct_flipped,
    )
    interior = slice(4_096, sr - 4_096)
    expected = 0.6 * tone[interior]
    corr = float(np.corrcoef(restored[interior], expected)[0, 1])
    assert corr > 0.999
    assert _rms(restored[interior]) == pytest.approx(_rms(expected), rel=0.03)


def test_subtract_vocal_phase_exact_validation_errors() -> None:
    arr = np.zeros((1_024, 2), dtype=np.float32)
    wrong_shape = np.zeros((512, 2), dtype=np.float32)
    with pytest.raises(AudioProcessingError, match="does not match"):
        subtract_vocal_phase_exact(arr, wrong_shape)
    with pytest.raises(AudioProcessingError, match="direct_instrumental is required"):
        subtract_vocal_phase_exact(arr, arr, mode=SubtractionMode.MAGNITUDE_WITH_SUBTRACTION_PHASE)
    bad = arr.copy()
    bad[10, 0] = float("nan")
    with pytest.raises(AudioProcessingError, match="NaN or infinite"):
        subtract_vocal_phase_exact(bad, arr)
    with pytest.raises(ContractValidationError, match="SubtractionMode"):
        subtract_vocal_phase_exact(arr, arr, mode=cast("SubtractionMode", "invalid"))
    with pytest.raises(AudioProcessingError, match="floating-point"):
        subtract_vocal_phase_exact(
            cast("NDArray[np.float32]", np.zeros((100, 2), dtype=np.int16)), arr[:100]
        )


# ---------------------------------------------------------------------------
# 2. Two-Stage Dry Lead Acapella Pipeline (Karaoke -> Dereverb) Tests
# ---------------------------------------------------------------------------


def test_dry_vocal_pipeline_dsp_karaoke_and_dereverb_separation() -> None:
    """Stage 1 strips stereo backing harmonies; Stage 2 suppresses studio reverb tails."""
    sr = 48_000
    duration_s = 3.6
    n_frames = round(duration_s * sr)
    t = np.arange(n_frames, dtype=np.float64) / sr
    rng = np.random.default_rng(2026)

    # Dry center-panned lead vocal active in [0.2, 0.9] s and [1.8, 2.5] s.
    lead_env = np.zeros(n_frames, dtype=np.float64)
    for s0, s1 in ((0.2, 0.9), (1.8, 2.5)):
        i0, i1 = round(s0 * sr), round(s1 * sr)
        fade = round(0.02 * sr)
        lead_env[i0:i1] = 1.0
        lead_env[i0 : i0 + fade] = np.linspace(0.0, 1.0, fade)
        lead_env[i1 - fade : i1] = np.linspace(1.0, 0.0, fade)

    lead_mono = lead_env * (
        0.35 * np.sin(2.0 * np.pi * 340.0 * t)
        + 0.22 * np.sin(2.0 * np.pi * 680.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 1_020.0 * t)
    )

    # Convolve lead vocal with a realistic energy-normalized studio room reverb IR (RT60 ~0.6 s).
    ir_len = round(0.65 * sr)
    ir_t = np.arange(ir_len, dtype=np.float64) / sr
    reverb_ir = np.zeros(ir_len, dtype=np.float64)
    reverb_ir[0] = 1.0
    pre_delay = round(0.045 * sr)
    tail_noise = rng.standard_normal(ir_len - pre_delay)
    raw_tail = tail_noise * np.exp(-ir_t[pre_delay:] / 0.22)
    # Normalize diffuse tail energy to a realistic studio vocal reverb wet/dry ratio (~-6 dB).
    reverb_ir[pre_delay:] = raw_tail * (0.45 / max(float(np.linalg.norm(raw_tail)), 1e-12))
    # Add discrete room reflections for tonal decay tails.
    for echo_s, amp in ((0.09, 0.22), (0.17, 0.15), (0.26, 0.10), (0.37, 0.07), (0.48, 0.04)):
        reverb_ir[round(echo_s * sr)] += amp

    wet_lead_mono = np.asarray(fftconvolve(lead_mono, reverb_ir, mode="full"), dtype=np.float64)[
        :n_frames
    ]

    # Stereo-panned backing chorus harmonies (hard-left 510 Hz + hard-right 615 Hz) active across
    # the vocal phrases.
    backing_l = lead_env * 0.30 * np.sin(2.0 * np.pi * 510.0 * t)
    backing_r = lead_env * 0.30 * np.sin(2.0 * np.pi * 615.0 * t)

    vocal_stem = np.ascontiguousarray(
        np.stack([wet_lead_mono + backing_l, wet_lead_mono + backing_r], axis=1),
        dtype=np.float32,
    )

    result = extract_dry_lead_vocal(vocal_stem, sample_rate_hz=sr)
    assert result.sample_rate_hz == sr
    assert result.dry_lead_vocals.shape == vocal_stem.shape
    assert result.stage1_lead_vocals.shape == vocal_stem.shape
    assert result.backing_vocals.shape == vocal_stem.shape
    assert result.reverb_residual.shape == vocal_stem.shape
    assert result.dry_lead_vocals.dtype == np.float32
    assert len(result.stages) == 2
    assert result.stages[0].stage_name == "karaoke"
    assert result.stages[0].stage_order == 1
    assert result.stages[0].backend is DryVocalStageBackend.DSP
    assert result.stages[1].stage_name == "dereverb"
    assert result.stages[1].stage_order == 2
    assert result.stages[1].backend is DryVocalStageBackend.DSP

    # Verify unity sum across both stages.
    np.testing.assert_allclose(
        result.stage1_lead_vocals + result.backing_vocals, vocal_stem, atol=1e-5
    )
    np.testing.assert_allclose(
        result.dry_lead_vocals + result.reverb_residual, result.stage1_lead_vocals, atol=1e-5
    )

    # Stage 1 Karaoke: panned side backing energy must be drastically stripped from lead_vocals
    # while center lead vocal energy is preserved.
    active = slice(round(0.30 * sr), round(0.80 * sr))
    in_side = 0.5 * (vocal_stem[active, 0] - vocal_stem[active, 1])
    s1_side = 0.5 * (result.stage1_lead_vocals[active, 0] - result.stage1_lead_vocals[active, 1])
    s1_mid = 0.5 * (result.stage1_lead_vocals[active, 0] + result.stage1_lead_vocals[active, 1])
    assert _rms(in_side) > 0.10
    assert _rms(s1_side) < 1e-4  # Center-lead output has near-zero panned backing side bleed
    assert _rms(result.backing_vocals[active]) > 0.15
    assert _rms(s1_mid) > 0.85 * _rms(wet_lead_mono[active])

    # Stage 2 Dereverb: reverb tail energy in post-syllable windows drops markedly while
    # active lead syllable RMS remains strong.
    tail_win1 = slice(round(1.02 * sr), round(1.55 * sr))
    tail_win2 = slice(round(2.62 * sr), round(3.15 * sr))
    s1_tail_rms = 0.5 * (
        _rms(result.stage1_lead_vocals[tail_win1]) + _rms(result.stage1_lead_vocals[tail_win2])
    )
    dry_tail_rms = 0.5 * (
        _rms(result.dry_lead_vocals[tail_win1]) + _rms(result.dry_lead_vocals[tail_win2])
    )
    tail_reduction_db = _db(s1_tail_rms, dry_tail_rms)
    assert s1_tail_rms > 0.02
    assert tail_reduction_db > 8.0  # Significant studio reverb tail suppression

    active_loss_db = _db(
        _rms(result.stage1_lead_vocals[active]), _rms(result.dry_lead_vocals[active])
    )
    assert abs(active_loss_db) < 2.0  # Direct lead vocal preserved


def test_dry_vocal_pipeline_mono_and_sequential_callable_order() -> None:
    sr = 48_000
    t = np.arange(sr, dtype=np.float64) / sr
    mono_vocal = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # DSP mono path preserves 1D shape.
    mono_res = extract_dry_lead_vocal(mono_vocal, sample_rate_hz=sr)
    assert mono_res.dry_lead_vocals.ndim == 1
    assert mono_res.dry_lead_vocals.shape == mono_vocal.shape
    assert np.all(np.isfinite(mono_res.dry_lead_vocals))

    # Callable path verifies strict Stage 1 -> Stage 2 sequential dataflow.
    call_log: list[tuple[str, float]] = []

    def stage1_karaoke(
        audio: NDArray[np.float32], sample_rate: int
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        assert sample_rate == sr
        call_log.append(("karaoke", float(np.max(np.abs(audio)))))
        lead = (audio * 0.7).astype(np.float32)
        backing = (audio - lead).astype(np.float32)
        return lead, backing

    def stage2_dereverb(audio: NDArray[np.float32], sample_rate: int) -> NDArray[np.float32]:
        assert sample_rate == sr
        call_log.append(("dereverb", float(np.max(np.abs(audio)))))
        return (audio * 0.8).astype(np.float32)

    res = extract_dry_lead_vocal(
        mono_vocal,
        sample_rate_hz=sr,
        karaoke_fn=stage1_karaoke,
        dereverb_fn=stage2_dereverb,
        karaoke_model_id="mel-band-roformer-karaoke-mit",
        dereverb_model_id="uvr-deecho-dereverb-mit",
    )
    assert [name for name, _ in call_log] == ["karaoke", "dereverb"]
    assert call_log[0][1] == pytest.approx(0.4, abs=1e-3)
    assert call_log[1][1] == pytest.approx(0.28, abs=1e-3)  # Stage 2 received Stage 1's output
    assert res.stages[0].backend is DryVocalStageBackend.CALLABLE
    assert res.stages[1].backend is DryVocalStageBackend.CALLABLE
    np.testing.assert_allclose(res.stage1_lead_vocals, mono_vocal * 0.7, atol=1e-6)
    np.testing.assert_allclose(res.backing_vocals, mono_vocal * 0.3, atol=1e-6)
    np.testing.assert_allclose(res.dry_lead_vocals, mono_vocal * 0.56, atol=1e-6)
    np.testing.assert_allclose(res.reverb_residual, mono_vocal * 0.14, atol=1e-6)


def test_dry_vocal_pipeline_real_onnx_runtime_execution(tmp_path: Path) -> None:
    """Execute both Karaoke (4D STFT) and Dereverb (3D waveform) in real ONNX Runtime."""
    sr = 48_000
    n_frames = 8_192
    t = np.arange(n_frames, dtype=np.float64) / sr
    vocal = np.stack(
        [0.5 * np.sin(2.0 * np.pi * 440.0 * t), 0.4 * np.sin(2.0 * np.pi * 660.0 * t)],
        axis=1,
    ).astype(np.float32)

    # Stage 1: 4D spectrogram ONNX model (1, 2, F, T) -> NumPy STFT/iSTFT outside ONNX graph!
    kara_bytes = _build_scale_onnx_bytes(
        input_dims=[1, 2, 1_025, "time"], scale=0.80, graph_name="karaoke_stft_graph"
    )
    kara_path = tmp_path / "UVR_MDXNET_KARA_2.onnx"
    kara_path.write_bytes(kara_bytes)
    kara_ref = ModelCheckpointRef(
        model_id="uvr-mdxnet-kara-2",
        filename=kara_path.name,
        sha256=hashlib.sha256(kara_bytes).hexdigest(),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
        attribution=UVR_MANDATORY_ATTRIBUTION,
    )

    # Stage 2: 3D waveform ONNX model (1, 2, T) -> real ORT waveform inference!
    derev_bytes = _build_scale_onnx_bytes(
        input_dims=[1, 2, "frames"], scale=0.75, graph_name="dereverb_wave_graph"
    )
    derev_path = tmp_path / "UVR-DeEcho-DeReverb.onnx"
    derev_path.write_bytes(derev_bytes)
    derev_ref = ModelCheckpointRef(
        model_id="uvr-deecho-dereverb",
        filename=derev_path.name,
        sha256=hashlib.sha256(derev_bytes).hexdigest(),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
        attribution=UVR_MANDATORY_ATTRIBUTION,
    )

    pipeline = DryVocalPipeline(
        karaoke_model_path=kara_path,
        dereverb_model_path=derev_path,
        karaoke_checkpoint=kara_ref,
        dereverb_checkpoint=derev_ref,
        verify_sha256=True,
        prefer_gpu=False,
    )
    res = pipeline.process(vocal, sample_rate_hz=sr)

    assert res.stages[0].backend is DryVocalStageBackend.ONNX
    assert res.stages[1].backend is DryVocalStageBackend.ONNX
    assert res.stages[0].attribution == UVR_MANDATORY_ATTRIBUTION
    assert res.stages[1].attribution == UVR_MANDATORY_ATTRIBUTION
    assert "CPUExecutionProvider" in res.stages[0].active_providers
    assert "CPUExecutionProvider" in res.stages[1].active_providers

    np.testing.assert_allclose(res.stage1_lead_vocals, vocal * 0.80, atol=1e-4)
    np.testing.assert_allclose(res.backing_vocals, vocal * 0.20, atol=1e-4)
    np.testing.assert_allclose(res.dry_lead_vocals, vocal * 0.60, atol=1e-4)
    np.testing.assert_allclose(res.reverb_residual, vocal * 0.20, atol=1e-4)

    # Corrupted ONNX file must raise CacheIntegrityError immediately.
    corrupt_onnx = tmp_path / "corrupt_karaoke.onnx"
    corrupt_onnx.write_bytes(b"not a valid onnx protobuf")
    with pytest.raises(CacheIntegrityError, match="corrupted"):
        DryVocalPipeline(karaoke_model_path=corrupt_onnx, prefer_gpu=False)


@pytest.mark.parametrize(
    "blocked_name",
    [
        "htdemucs",
        "htdemucs_ft",
        "htdemucs_6s",
        "ht-demucs",
        "ht_demucs",
        "ht-demucs-ft",
        "HT__DEMUCS",
        "htdemucsv4",
        "madmom_vocal_v1",
        "mad-mom",
        "mad_mom",
        "mad__mom",
        "madmomv2",
        "becruily_mel_roformer_karaoke",
        "becruilyv1",
        "Sucial-Dereverb-v2",
        "sucialv1",
        "DeFormer_lead_split",
        "de-former",
        "de_former",
        "de__former",
        "deformerv1",
    ],
)
def test_track_b_blocks_noncommercial_models_in_dry_vocal_pipeline(
    tmp_path: Path, blocked_name: str
) -> None:
    """Track B strictly rejects HTDemucs, madmom, becruily, Sucial, and DeFormer weights."""
    # Default UVR Track-B checkpoints carry mandatory attribution and pass validation.
    validate_track_b_model(UVR_MDXNET_KARA_2_CHECKPOINT)
    validate_track_b_model(UVR_DEECHO_DEREVERB_CHECKPOINT)
    assert UVR_MDXNET_KARA_2_CHECKPOINT.attribution == UVR_MANDATORY_ATTRIBUTION
    assert UVR_DEECHO_DEREVERB_CHECKPOINT.attribution == UVR_MANDATORY_ATTRIBUTION

    # Permissive model names containing overlapping substrings must not false-positive.
    for allowed_name in (
        "wide_former_mit",
        "mel_band_roformer_karaoke",
        "bs-roformer-v2",
        "sc_former_fp16",
        "de_reverb_roformer",
    ):
        validate_track_b_model(allowed_name)

    # Reject raw model_id string
    with pytest.raises(LicenseComplianceError):
        validate_track_b_model(blocked_name)
    with pytest.raises(LicenseComplianceError):
        DryVocalPipeline(karaoke_model_id=blocked_name)
    with pytest.raises(LicenseComplianceError):
        DryVocalPipeline(dereverb_model_id=blocked_name)

    # Reject even when wrapped in a ModelCheckpointRef falsely marked MIT
    fake_mit_ref = ModelCheckpointRef(
        model_id=blocked_name,
        filename=f"{blocked_name}.onnx",
        sha256=hashlib.sha256(blocked_name.encode("utf-8")).hexdigest(),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    with pytest.raises(LicenseComplianceError):
        DryVocalPipeline(karaoke_checkpoint=fake_mit_ref)

    # Reject by model filename on disk AND by blocked parent directory path components
    bad_path = tmp_path / f"{blocked_name}.onnx"
    bad_path.write_bytes(b"placeholder")
    with pytest.raises(LicenseComplianceError):
        DryVocalPipeline(dereverb_model_path=bad_path)

    parent_blocked_path = tmp_path / blocked_name / "model.onnx"
    parent_blocked_path.parent.mkdir(parents=True, exist_ok=True)
    parent_blocked_path.write_bytes(b"placeholder")
    with pytest.raises(LicenseComplianceError):
        validate_track_b_model_path(parent_blocked_path)
    with pytest.raises(LicenseComplianceError):
        DryVocalPipeline(karaoke_model_path=parent_blocked_path)


def test_dry_vocal_pipeline_blocks_parent_dir_and_requires_checkpoint_for_verify_sha256(
    tmp_path: Path,
) -> None:
    """Blocked parent directory components fail Track B; verify_sha256=True needs checkpoint."""
    with pytest.raises(LicenseComplianceError):
        DryVocalPipeline(karaoke_model_path=Path("/models/htdemucs/model.onnx"))
    with pytest.raises(LicenseComplianceError):
        DryVocalPipeline(dereverb_model_path=Path("/cache/de__former/stage2.onnx"))

    onnx_bytes = _build_scale_onnx_bytes(
        input_dims=[1, 2, "frames"], scale=0.85, graph_name="verify_sha_guard"
    )
    valid_path = tmp_path / "valid_stage.onnx"
    valid_path.write_bytes(onnx_bytes)

    with pytest.raises(ContractValidationError, match="verify_sha256=True requires karaoke"):
        DryVocalPipeline(karaoke_model_path=valid_path, verify_sha256=True, prefer_gpu=False)
    with pytest.raises(ContractValidationError, match="verify_sha256=True requires dereverb"):
        DryVocalPipeline(dereverb_model_path=valid_path, verify_sha256=True, prefer_gpu=False)


def test_uvr_checkpoint_single_source_of_truth_and_model_manager_integration(
    tmp_path: Path,
) -> None:
    """stem_post UVR refs match model_manager catalog identically and verify via ModelManager."""
    catalog_by_id = {entry.model_id: entry.checkpoint for entry in BUILTIN_MODEL_CATALOG}
    assert UVR_MANDATORY_ATTRIBUTION == UVR_MANDATORY_CREDIT
    assert catalog_by_id["uvr-mdxnet-kara-2"] == UVR_MDXNET_KARA_2_CHECKPOINT
    assert catalog_by_id["uvr-deecho-dereverb"] == UVR_DEECHO_DEREVERB_CHECKPOINT

    # Install a real ONNX karaoke checkpoint via ModelManager and verify it in DryVocalPipeline.
    kara_bytes = _build_scale_onnx_bytes(
        input_dims=[1, 2, "frames"], scale=0.80, graph_name="managed_karaoke"
    )
    staging_src = tmp_path / "staging_karaoke.onnx"
    staging_src.write_bytes(kara_bytes)

    managed_ref = ModelCheckpointRef(
        model_id="uvr-mdxnet-kara-2",
        filename="UVR_MDXNET_KARA_2.onnx",
        sha256=hashlib.sha256(kara_bytes).hexdigest(),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
        attribution=UVR_MANDATORY_CREDIT,
    )
    manager = ModelManager(models_dir=tmp_path / "models")
    manager.register_model(
        managed_ref,
        display_name="UVR MDX-Net Karaoke 2 (Test Fixture)",
        family="mdx_net",
        task=ModelTask.KARAOKE_LEAD_BACKING,
        overwrite=True,
    )
    installed = manager.install_from_file("uvr-mdxnet-kara-2", staging_src)
    assert installed.verified is True
    assert installed.required_credit == UVR_MANDATORY_CREDIT

    pipeline = DryVocalPipeline(
        karaoke_model_path=installed.path,
        karaoke_checkpoint=installed.checkpoint,
        verify_sha256=True,
        prefer_gpu=False,
    )
    sr = 48_000
    t = np.arange(4_096, dtype=np.float64) / sr
    vocal = np.stack(
        [0.4 * np.sin(2.0 * np.pi * 440.0 * t), 0.4 * np.sin(2.0 * np.pi * 440.0 * t)], axis=1
    ).astype(np.float32)
    res = pipeline.process(vocal, sample_rate_hz=sr)
    assert res.stages[0].backend is DryVocalStageBackend.ONNX
    assert res.stages[0].attribution == UVR_MANDATORY_CREDIT
    np.testing.assert_allclose(res.stage1_lead_vocals, vocal * 0.80, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. 10-Second Chunked Wiener Soft-Mask + RMS Bleed Gate Tests (>= 25 s)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_interference_ref", [True, False])
def test_chunked_wiener_bleed_gate_25s_seamless_boundaries_and_bleed_suppression(
    with_interference_ref: bool,
) -> None:
    """25 s signal spanning 10 s / 20 s chunk boundaries: kills pause bleed with zero seams."""
    sr = 48_000
    duration_s = 25.0
    n_frames = round(duration_s * sr)  # 1,200,000 frames -> 3 chunks (0..10, 10..20, 20..25 s)
    t = np.arange(n_frames, dtype=np.float64) / sr
    rng = np.random.default_rng(9001)

    # Vocal phrases deliberately bridge right across the 10.0 s and 20.0 s chunk boundaries!
    vocal_env = np.zeros(n_frames, dtype=np.float64)
    active_spans = ((1.0, 4.0), (8.0, 12.0), (18.0, 22.0))
    fade_n = round(0.05 * sr)
    for s0, s1 in active_spans:
        i0, i1 = round(s0 * sr), round(s1 * sr)
        vocal_env[i0:i1] = 1.0
        vocal_env[i0 : i0 + fade_n] = np.linspace(0.0, 1.0, fade_n)
        vocal_env[i1 - fade_n : i1] = np.linspace(1.0, 0.0, fade_n)

    vocal_l = vocal_env * (
        0.38 * np.sin(2.0 * np.pi * 440.0 * t) + 0.16 * np.sin(2.0 * np.pi * 880.0 * t)
    )
    vocal_r = vocal_env * (
        0.38 * np.sin(2.0 * np.pi * 440.0 * t + 0.15) + 0.16 * np.sin(2.0 * np.pi * 880.0 * t)
    )
    clean_vocal = np.stack([vocal_l, vocal_r], axis=1)

    # Faint hi-hat / cymbal ghost bleed (~8-12 kHz shimmer + 8th-note ticks around -40 dBFS)
    hat_carrier = (
        0.008 * np.sin(2.0 * np.pi * 8_500.0 * t)
        + 0.006 * np.sin(2.0 * np.pi * 11_200.0 * t)
        + 0.004 * rng.standard_normal(n_frames)
    )
    hat_gate = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t))
    bleed_l = hat_carrier * hat_gate
    bleed_r = np.roll(bleed_l, 7) * 0.95
    ghost_bleed = np.stack([bleed_l, bleed_r], axis=1)

    noisy_vocal = np.ascontiguousarray(clean_vocal + ghost_bleed, dtype=np.float32)
    interference_ref = (
        np.ascontiguousarray(ghost_bleed * 1.5, dtype=np.float32) if with_interference_ref else None
    )

    cfg = WienerBleedGateConfig(
        chunk_seconds=10.0,
        overlap_seconds=0.25,
        threshold_db=-32.0,
        knee_db=6.0,
        ratio=8.0,
        floor_db=-48.0,
    )
    processed = apply_wiener_bleed_gate(
        noisy_vocal,
        sample_rate_hz=sr,
        interference_audio=interference_ref,
        config=cfg,
    )

    assert processed.dtype == np.float32
    assert processed.shape == noisy_vocal.shape
    assert processed.flags.c_contiguous
    assert np.all(np.isfinite(processed))

    # 1. Pause ghost bleed must be strongly attenuated (>= 20 dB reduction).
    pause_windows = (
        slice(round(4.6 * sr), round(7.4 * sr)),
        slice(round(12.6 * sr), round(17.4 * sr)),
        slice(round(22.6 * sr), round(24.7 * sr)),
    )
    for pw in pause_windows:
        in_pause_rms = _rms(noisy_vocal[pw])
        out_pause_rms = _rms(processed[pw])
        attenuation_db = _db(in_pause_rms, out_pause_rms)
        assert attenuation_db > 20.0

    # 2. Active vocal sections must stay crisp and unattenuated (< 1.5 dB change).
    active_windows = (
        slice(round(1.5 * sr), round(3.5 * sr)),
        slice(round(8.5 * sr), round(11.5 * sr)),
        slice(round(18.5 * sr), round(21.5 * sr)),
    )
    for aw in active_windows:
        in_voc_rms = _rms(clean_vocal[aw])
        out_voc_rms = _rms(processed[aw])
        assert abs(_db(out_voc_rms, in_voc_rms)) < 1.5

    # 3. Zero click or seam discontinuities across the 10.0 s (480,000) and 20.0 s (960,000)
    # chunk boundaries and across the entire Hann crossfade zones.
    interior_ref = processed[round(8.5 * sr) : round(9.5 * sr)]
    interior_max_diff = float(np.max(np.abs(np.diff(interior_ref, axis=0))))

    for boundary_s in (10.0, 20.0):
        b_idx = round(boundary_s * sr)
        # Inspect full crossfade span +/- 0.20 s around each 10 s chunk boundary.
        span = processed[b_idx - round(0.20 * sr) : b_idx + round(0.20 * sr)]
        boundary_max_diff = float(np.max(np.abs(np.diff(span, axis=0))))
        assert boundary_max_diff <= interior_max_diff * 1.15

        # Also verify sample-level second derivative (acceleration) has no impulse click.
        interior_d2 = float(np.max(np.abs(np.diff(interior_ref, n=2, axis=0))))
        boundary_d2 = float(np.max(np.abs(np.diff(span, n=2, axis=0))))
        assert boundary_d2 <= interior_d2 * 1.25


def test_chunked_wiener_bleed_gate_edge_lengths_mono_and_validation() -> None:
    sr = 48_000
    cfg = WienerBleedGateConfig(chunk_seconds=1.0, overlap_seconds=0.10, gate_enabled=True)

    # Edge case: final chunk has only 17 samples (< half_fade = 2,400 samples).
    n_edge = sr + 17
    t = np.arange(n_edge, dtype=np.float64) / sr
    mono_edge = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    out_edge = apply_wiener_bleed_gate(mono_edge, sample_rate_hz=sr, config=cfg)
    assert out_edge.ndim == 1
    assert out_edge.shape == (n_edge,)
    assert np.all(np.isfinite(out_edge))

    # Short single-chunk path with gate disabled (Wiener-only).
    short = np.stack([mono_edge[:4_096], mono_edge[:4_096]], axis=1)
    out_no_gate = apply_wiener_bleed_gate(
        short,
        sample_rate_hz=sr,
        config=WienerBleedGateConfig(chunk_seconds=10.0, gate_enabled=False),
    )
    assert out_no_gate.shape == short.shape
    assert np.all(np.isfinite(out_no_gate))

    # Config validation errors.
    with pytest.raises(ContractValidationError, match="overlap_seconds"):
        WienerBleedGateConfig(chunk_seconds=2.0, overlap_seconds=1.0)
    with pytest.raises(ContractValidationError, match="wiener_floor"):
        WienerBleedGateConfig(wiener_floor=1.5)
    with pytest.raises(ContractValidationError, match="ratio"):
        WienerBleedGateConfig(ratio=0.5)
    with pytest.raises(AudioProcessingError, match="interference_audio shape"):
        apply_wiener_bleed_gate(short, sample_rate_hz=sr, interference_audio=mono_edge[:4_096])


def test_extract_dry_lead_vocal_supports_static_4d_mdx_net_karaoke_and_dereverb_onnx(
    tmp_path: Path,
) -> None:
    """Static 4D MDX-Net (1, 4, 2048, 256) Karaoke & Dereverb ONNX checkpoints run cleanly."""
    kara_path = tmp_path / "UVR_MDXNET_KARA_2.onnx"
    derev_path = tmp_path / "Reverb_HQ_By_FoxJoy.onnx"
    kara_path.write_bytes(
        _build_scale_onnx_bytes(
            input_dims=[1, 4, 2048, 256],
            scale=0.5,
            graph_name="static_mdx_kara",
        )
    )
    derev_path.write_bytes(
        _build_scale_onnx_bytes(
            input_dims=[1, 4, 2048, 256],
            scale=0.5,
            graph_name="static_mdx_derev",
        )
    )

    sr = 44_100
    # Longer than one static dim_t=256 segment (~261,120 samples) to exercise OLA chunking!
    n_frames = 300_000
    t = np.arange(n_frames, dtype=np.float64) / float(sr)
    stereo_vox = np.ascontiguousarray(
        np.column_stack(
            [
                (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
                (0.3 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32),
            ]
        ),
        dtype=np.float32,
    )

    res = extract_dry_lead_vocal(
        stereo_vox,
        sample_rate_hz=sr,
        karaoke_model_path=kara_path,
        dereverb_model_path=derev_path,
    )
    assert res.stages[0].backend is DryVocalStageBackend.ONNX
    assert res.stages[1].backend is DryVocalStageBackend.ONNX
    assert res.dry_lead_vocals.shape == stereo_vox.shape
    assert res.backing_vocals.shape == stereo_vox.shape
    assert np.all(np.isfinite(res.dry_lead_vocals))
    # 0.5 (karaoke) * 0.5 (dereverb) == 0.25 of input amplitude in interior
    interior_peak = float(np.max(np.abs(res.dry_lead_vocals[16_384:-16_384, 0])))
    assert interior_peak == pytest.approx(0.4 * 0.25, abs=0.02)

    # Also verify mono vocal input promotes cleanly to 4-ch MDX-Net and restores 1D shape
    mono_vox = (0.4 * np.sin(2.0 * np.pi * 440.0 * t[:44_100])).astype(np.float32)
    res_mono = extract_dry_lead_vocal(
        mono_vox,
        sample_rate_hz=sr,
        karaoke_model_path=kara_path,
        dereverb_model_path=derev_path,
    )
    assert res_mono.dry_lead_vocals.shape == mono_vox.shape
    assert np.all(np.isfinite(res_mono.dry_lead_vocals))
    mono_interior = float(np.max(np.abs(res_mono.dry_lead_vocals[8_192:-8_192])))
    assert mono_interior == pytest.approx(0.4 * 0.25, abs=0.02)
