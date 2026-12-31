"""Headless concurrency, filter-response, smoothing, and atomic-swap tests for the RT mixer."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from mashup_studio import _rt_audio
from mashup_studio.contracts import (
    DEFAULT_ISOLATOR_HIGH_CROSSOVER_HZ,
    DEFAULT_ISOLATOR_LOW_CROSSOVER_HZ,
    DEFAULT_VOCAL_HPF_HZ,
    AudioProcessingError,
    CacheIntegrityError,
    ContractValidationError,
    IsolatorSettings,
    PitchShiftSpec,
    StemClip,
    StemKind,
    StretchQualityMode,
    WarpAnchor,
)
from mashup_studio.mixer import (
    LivePreviewStream,
    MashupMixer,
    list_audio_devices,
    open_stem_memmap,
    write_stem_memmap,
)
from mashup_studio.stretch import build_constant_tempo_time_map

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mashup_studio.mixer import _ManagedLane


def _make_sine_stereo(
    freq_hz: float,
    frames: int,
    sample_rate_hz: int,
    *,
    amplitude: float = 0.5,
    right_phase_rad: float = 0.0,
) -> NDArray[np.float32]:
    t = np.arange(frames, dtype=np.float64) / float(sample_rate_hz)
    left = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    right = amplitude * np.sin(2.0 * np.pi * freq_hz * t + right_phase_rad)
    return np.ascontiguousarray(np.column_stack((left, right)), dtype=np.float32)


def _rms_db(signal: NDArray[np.float32]) -> float:
    rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
    if rms <= 1e-12:
        return -240.0
    return 20.0 * math.log10(rms)


def _tone_magnitude_db(
    signal: NDArray[np.float32],
    sample_rate_hz: int,
    freq_hz: float,
) -> float:
    """Measure exact coherent amplitude (dBFS) of a single tone via matched complex demod."""
    x = signal.astype(np.float64)
    n = len(x)
    t = np.arange(n, dtype=np.float64) / float(sample_rate_hz)
    window = np.hanning(n)
    coh = np.sum(x * window * np.exp(-2j * np.pi * freq_hz * t))
    # Peak amplitude of a pure sine A*sin(w*t) recovers as 2 * |coh| / sum(window)
    amp = float(2.0 * np.abs(coh) / np.sum(window))
    if amp <= 1e-12:
        return -240.0
    return 20.0 * math.log10(amp)


def _estimate_peak_freq_hz(
    signal: NDArray[np.float32],
    sample_rate_hz: int,
    expected_hz: float,
) -> float:
    x = signal.astype(np.float64)
    window = np.hanning(len(x))
    nfft = 1 << math.ceil(math.log2(max(256, len(x) * 8)))
    spec = np.abs(np.fft.rfft(x * window, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sample_rate_hz)
    mask = (freqs >= expected_hz * 0.75) & (freqs <= expected_hz * 1.25)
    idxs = np.nonzero(mask)[0]
    assert len(idxs) > 0
    peak = int(idxs[int(np.argmax(spec[idxs]))])
    if 0 < peak < len(spec) - 1:
        y0 = math.log(float(spec[peak - 1]) + 1e-30)
        y1 = math.log(float(spec[peak]) + 1e-30)
        y2 = math.log(float(spec[peak + 1]) + 1e-30)
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
    else:
        delta = 0.0
    return float((peak + delta) * sample_rate_hz / nfft)


def _render_sine_response_db(
    *,
    sample_rate_hz: int,
    freq_hz: float,
    stem_kind: StemKind = StemKind.OTHER,
    isolator: IsolatorSettings | None = None,
    auto_vocal_hpf: bool = True,
    mono_club_check: bool = False,
    right_phase_rad: float = 0.0,
) -> tuple[float, NDArray[np.float32]]:
    """Render a steady-state sine through a single MashupMixer lane and measure gain in dB."""
    total_frames = sample_rate_hz  # 1.0 s for tight low-frequency steady-state settling
    tone = _make_sine_stereo(
        freq_hz,
        total_frames,
        sample_rate_hz,
        amplitude=0.5,
        right_phase_rad=right_phase_rad,
    )
    in_db = _rms_db(tone[total_frames // 2 :])

    with MashupMixer(
        sample_rate_hz=sample_rate_hz,
        ring_buffer_frames=4_096,
        smoothing_ms=7.5,
    ) as mixer:
        mixer.add_lane(
            "probe",
            tone,
            stem_kind=stem_kind,
            isolator=isolator,
            auto_vocal_hpf=auto_vocal_hpf,
        )
        mixer.set_mono_club_check(mono_club_check)
        mixer.play()

        chunks: list[NDArray[np.float32]] = []
        rendered = 0
        while rendered < total_frames:
            mixer.step_feeder(max_chunks_per_lane=8)
            block = min(512, total_frames - rendered)
            chunks.append(mixer.render_block(block))
            rendered += block

    out = np.concatenate(chunks, axis=0)
    assert out.shape == (total_frames, 2)
    assert np.all(np.isfinite(out))
    out_steady = out[total_frames // 2 :]
    return _rms_db(out_steady) - in_db, out_steady


# ---------------------------------------------------------------------------
# 1. Build Metadata, 64-Byte Cache-Line Alignment, Lock-Free Atomics & FTZ/DAZ
# ---------------------------------------------------------------------------


def test_extension_metadata_alignment_and_portaudio_enumeration() -> None:
    assert _rt_audio.CXX_STANDARD >= 201703
    assert _rt_audio.BUILD_OPTIMIZED is True
    assert _rt_audio.OPTIMIZATION_FLAG in ("-O3", "/O2")
    assert _rt_audio.CACHE_LINE_SIZE == 64
    assert _rt_audio.PORTAUDIO_VERSION > 0
    assert len(_rt_audio.PORTAUDIO_VERSION_TEXT) > 0

    ring = _rt_audio.SpscRingBuffer(4_096)
    layout = ring.layout_info()
    assert layout["alignment"] >= 64
    assert layout["write_index_offset"] % 64 == 0
    assert layout["read_index_offset"] % 64 == 0
    assert layout["capacity_offset"] % 64 == 0
    assert abs(layout["read_index_offset"] - layout["write_index_offset"]) >= 64
    assert abs(layout["read_index_addr"] - layout["write_index_addr"]) >= 64
    assert layout["lock_free"] is True

    engine = _rt_audio.RealtimeMixerEngine(sample_rate_hz=48_000, ring_buffer_frames=4_096)
    eng_layout = engine.ring_layout_info()
    assert eng_layout["alignment"] >= 64
    assert eng_layout["lane_alignment"] >= 64
    assert abs(eng_layout["read_index_offset"] - eng_layout["write_index_offset"]) >= 64
    assert eng_layout["lock_free"] is True

    # PortAudio enumeration must succeed cleanly even on headless hosts with zero audio cards.
    apis = _rt_audio.list_host_apis()
    devices = list_audio_devices()
    assert isinstance(apis, list)
    assert isinstance(devices, tuple)


def test_hardware_ftz_daz_denormal_flushing_and_filter_tail() -> None:
    ftz_out, daz_out, flags_active, restored = _rt_audio.probe_denormal_flush(1e-40)
    assert flags_active is True
    assert restored is True
    assert ftz_out == 0.0
    assert daz_out == 0.0

    # Feed a short impulse followed by silence through HPF + LR4 isolator + pocket carve
    # and assert FTZ/DAZ stays active and produces zero float32 subnormal samples.
    sr = 48_000
    impulse = np.zeros((sr, 2), dtype=np.float32)
    impulse[0, :] = 1.0

    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("vocal", impulse, stem_kind=StemKind.VOCALS)
        mixer.play()
        min_normal_f32 = float(np.finfo(np.float32).tiny)
        for _ in range(sr // 512):
            mixer.step_feeder(max_chunks_per_lane=8)
            block = mixer.render_block(512)
            assert np.all(np.isfinite(block))
            abs_vals = np.abs(block)
            subnormals = (abs_vals > 0.0) & (abs_vals < min_normal_f32)
            assert not np.any(subnormals), "Callback emitted subnormal float32 samples."

        assert mixer.stats.ftz_daz_active is True
        assert mixer.stats.callback_count >= sr // 512


# ---------------------------------------------------------------------------
# 2. Standalone SPSC Ring Buffer Boundary & Headless Multi-Thread Concurrency
# ---------------------------------------------------------------------------


def test_spsc_ring_buffer_boundaries_and_validation() -> None:
    with pytest.raises(ValueError, match="power of two"):
        _rt_audio.SpscRingBuffer(1000)
    with pytest.raises(ValueError, match="power of two"):
        _rt_audio.SpscRingBuffer(32)

    ring = _rt_audio.SpscRingBuffer(128)
    assert ring.capacity == 128
    assert ring.available_read == 0
    assert ring.available_write == 128
    assert ring.pop(32).shape == (0, 2)

    # Pushing more than capacity clamps cleanly without overflow or corruption.
    oversized = np.arange(400, dtype=np.float32).reshape(200, 2)
    pushed = ring.push(oversized)
    assert pushed == 128
    assert ring.available_read == 128
    assert ring.available_write == 0

    first_half = ring.pop(50)
    assert first_half.shape == (50, 2)
    assert np.array_equal(first_half, oversized[:50])

    # Push across circular wraparound boundary.
    tail = np.arange(1000, 1100, dtype=np.float32).reshape(50, 2)
    assert ring.push(tail) == 50
    rest = ring.pop(128)
    assert rest.shape == (128, 2)
    assert np.array_equal(rest[:78], oversized[50:128])
    assert np.array_equal(rest[78:], tail)
    assert ring.available_read == 0


def test_spsc_ring_buffer_concurrent_producer_consumer_bit_exact() -> None:
    """Hammer 64-byte aligned acquire/release SPSC ring across two OS threads."""
    ring = _rt_audio.SpscRingBuffer(2_048)
    total_frames = 300_000
    chunk_sizes = (17, 63, 127, 257, 509, 1021)

    errors: list[BaseException] = []
    consumed_count = 0

    def producer() -> None:
        try:
            idx = 0
            step = 0
            while idx < total_frames:
                size = min(chunk_sizes[step % len(chunk_sizes)], total_frames - idx)
                seq = np.arange(idx, idx + size, dtype=np.float32)
                buf = np.ascontiguousarray(np.column_stack((seq, -seq)), dtype=np.float32)
                off = 0
                while off < size:
                    w = ring.push(buf[off:])
                    if w == 0:
                        time.sleep(0.0001)
                    else:
                        off += w
                idx += size
                step += 1
        except BaseException as err:  # pragma: no cover
            errors.append(err)

    def consumer() -> None:
        nonlocal consumed_count
        try:
            expected = 0
            step = 0
            while expected < total_frames:
                want = min(chunk_sizes[(step + 2) % len(chunk_sizes)], total_frames - expected)
                got = ring.pop(want)
                n = int(got.shape[0])
                if n == 0:
                    time.sleep(0.0001)
                    continue
                exp_seq = np.arange(expected, expected + n, dtype=np.float32)
                assert np.array_equal(got[:, 0], exp_seq), f"FIFO L mismatch at {expected}"
                assert np.array_equal(got[:, 1], -exp_seq), f"FIFO R mismatch at {expected}"
                expected += n
                step += 1
            consumed_count = expected
        except BaseException as err:  # pragma: no cover
            errors.append(err)

    t_prod = threading.Thread(target=producer)
    t_cons = threading.Thread(target=consumer)
    t_prod.start()
    t_cons.start()
    t_prod.join(timeout=15.0)
    t_cons.join(timeout=15.0)

    assert not t_prod.is_alive()
    assert not t_cons.is_alive()
    assert not errors, f"Concurrency error: {errors}"
    assert consumed_count == total_frames
    assert ring.available_read == 0


# ---------------------------------------------------------------------------
# 3. Zero-GIL / Zero-Python-Alloc Callback Proof & Multi-Thread Stress Test
# ---------------------------------------------------------------------------


def test_callback_executes_with_zero_gil_and_zero_python_allocations() -> None:
    """Prove pa_stream_callback runs on a native C++ thread while Python holds the GIL."""
    engine = _rt_audio.RealtimeMixerEngine(
        sample_rate_hz=48_000,
        ring_buffer_frames=4_096,
        smoothing_ms=7.5,
    )
    engine.configure_lane(
        0,
        active=True,
        hpf_enabled=True,
        hpf_hz=100.0,
        low_gain_db=2.0,
        mid_gain_db=-1.0,
        high_gain_db=1.5,
    )
    engine.set_playing(True)

    # Start pure C++ thread calling pa_stream_callback continuously without touching Python.
    engine.start_headless_stream(frames_per_buffer=256, realtime_pacing=False, capture_output=False)
    prev_interval = sys.getswitchinterval()
    try:
        # Hold the GIL tightly in pure Python for ~60 ms while monitoring tracemalloc.
        sys.setswitchinterval(10.0)
        start_cb = engine.telemetry()["callback_count"]
        tracemalloc.start()
        snap_before = tracemalloc.take_snapshot()

        deadline = time.perf_counter() + 0.06
        acc = 0
        while time.perf_counter() < deadline:
            acc += 1  # Pure Python bytecode executing while holding the GIL

        snap_after = tracemalloc.take_snapshot()
        tracemalloc.stop()
        end_cb = engine.telemetry()["callback_count"]
        assert acc > 0
        # Hundreds/thousands of native callbacks must complete while Python held the GIL!
        assert end_cb - start_cb >= 100, (
            f"Expected >=100 callbacks while Python held GIL, got {end_cb - start_cb}."
        )
        # Zero Python heap allocations caused by the C++ audio thread.
        diff = snap_after.compare_to(snap_before, "lineno")
        added_bytes = sum(stat.size_diff for stat in diff if stat.size_diff > 0)
        assert added_bytes < 4_096, f"Unexpected Python allocations during RT loop: {added_bytes} B"
        assert engine.telemetry()["ftz_daz_active"] is True
    finally:
        sys.setswitchinterval(prev_interval)
        engine.stop_headless_stream()


def test_headless_concurrency_feeder_callback_and_control_storm(tmp_path: Path) -> None:
    """Run memmap feeder, native C++ callback thread, and concurrent DSP/stretch updates."""
    sr = 48_000
    vox_path = write_stem_memmap(
        tmp_path / "vox.f32", _make_sine_stereo(550.0, sr * 2, sr, amplitude=0.25)
    )
    inst_path = write_stem_memmap(
        tmp_path / "inst.f32", _make_sine_stereo(316.0, sr * 2, sr, amplitude=0.35)
    )

    errors: list[BaseException] = []
    with MashupMixer(
        sample_rate_hz=sr,
        ring_buffer_frames=4_096,
        smoothing_ms=7.5,
        cache_dir=tmp_path / "stretch_cache",
    ) as mixer:
        mixer.add_lane("vox", vox_path, stem_kind=StemKind.LEAD_VOCALS)
        mixer.add_lane(
            "inst",
            inst_path,
            stem_kind=StemKind.OTHER,
            isolator=IsolatorSettings(vocal_pocket_carve_db=-6.0),
        )
        mixer.play()
        mixer.start_feeder()
        mixer.start_headless_stream(
            frames_per_buffer=256, realtime_pacing=True, capture_output=True
        )

        def control_storm() -> None:
            try:
                for i in range(80):
                    mixer.update_lane_dsp(
                        "inst",
                        gain_db=-6.0 if (i % 2) else 0.0,
                        isolator=IsolatorSettings(
                            low_kill=(i % 5 == 0),
                            mid_kill=(i % 7 == 0),
                            high_kill=(i % 11 == 0),
                            vocal_pocket_carve_db=-6.0,
                        ),
                    )
                    mixer.set_mono_club_check(i % 3 == 0)
                    mixer.update_lane_dsp("vox", muted=(i % 4 == 0))
                    if i == 25:
                        mixer.update_lane_stretch(
                            "inst",
                            pitch_shift=PitchShiftSpec(semitone_interval=1),
                            trigger_offline_render=True,
                        )
                    time.sleep(0.003)
            except BaseException as err:  # pragma: no cover
                errors.append(err)

        storm_thread = threading.Thread(target=control_storm)
        storm_thread.start()
        storm_thread.join(timeout=15.0)
        assert not storm_thread.is_alive()

        # Allow a few more callbacks after storm to finish capture & RCU reclamation
        time.sleep(0.05)
        captured = mixer.read_headless_capture(65_536)
        mixer.stop_headless_stream()
        mixer.stop_feeder()

        assert not errors, f"Control storm raised errors: {errors}"
        stats = mixer.stats
        assert stats.callback_count >= 20
        assert stats.snapshot_swap_count >= 80
        assert stats.reclaimed_count > 0
        assert stats.ftz_daz_active is True
        assert captured.shape[0] > 0
        assert np.all(np.isfinite(captured))


# ---------------------------------------------------------------------------
# 4. 5-10 ms Per-Sample Gain Smoothing (Click-Free Transitions)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
@pytest.mark.parametrize("smoothing_ms", [5.0, 7.5, 10.0])
def test_per_sample_gain_smoothing_ramp_duration_and_click_freedom(
    sample_rate_hz: int,
    smoothing_ms: float,
) -> None:
    """Gain, mute, and transport changes must ramp linearly over exact 5-10 ms without clicks."""
    # Match C++ std::llround (round half away from zero)
    expected_samples = math.floor(smoothing_ms * sample_rate_hz / 1000.0 + 0.5)
    dc = np.ones((sample_rate_hz * 2, 2), dtype=np.float32)

    with MashupMixer(
        sample_rate_hz=sample_rate_hz,
        ring_buffer_frames=4_096,
        smoothing_ms=smoothing_ms,
    ) as mixer:
        assert mixer.smooth_samples == expected_samples
        mixer.add_lane("dc", dc, stem_kind=StemKind.OTHER)
        mixer.play()

        # Warm up LR4 all-pass crossover DC step transient (~60 ms)
        for _ in range(6):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        # Steady block at unity (1.0)
        mixer.step_feeder(max_chunks_per_lane=8)
        steady = mixer.render_block(512)
        assert np.allclose(steady, 1.0, atol=1e-4)

        # Mute -> ramp 1.0 -> 0.0 over exact expected_samples
        mixer.update_lane_dsp("dc", muted=True)
        mixer.step_feeder(max_chunks_per_lane=8)
        fade_out = mixer.render_block(expected_samples + 128)[:, 0]

        max_step = float(np.max(np.abs(np.diff(fade_out))))
        expected_step = 1.0 / expected_samples
        assert max_step <= expected_step * 1.05, (
            f"Click detected on mute ramp: max step {max_step:.6f} > {expected_step:.6f}."
        )
        # Strictly monotonically non-increasing across the ramp and exact 0.0 afterward
        assert np.all(np.diff(fade_out[:expected_samples]) <= 1e-6)
        assert float(fade_out[expected_samples // 2]) == pytest.approx(0.5, abs=0.02)
        assert np.all(fade_out[expected_samples:] == 0.0)

        # Unmute with -6.0 dB gain (~0.501) -> ramp 0.0 -> target smoothly over expected_samples
        target_lin = 10.0 ** (-6.0 / 20.0)
        mixer.update_lane_dsp("dc", muted=False, gain_db=-6.0)
        mixer.step_feeder(max_chunks_per_lane=8)
        fade_in = mixer.render_block(expected_samples + 128)[:, 0]

        max_step_in = float(np.max(np.abs(np.diff(fade_in))))
        assert max_step_in <= (target_lin / expected_samples) * 1.05
        assert np.all(np.diff(fade_in[:expected_samples]) >= -1e-6)
        assert np.allclose(fade_in[expected_samples:], target_lin, atol=1e-4)

        # Pause -> smooth fade-out tail to exact 0.0, after which playhead halts
        mixer.pause()
        mixer.step_feeder(max_chunks_per_lane=8)
        pause_tail = mixer.render_block(expected_samples + 128)[:, 0]
        assert float(np.max(np.abs(np.diff(pause_tail)))) <= (target_lin / expected_samples) * 1.05
        assert np.all(pause_tail[expected_samples:] == 0.0)

        paused_playhead = mixer.stats.playhead_frame
        silent_after_pause = mixer.render_block(256)
        assert float(np.max(np.abs(silent_after_pause))) == 0.0
        assert mixer.stats.playhead_frame == paused_playhead

        # Resume -> smooth fade-in back to target_lin
        mixer.play()
        mixer.step_feeder(max_chunks_per_lane=8)
        resume_ramp = mixer.render_block(expected_samples + 128)[:, 0]
        assert float(np.max(np.abs(np.diff(resume_ramp)))) <= (target_lin / expected_samples) * 1.05
        assert np.allclose(resume_ramp[expected_samples:], target_lin, atol=1e-4)


def test_hpf_and_isolator_kill_mid_stream_toggles_are_click_free() -> None:
    """Toggling 100 Hz HPF and 3-band full-kill mid-playback must ramp smoothly without clicks."""
    sr = 48_000
    bass = _make_sine_stereo(50.0, sr * 2, sr, amplitude=0.6)
    # Max natural sample-to-sample derivative of 50 Hz sine at 48 kHz: 0.6 * 2*pi*50/48000 = 0.00393
    natural_max_diff = 0.6 * 2.0 * math.pi * 50.0 / sr

    with MashupMixer(sample_rate_hz=sr, smoothing_ms=7.5) as mixer:
        n_smooth = mixer.smooth_samples
        mixer.add_lane("bass", bass, stem_kind=StemKind.BASS)
        mixer.play()

        # Settle steady 50 Hz wave
        for _ in range(8):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        # Toggle low_kill ON mid-stream -> must ramp smoothly over 7.5 ms
        mixer.update_lane_dsp("bass", isolator=IsolatorSettings(low_kill=True))
        mixer.step_feeder(max_chunks_per_lane=8)
        kill_trans = mixer.render_block(n_smooth + 1_024)[:, 0]
        max_step_kill = float(np.max(np.abs(np.diff(kill_trans))))
        assert max_step_kill < natural_max_diff + (0.6 / n_smooth) * 1.5
        # After ramp completes, 50 Hz bass is deeply killed (<-40 dB)
        assert _rms_db(kill_trans[n_smooth + 256 :]) < -45.0

        # Restore low_kill OFF, then toggle 100 Hz HPF ON mid-stream -> smooth ramp, no click
        mixer.update_lane_dsp("bass", isolator=IsolatorSettings(low_kill=False))
        for _ in range(8):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        mixer.update_lane_dsp(
            "bass", isolator=IsolatorSettings(high_pass_enabled=True, high_pass_hz=100.0)
        )
        mixer.step_feeder(max_chunks_per_lane=8)
        hpf_trans = mixer.render_block(n_smooth + 1_024)[:, 0]
        max_step_hpf = float(np.max(np.abs(np.diff(hpf_trans))))
        assert max_step_hpf < natural_max_diff + (0.6 / n_smooth) * 1.5
        # After ramp completes, 50 Hz is attenuated >21 dB relative to 0.6/sqrt(2) (~-7.4 dBFS)
        assert _rms_db(hpf_trans[n_smooth + 256 :]) < -28.0


# ---------------------------------------------------------------------------
# 5. C++ Biquad Per-Lane DSP Filter Responses & Master Mono Club Check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
def test_automatic_100hz_vocal_high_pass_filter_response(sample_rate_hz: int) -> None:
    """Vocal stems auto-engage 100 Hz HPF (24 dB/oct); non-vocal stems default to off."""
    dummy = np.zeros((2_048, 2), dtype=np.float32)
    with MashupMixer(sample_rate_hz=sample_rate_hz) as mixer:
        for vocal_kind in (StemKind.VOCALS, StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS):
            mixer.add_lane(vocal_kind.value, dummy, stem_kind=vocal_kind)
            st = mixer.lane_state(vocal_kind.value)
            assert st.high_pass_enabled is True
            assert st.high_pass_hz == pytest.approx(DEFAULT_VOCAL_HPF_HZ)

        for inst_kind in (StemKind.DRUMS, StemKind.BASS, StemKind.OTHER):
            mixer.add_lane(inst_kind.value, dummy, stem_kind=inst_kind)
            assert mixer.lane_state(inst_kind.value).high_pass_enabled is False

        # StemClip vocal lane also auto-enables 100 Hz HPF unless auto_vocal_hpf=False
        clip = StemClip(
            clip_id="vox_clip",
            track_id="trk1",
            stem_kind=StemKind.VOCALS,
            source_out_frame=2_048,
        )
        mixer.add_clip(clip, dummy)
        assert mixer.lane_state("vox_clip").high_pass_enabled is True

        mixer.add_lane("vox_raw", dummy, stem_kind=StemKind.VOCALS, auto_vocal_hpf=False)
        assert mixer.lane_state("vox_raw").high_pass_enabled is False

    # Quantitative frequency response of automatic 100 Hz vocal HPF
    gain_30, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=30.0, stem_kind=StemKind.VOCALS
    )
    gain_50, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=50.0, stem_kind=StemKind.VOCALS
    )
    gain_100, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=100.0, stem_kind=StemKind.VOCALS
    )
    gain_400, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=400.0, stem_kind=StemKind.VOCALS
    )
    gain_4k, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=4_000.0, stem_kind=StemKind.VOCALS
    )

    assert gain_30 < -35.0, f"30 Hz rumble not attenuated enough: {gain_30:.2f} dB"
    assert gain_50 < -21.0, f"50 Hz rumble not attenuated enough: {gain_50:.2f} dB"
    assert -3.6 <= gain_100 <= -2.4, f"100 Hz cutoff should be ~-3 dB, got {gain_100:.2f} dB"
    assert abs(gain_400) < 0.25, f"400 Hz vocal passband deviated: {gain_400:.2f} dB"
    assert abs(gain_4k) < 0.1, f"4 kHz vocal passband deviated: {gain_4k:.2f} dB"


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
def test_three_band_full_kill_dj_isolator_frequency_response(sample_rate_hz: int) -> None:
    """LR4 3-band isolator (246 Hz / 2.5 kHz) must be 0 dB flat at unity & full-kill per band."""
    # 1. All bands at 0 dB unity -> exact phase-aligned 0.00 dB flat response!
    for freq in (40.0, 100.0, DEFAULT_ISOLATOR_LOW_CROSSOVER_HZ, 800.0, 2_500.0, 6_000.0, 12_000.0):
        gain_db, _ = _render_sine_response_db(
            sample_rate_hz=sample_rate_hz,
            freq_hz=freq,
            isolator=IsolatorSettings(),
        )
        assert abs(gain_db) < 0.05, (
            f"Unity LR4 isolator not flat at {freq} Hz ({sample_rate_hz} Hz): {gain_db:+.4f} dB"
        )

    # 2. Low Full-Kill (cutoff 246 Hz)
    low_kill_iso = IsolatorSettings(low_kill=True)
    lk_50, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=50.0, isolator=low_kill_iso
    )
    lk_xover, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz,
        freq_hz=DEFAULT_ISOLATOR_LOW_CROSSOVER_HZ,
        isolator=low_kill_iso,
    )
    lk_1k, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=1_000.0, isolator=low_kill_iso
    )
    assert lk_50 < -45.0, f"Low-kill 50 Hz expected <-45 dB, got {lk_50:.2f} dB"
    assert -6.6 <= lk_xover <= -5.4, f"Low-kill 246 Hz expected ~-6 dB, got {lk_xover:.2f} dB"
    assert abs(lk_1k) < 0.2, f"Low-kill leaked into 1 kHz: {lk_1k:.2f} dB"

    # 3. Mid Full-Kill (246 Hz - 2.5 kHz)
    mid_kill_iso = IsolatorSettings(mid_kill=True)
    mk_50, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=50.0, isolator=mid_kill_iso
    )
    mk_800, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=800.0, isolator=mid_kill_iso
    )
    mk_10k, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=10_000.0, isolator=mid_kill_iso
    )
    assert abs(mk_50) < 0.2, f"Mid-kill altered 50 Hz: {mk_50:.2f} dB"
    assert mk_800 < -28.0, f"Mid-kill 800 Hz expected <-28 dB, got {mk_800:.2f} dB"
    assert abs(mk_10k) < 0.3, f"Mid-kill altered 10 kHz: {mk_10k:.2f} dB"

    # 4. High Full-Kill (cutoff 2.5 kHz)
    high_kill_iso = IsolatorSettings(high_kill=True)
    hk_800, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=800.0, isolator=high_kill_iso
    )
    hk_xover, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz,
        freq_hz=DEFAULT_ISOLATOR_HIGH_CROSSOVER_HZ,
        isolator=high_kill_iso,
    )
    hk_10k, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=10_000.0, isolator=high_kill_iso
    )
    assert abs(hk_800) < 0.25, f"High-kill leaked into 800 Hz: {hk_800:.2f} dB"
    assert -6.6 <= hk_xover <= -5.4, f"High-kill 2.5 kHz expected ~-6 dB, got {hk_xover:.2f} dB"
    assert hk_10k < -40.0, f"High-kill 10 kHz expected <-40 dB, got {hk_10k:.2f} dB"

    # 5. All three killed -> exact digital zero
    all_kill_iso = IsolatorSettings(low_kill=True, mid_kill=True, high_kill=True)
    _, out_zero = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz, freq_hz=1_000.0, isolator=all_kill_iso
    )
    assert float(np.max(np.abs(out_zero))) == 0.0

    # 6. Individual band boost/cut accuracy (+6 dB Low, -6 dB Mid, +6 dB High)
    g_60, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz,
        freq_hz=60.0,
        isolator=IsolatorSettings(low_gain_db=6.0),
    )
    g_800, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz,
        freq_hz=800.0,
        isolator=IsolatorSettings(mid_gain_db=-6.0),
    )
    g_10k, _ = _render_sine_response_db(
        sample_rate_hz=sample_rate_hz,
        freq_hz=10_000.0,
        isolator=IsolatorSettings(high_gain_db=6.0),
    )
    assert g_60 == pytest.approx(6.0, abs=0.25)
    assert g_800 == pytest.approx(-6.0, abs=0.25)
    assert g_10k == pytest.approx(6.0, abs=0.25)


@pytest.mark.parametrize("sample_rate_hz", [44_100, 48_000])
def test_vocal_pocket_carve_eq_keyed_to_vocal_presence(sample_rate_hz: int) -> None:
    """Instrumental 250-400 Hz & 1-3 kHz bands carve dynamically ONLY when vocals sing."""
    # Timeline layout (3.0 s total):
    #   [0.0, 1.0 s): vocal silent -> instrumental completely flat (0 dB)
    #   [1.0, 2.0 s): vocal singing at 650 Hz (outside probe freqs) -> -6 dB pocket carve active
    #   [2.0, 3.0 s): vocal silent again -> dynamic release back to 0 dB flat
    sec = sample_rate_hz
    total = 3 * sec
    t = np.arange(total, dtype=np.float64) / float(sample_rate_hz)

    vocal = np.zeros((total, 2), dtype=np.float32)
    vocal_wave = (0.30 * np.sin(2.0 * np.pi * 650.0 * t[sec : 2 * sec])).astype(np.float32)
    vocal[sec : 2 * sec, 0] = vocal_wave
    vocal[sec : 2 * sec, 1] = vocal_wave

    probe_freqs = (60.0, 316.0, 1_732.0, 10_000.0)
    inst_mono = np.zeros(total, dtype=np.float64)
    for f in probe_freqs:
        inst_mono += 0.15 * np.sin(2.0 * np.pi * f * t)
    inst = np.ascontiguousarray(np.column_stack((inst_mono, inst_mono)), dtype=np.float32)
    ref_db = 20.0 * math.log10(0.15)

    with MashupMixer(sample_rate_hz=sample_rate_hz, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("vox", vocal, stem_kind=StemKind.LEAD_VOCALS)
        mixer.add_lane(
            "inst",
            inst,
            stem_kind=StemKind.OTHER,
            isolator=IsolatorSettings(vocal_pocket_carve_db=-6.0),
        )
        mixer.play()

        chunks: list[NDArray[np.float32]] = []
        presences_phase_a: list[float] = []
        presences_phase_b: list[float] = []
        presences_phase_c: list[float] = []

        rendered = 0
        while rendered < total:
            mixer.step_feeder(max_chunks_per_lane=8)
            block = min(512, total - rendered)
            chunks.append(mixer.render_block(block))
            rendered += block
            vp = mixer.stats.vocal_presence
            if sec // 2 <= rendered < sec:
                presences_phase_a.append(vp)
            elif sec + sec // 2 <= rendered < 2 * sec:
                presences_phase_b.append(vp)
            elif 2 * sec + sec // 2 <= rendered < 3 * sec:
                presences_phase_c.append(vp)

    out_l = np.concatenate(chunks, axis=0)[:, 0]

    # Phase A: Vocal silent -> presence == 0, all 4 instrumental tones flat (0 dB)
    assert max(presences_phase_a) < 1e-4
    seg_a = out_l[sec // 2 : sec]
    for f in probe_freqs:
        delta = _tone_magnitude_db(seg_a, sample_rate_hz, f) - ref_db
        assert abs(delta) < 0.15, f"Phase A (silent vocal) deviated at {f} Hz: {delta:+.2f} dB"

    # Phase B: Vocal active -> presence ~1.0, 316 Hz & 1732 Hz carved ~-6 dB; 60 Hz & 10 kHz flat
    assert min(presences_phase_b) > 0.95
    seg_b = out_l[sec + sec // 2 : 2 * sec]
    d_60 = _tone_magnitude_db(seg_b, sample_rate_hz, 60.0) - ref_db
    d_316 = _tone_magnitude_db(seg_b, sample_rate_hz, 316.0) - ref_db
    d_1732 = _tone_magnitude_db(seg_b, sample_rate_hz, 1_732.0) - ref_db
    d_10k = _tone_magnitude_db(seg_b, sample_rate_hz, 10_000.0) - ref_db

    assert abs(d_60) < 0.6, f"Pocket carve should leave 60 Hz bass intact, got {d_60:+.2f} dB"
    assert d_316 == pytest.approx(-6.0, abs=0.75), f"316 Hz pocket carve: {d_316:+.2f} dB"
    assert d_1732 == pytest.approx(-6.0, abs=0.75), f"1732 Hz pocket carve: {d_1732:+.2f} dB"
    assert abs(d_10k) < 0.6, f"Pocket carve should leave 10 kHz air intact, got {d_10k:+.2f} dB"

    # Phase C: Vocal stopped -> presence decays back near 0 and instrumental recovers to 0 dB
    assert presences_phase_c[-1] < 0.02
    seg_c = out_l[2 * sec + sec // 2 : 3 * sec]
    for f in probe_freqs:
        delta = _tone_magnitude_db(seg_c, sample_rate_hz, f) - ref_db
        assert abs(delta) < 0.25, f"Phase C (released) failed to recover at {f} Hz: {delta:+.2f} dB"


def test_master_mono_club_check_phase_summing_and_smooth_toggle() -> None:
    """Mono Club Check sums (L+R)/2: preserves in-phase, cancels anti-phase, blends smoothly."""
    sr = 48_000
    # 1. In-phase stereo -> 0 dB unchanged
    gain_in_phase, out_in = _render_sine_response_db(
        sample_rate_hz=sr, freq_hz=440.0, mono_club_check=True, right_phase_rad=0.0
    )
    assert abs(gain_in_phase) < 0.05
    assert np.allclose(out_in[:, 0], out_in[:, 1], atol=1e-6)

    # 2. Anti-phase stereo (L == -R) -> cancels to exact silence when Mono Club Check engaged
    gain_stereo, _ = _render_sine_response_db(
        sample_rate_hz=sr, freq_hz=440.0, mono_club_check=False, right_phase_rad=math.pi
    )
    gain_mono, out_cancel = _render_sine_response_db(
        sample_rate_hz=sr, freq_hz=440.0, mono_club_check=True, right_phase_rad=math.pi
    )
    assert abs(gain_stereo) < 0.05
    assert gain_mono < -110.0
    assert float(np.max(np.abs(out_cancel))) < 1e-5

    # 3. Hard-panned stereo (L = 1.0, R = 0.0) -> smooth ramp to L == R == 0.5 over smoothing_ms
    dc_left = np.zeros((sr, 2), dtype=np.float32)
    dc_left[:, 0] = 1.0
    with MashupMixer(sample_rate_hz=sr, smoothing_ms=7.5) as mixer:
        mixer.add_lane("pan_l", dc_left, stem_kind=StemKind.OTHER)
        mixer.play()
        # Warm up LR4 all-pass crossover DC step transient
        for _ in range(6):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        mixer.step_feeder(max_chunks_per_lane=8)
        pre = mixer.render_block(256)
        assert np.allclose(pre[:, 0], 1.0, atol=1e-4)
        assert np.allclose(pre[:, 1], 0.0, atol=1e-4)

        mixer.set_mono_club_check(True)
        mixer.step_feeder(max_chunks_per_lane=8)
        n_smooth = mixer.smooth_samples
        trans = mixer.render_block(n_smooth + 128)
        # Bounded smooth ramp on both channels
        assert float(np.max(np.abs(np.diff(trans[:, 0])))) <= (0.5 / n_smooth) * 1.05
        assert float(np.max(np.abs(np.diff(trans[:, 1])))) <= (0.5 / n_smooth) * 1.05
        assert np.allclose(trans[n_smooth:, 0], 0.5, atol=1e-4)
        assert np.allclose(trans[n_smooth:, 1], 0.5, atol=1e-4)


# ---------------------------------------------------------------------------
# 6. Dual-Mode Live Preview (presetCheaper) + Async Offline Render Atomic Swap
# ---------------------------------------------------------------------------


def test_live_preview_preset_cheaper_and_atomic_swap_to_offline_master(tmp_path: Path) -> None:
    """Edit warp + pitch -> stream presetCheaper -> background presetDefault -> atomic swap."""
    sr = 48_000
    duration_s = 2
    base_hz = 440.0
    stem = _make_sine_stereo(base_hz, sr * duration_s, sr, amplitude=0.5)
    stem_path = write_stem_memmap(tmp_path / "melody.f32", stem)
    cache_dir = tmp_path / "offline_cache"

    with MashupMixer(
        sample_rate_hz=sr,
        ring_buffer_frames=4_096,
        smoothing_ms=7.5,
        cache_dir=cache_dir,
    ) as mixer:
        mixer.add_lane("melody", stem_path, stem_kind=StemKind.OTHER)
        mixer.play()

        # Render 1024 frames unstretched first
        mixer.step_feeder(max_chunks_per_lane=8)
        _ = mixer.render_block(1_024)

        # Apply 120 -> 128 BPM tempo warp and +2 semitones shift
        time_map = build_constant_tempo_time_map(sr * duration_s, 120.0, 128.0)
        pitch_spec = PitchShiftSpec(semitone_interval=2, formant_preserve=True)

        # First start live preview WITHOUT offline render to verify presetCheaper geometry & audio
        rev_live = mixer.update_lane_stretch(
            "melody",
            time_map=time_map,
            pitch_shift=pitch_spec,
            trigger_offline_render=False,
        )
        st_live = mixer.lane_state("melody")
        assert st_live.stretch_mode is StretchQualityMode.LIVE_PREVIEW
        assert st_live.render_revision == rev_live

        # Verify Signalsmith presetCheaper parameters (100 ms block = 4800, 40 ms interval = 1920)
        preview_info = mixer.lane_preview_info("melody")
        assert preview_info == (4_800, 1_920, True)

        preview_chunks: list[NDArray[np.float32]] = []
        for _ in range(20):
            mixer.step_feeder(max_chunks_per_lane=4)
            preview_chunks.append(mixer.render_block(512))
        preview_audio = np.concatenate(preview_chunks, axis=0)
        assert np.all(np.isfinite(preview_audio))
        assert float(np.max(np.abs(preview_audio))) > 0.1

        # Now trigger async offline master render and wait for atomic swap
        rev_offline = mixer.update_lane_stretch(
            "melody",
            time_map=time_map,
            pitch_shift=pitch_spec,
            trigger_offline_render=True,
        )
        assert mixer.wait_for_offline_render("melody", timeout_s=20.0) is True

        st_offline = mixer.lane_state("melody")
        assert st_offline.stretch_mode is StretchQualityMode.OFFLINE_MASTER
        assert st_offline.active_render_revision == rev_offline
        assert st_offline.swap_count >= 2
        assert mixer.stats.ring_swap_count >= 2
        # Cached offline memmap file persisted on disk
        cached_files = list(cache_dir.glob("offline_slot*.f32"))
        assert len(cached_files) >= 1

        # Render across the crossfade boundary + steady offline-rendered audio
        post_chunks: list[NDArray[np.float32]] = []
        for _ in range(40):
            mixer.step_feeder(max_chunks_per_lane=4)
            post_chunks.append(mixer.render_block(512))
        post_audio = np.concatenate(post_chunks, axis=0)
        assert np.all(np.isfinite(post_audio))
        assert mixer.stats.completed_ring_swaps >= 1

        # Verify offline-swapped steady tone lands at 440 * 2^(2/12) Hz within < 6 cents!
        expected_hz = base_hz * (2.0 ** (2.0 / 12.0))
        measured_hz = _estimate_peak_freq_hz(post_audio[4_096:, 0], sr, expected_hz)
        cents_err = 1200.0 * math.log2(measured_hz / expected_hz)
        assert abs(cents_err) < 6.0, f"Offline swapped tone error: {cents_err:+.2f} cents"

        # Verify click-free crossfade across swap boundary (no single-sample spike > 0.25 on 440 Hz)
        crossfade_region = post_audio[: mixer.smooth_samples + 64, 0]
        max_delta = float(np.max(np.abs(np.diff(crossfade_region))))
        assert max_delta < 0.25, f"Click/spike across atomic swap crossfade: {max_delta:.4f}"


def test_rapid_stretch_edits_discard_stale_offline_renders(tmp_path: Path) -> None:
    """Rapid consecutive stretch edits must only swap the latest revision, discarding stale ones."""
    sr = 48_000
    stem_path = write_stem_memmap(
        tmp_path / "lead.f32", _make_sine_stereo(440.0, sr * 2, sr, amplitude=0.5)
    )
    cache_dir = tmp_path / "cache"

    with MashupMixer(
        sample_rate_hz=sr,
        ring_buffer_frames=4_096,
        cache_dir=cache_dir,
        offline_workers=2,
    ) as mixer:
        mixer.add_lane("lead", stem_path, stem_kind=StemKind.OTHER)
        mixer.play()

        # Dispatch 3 rapid pitch changes back-to-back
        mixer.update_lane_stretch("lead", pitch_shift=PitchShiftSpec(semitone_interval=1))
        mixer.update_lane_stretch("lead", pitch_shift=PitchShiftSpec(semitone_interval=2))
        final_rev = mixer.update_lane_stretch(
            "lead", pitch_shift=PitchShiftSpec(semitone_interval=4)
        )

        assert mixer.wait_for_offline_render("lead", timeout_s=20.0) is True
        st = mixer.lane_state("lead")
        assert st.stretch_mode is StretchQualityMode.OFFLINE_MASTER
        assert st.render_revision == final_rev
        assert st.active_render_revision == final_rev

        # Render offline audio and verify frequency matches final +4 semitones (not +1 or +2!)
        chunks: list[NDArray[np.float32]] = []
        for _ in range(48):
            mixer.step_feeder(max_chunks_per_lane=4)
            chunks.append(mixer.render_block(512))
        audio = np.concatenate(chunks, axis=0)
        expected_hz = 440.0 * (2.0 ** (4.0 / 12.0))
        measured_hz = _estimate_peak_freq_hz(audio[4_096:, 0], sr, expected_hz)
        cents_err = 1200.0 * math.log2(measured_hz / expected_hz)
        assert abs(cents_err) < 6.0


def test_atomic_swap_during_active_headless_streaming_and_seek(tmp_path: Path) -> None:
    """Verify live->offline atomic buffer swap while feeder & C++ callback run concurrently."""
    sr = 48_000
    stem_path = write_stem_memmap(
        tmp_path / "loop.f32", _make_sine_stereo(500.0, sr * 2, sr, amplitude=0.4)
    )

    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096, smoothing_ms=6.0) as mixer:
        mixer.add_lane("loop", stem_path, stem_kind=StemKind.OTHER)
        mixer.play()
        mixer.start_feeder()
        mixer.start_headless_stream(
            frames_per_buffer=256, realtime_pacing=True, capture_output=True
        )

        time.sleep(0.04)
        mixer.update_lane_stretch(
            "loop",
            pitch_shift=PitchShiftSpec(semitone_interval=-2),
            trigger_offline_render=True,
        )
        assert mixer.wait_for_offline_render("loop", timeout_s=20.0) is True

        # Give live C++ callback thread enough time to consume past the 6 ms crossfade
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            info = mixer.engine.lane_source_info(0)
            if info["consumer_is_offline_master"] and mixer.stats.completed_ring_swaps >= 1:
                break
            time.sleep(0.01)

        info = mixer.engine.lane_source_info(0)
        assert info["consumer_is_offline_master"] is True
        assert mixer.stats.completed_ring_swaps >= 1

        captured = mixer.read_headless_capture(65_536)
        assert captured.shape[0] > 0
        assert np.all(np.isfinite(captured))

        mixer.stop_headless_stream()
        mixer.stop_feeder()

    # Deterministic seek alignment check with linear ramp memmap
    ramp = np.linspace(0.0, 1.0, sr, dtype=np.float32)
    ramp_stereo = np.ascontiguousarray(np.column_stack((ramp, ramp)), dtype=np.float32)
    ramp_path = write_stem_memmap(tmp_path / "ramp.f32", ramp_stereo)

    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("ramp", ramp_path, stem_kind=StemKind.OTHER)
        mixer.seek(24_000)
        mixer.play()
        mixer.step_feeder(max_chunks_per_lane=4)
        block = mixer.render_block(512)
        # Frame 24_000 in [0..47999] is ~0.5 (LR4 AP2 group delay is <100 samples at DC)
        assert float(block[256, 0]) == pytest.approx(float(ramp[24_256]), abs=0.01)


# ---------------------------------------------------------------------------
# 7. Solo / Mute Logic & Comprehensive Edge-Case / Error-Path Validation
# ---------------------------------------------------------------------------


def test_solo_mute_routing_and_error_paths(tmp_path: Path) -> None:
    sr = 48_000
    a = np.full((sr, 2), 0.25, dtype=np.float32)
    b = np.full((sr, 2), 0.50, dtype=np.float32)

    with MashupMixer(sample_rate_hz=sr, smoothing_ms=5.0) as mixer:
        n_smooth = mixer.smooth_samples
        mixer.add_lane("a", a, stem_kind=StemKind.OTHER)
        mixer.add_lane("b", b, stem_kind=StemKind.OTHER)
        mixer.play()
        # Warm up LR4 all-pass crossover DC step transient
        for _ in range(6):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        # Both active -> sum = 0.75
        mixer.step_feeder(max_chunks_per_lane=8)
        out_both = mixer.render_block(256)
        assert np.allclose(out_both, 0.75, atol=1e-4)

        # Solo lane A -> lane B ramps smoothly to 0.0 -> sum = 0.25
        mixer.update_lane_dsp("a", solo=True)
        mixer.step_feeder(max_chunks_per_lane=8)
        out_solo_a = mixer.render_block(n_smooth + 128)
        assert np.allclose(out_solo_a[n_smooth:], 0.25, atol=1e-4)

        # Muting soloed lane A -> silence (0.0)
        mixer.update_lane_dsp("a", muted=True)
        mixer.step_feeder(max_chunks_per_lane=8)
        out_muted_solo = mixer.render_block(n_smooth + 128)
        assert np.allclose(out_muted_solo[n_smooth:], 0.0, atol=1e-5)

        # Unsolo & unmute A -> both active again (0.75)
        mixer.update_lane_dsp("a", solo=False, muted=False)
        mixer.step_feeder(max_chunks_per_lane=8)
        out_restored = mixer.render_block(n_smooth + 128)
        assert np.allclose(out_restored[n_smooth:], 0.75, atol=1e-4)

        # Remove lane B -> lane B fades out smoothly over n_smooth samples -> only A remains (0.25)
        mixer.remove_lane("b")
        mixer.step_feeder(max_chunks_per_lane=8)
        out_after_remove = mixer.render_block(n_smooth + 128)
        max_step = float(np.max(np.abs(np.diff(out_after_remove[:, 0]))))
        assert max_step < 0.01, f"Audible click on lane removal: max_step={max_step:.4f}"
        assert np.allclose(out_after_remove[n_smooth:], 0.25, atol=1e-4)

        # Mono 1D memmap stem file loads cleanly and duplicates to stereo
        mono_tone = np.full(sr // 2, 0.2, dtype=np.float32)
        mono_path = write_stem_memmap(tmp_path / "mono.f32", mono_tone, ensure_stereo=False)
        mm = open_stem_memmap(mono_path, channels=1)
        assert mm.shape == (sr // 2,)
        mixer.add_lane("mono_lane", mono_path, channels=1, stem_kind=StemKind.OTHER)
        mixer.update_lane_dsp("a", muted=True)
        for _ in range(6):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)
        mixer.step_feeder(max_chunks_per_lane=8)
        out_mono = mixer.render_block(256)
        assert np.allclose(out_mono[:, 0], 0.2, atol=1e-4)
        assert np.allclose(out_mono[:, 1], 0.2, atol=1e-4)

        # Duplicate lane_id & unknown lane errors
        with pytest.raises(ContractValidationError, match="already exists"):
            mixer.add_lane("a", a)
        with pytest.raises(KeyError):
            mixer.remove_lane("nonexistent")

    # Closed mixer rejects mutations cleanly
    assert mixer.is_closed is True
    with pytest.raises(AudioProcessingError, match="already closed"):
        mixer.play()

    # Corrupted / truncated / empty memmap files
    missing = tmp_path / "missing.f32"
    with pytest.raises(CacheIntegrityError, match="does not exist"):
        open_stem_memmap(missing, channels=2)

    corrupt = tmp_path / "corrupt.f32"
    corrupt.write_bytes(b"\x00\x01\x02")  # Not multiple of 8 bytes (stereo float32)
    with pytest.raises(CacheIntegrityError, match="Corrupted stem memmap"):
        open_stem_memmap(corrupt, channels=2)

    # Non-finite samples rejected cleanly
    bad_audio = np.array([[1.0, float("nan")], [0.0, 0.0]], dtype=np.float32)
    with pytest.raises(AudioProcessingError, match="NaN or Inf"):
        write_stem_memmap(tmp_path / "bad.f32", bad_audio)

    # Invalid mixer construction parameters
    with pytest.raises(ContractValidationError, match="sample_rate_hz"):
        MashupMixer(sample_rate_hz=96_000)
    with pytest.raises(AudioProcessingError, match="smoothing_ms"):
        MashupMixer(smoothing_ms=2.0)
    with pytest.raises(AudioProcessingError, match="smoothing_ms"):
        MashupMixer(smoothing_ms=25.0)
    with pytest.raises(AudioProcessingError, match="power of two"):
        MashupMixer(ring_buffer_frames=3_000)
    with (
        MashupMixer() as bad_stream_mixer,
        pytest.raises(AudioProcessingError, match="Failed to start PortAudio stream"),
    ):
        bad_stream_mixer.start_audio_stream(device_index=999_999)


def test_trimmed_offset_clip_memmap_slot_reuse_and_manual_offline_swap(tmp_path: Path) -> None:
    """Test trimmed/offset clips, open memmap input, slot reuse, NaN rollback, and manual swap."""
    sr = 48_000
    # First 0.5 s = silence, second 0.5 s = 440 Hz tone
    src = np.zeros((sr, 2), dtype=np.float32)
    src[sr // 2 :] = _make_sine_stereo(440.0, sr // 2, sr, amplitude=0.5)
    memmap_path = write_stem_memmap(tmp_path / "trimmed.f32", src)
    opened_mm = open_stem_memmap(memmap_path, channels=2)
    assert isinstance(opened_mm, np.memmap)

    with MashupMixer(sample_rate_hz=sr, max_lanes=2) as mixer:
        # Zero-frame render boundary
        empty = mixer.render_block(0)
        assert empty.shape == (0, 2)
        assert empty.dtype == np.float32

        # NaN buffer in add_lane rolls back cleanly without leaking a lane slot
        nan_buf = np.full((1_024, 2), float("nan"), dtype=np.float32)
        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.add_lane("bad_nan", nan_buf)

        # Attach trimmed slice [sr//2, sr) placed at timeline offset 2_048 frames
        mixer.add_lane(
            "trimmed",
            opened_mm,
            stem_kind=StemKind.OTHER,
            source_in_frame=sr // 2,
            source_out_frame=sr,
            timeline_offset_frames=2_048,
        )
        mixer.add_lane("second", opened_mm, stem_kind=StemKind.OTHER, muted=True)

        # Exceeding max_lanes raises AudioProcessingError
        with pytest.raises(AudioProcessingError, match="Maximum lane count"):
            mixer.add_lane("overflow", opened_mm)

        # Removing a lane frees its slot for clean reuse
        mixer.remove_lane("second")
        mixer.add_lane("reused", opened_mm, stem_kind=StemKind.OTHER, muted=True)

        mixer.play()
        # First 2_048 frames before timeline_offset_frames must be silent
        mixer.step_feeder(max_chunks_per_lane=8)
        pre_offset = mixer.render_block(2_048)
        assert float(np.max(np.abs(pre_offset))) == 0.0

        # Subsequent frames contain the trimmed 440 Hz tone
        chunks: list[NDArray[np.float32]] = []
        for _ in range(16):
            mixer.step_feeder(max_chunks_per_lane=4)
            chunks.append(mixer.render_block(512))
        active_audio = np.concatenate(chunks, axis=0)
        assert float(np.max(np.abs(active_audio))) > 0.35

        # Manual atomic swap to an external pre-rendered offline 880 Hz buffer
        replacement = _make_sine_stereo(880.0, sr, sr, amplitude=0.5)
        rep_path = write_stem_memmap(tmp_path / "offline_880.f32", replacement)
        swaps = mixer.swap_lane_offline_buffer("trimmed", rep_path)
        assert swaps >= 1

        post_chunks: list[NDArray[np.float32]] = []
        for _ in range(24):
            mixer.step_feeder(max_chunks_per_lane=4)
            post_chunks.append(mixer.render_block(512))
        post_audio = np.concatenate(post_chunks, axis=0)
        measured_hz = _estimate_peak_freq_hz(post_audio[2_048:, 0], sr, 880.0)
        assert abs(1200.0 * math.log2(measured_hz / 880.0)) < 6.0


# ---------------------------------------------------------------------------
# 8. Regression Tests: Double FTZ/DAZ, Pocket Carve Ramps, Seek/Skip-Debt Sync,
#    Slot-Hijack Isolation, Callback Guard, and LivePreviewStream Edge Cases
# ---------------------------------------------------------------------------


def test_runtime_64byte_ring_addresses_and_double_ftz_daz() -> None:
    """Verify runtime 64-byte alignment of engine rings and float64 hardware FTZ/DAZ."""
    engine = _rt_audio.RealtimeMixerEngine(sample_rate_hz=48_000, ring_buffer_frames=4_096)
    layout = engine.ring_layout_info()
    assert layout["write_index_addr"] % 64 == 0
    assert layout["read_index_addr"] % 64 == 0
    assert abs(layout["read_index_addr"] - layout["write_index_addr"]) >= 64

    ftz_d, daz_d, active_d, restored_d = _rt_audio.probe_denormal_flush_double(1e-315)
    assert active_d is True
    assert restored_d is True
    assert ftz_d == 0.0
    assert daz_d == 0.0


def test_vocal_pocket_carve_mid_stream_toggle_and_release_are_click_free() -> None:
    """Toggling Vocal Pocket Carve (0 <-> -12 dB) or releasing to 0 dB must never pop."""
    sr = 48_000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    tone316 = np.ascontiguousarray(
        np.column_stack(
            (0.5 * np.cos(2.0 * np.pi * 316.0 * t), 0.5 * np.cos(2.0 * np.pi * 316.0 * t))
        ),
        dtype=np.float32,
    )
    vox650 = np.zeros((sr * 2, 2), dtype=np.float32)
    vox_wave = (0.3 * np.sin(2.0 * np.pi * 650.0 * t[:sr])).astype(np.float32)
    vox650[:sr, 0] = vox_wave
    vox650[:sr, 1] = vox_wave
    # Upper bound on natural single-sample derivative of 0.5*316 Hz + 0.3*650 Hz at 48 kHz
    natural_max_diff = (0.5 * 316.0 + 0.3 * 650.0) * 2.0 * math.pi / float(sr)

    with MashupMixer(sample_rate_hz=sr, smoothing_ms=7.5) as mixer:
        mixer.add_lane("vox", vox650, stem_kind=StemKind.LEAD_VOCALS)
        mixer.add_lane(
            "inst",
            tone316,
            stem_kind=StemKind.OTHER,
            isolator=IsolatorSettings(vocal_pocket_carve_db=-12.0),
        )
        mixer.play()

        for _ in range(16):
            mixer.step_feeder(max_chunks_per_lane=8)
            prev_blk = mixer.render_block(512)

        # Toggle -12 dB -> 0 dB mid-phrase: must ramp smoothly with zero sample-360 pop
        mixer.update_lane_dsp("inst", isolator=IsolatorSettings(vocal_pocket_carve_db=0.0))
        mixer.step_feeder(max_chunks_per_lane=8)
        blk_off = mixer.render_block(512)
        joined_off = np.concatenate((prev_blk[-4:, 0], blk_off[:, 0]))
        assert float(np.max(np.abs(np.diff(joined_off)))) < natural_max_diff * 1.25

        # Toggle 0 dB -> -12 dB mid-phrase: must ramp smoothly with zero step click
        mixer.update_lane_dsp("inst", isolator=IsolatorSettings(vocal_pocket_carve_db=-12.0))
        mixer.step_feeder(max_chunks_per_lane=8)
        blk_on = mixer.render_block(512)
        joined_on = np.concatenate((blk_off[-4:, 0], blk_on[:, 0]))
        assert float(np.max(np.abs(np.diff(joined_on)))) < natural_max_diff * 1.25

        # Continue across vocal stop at t = 1.0 s into natural release back to 0 dB
        release_chunks: list[NDArray[np.float32]] = []
        while mixer.stats.playhead_frame < sr + sr // 2:
            mixer.step_feeder(max_chunks_per_lane=8)
            release_chunks.append(mixer.render_block(512))
        release_sig = np.concatenate(release_chunks, axis=0)[:, 0]
        assert float(np.max(np.abs(np.diff(release_sig)))) < natural_max_diff * 1.35


def test_paused_seek_resets_iir_states_and_never_bleeds_into_silence() -> None:
    """Seeking while paused must still reset all lane IIR filter states before playback resumes."""
    sr = 48_000
    dc = np.ones((sr, 2), dtype=np.float32)

    with MashupMixer(sample_rate_hz=sr, smoothing_ms=5.0) as mixer:
        mixer.add_lane("dc", dc, stem_kind=StemKind.OTHER)
        mixer.play()
        for _ in range(6):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        mixer.pause()
        for _ in range(3):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        # Seek past clip end into silence while paused, then resume
        mixer.seek(sr)
        assert mixer.stats.playhead_frame == sr
        mixer.play()
        mixer.step_feeder(max_chunks_per_lane=8)
        after_seek = mixer.render_block(256)
        assert float(np.max(np.abs(after_seek))) == 0.0


def test_ring_swap_skip_debt_persists_across_callbacks_for_zero_drift() -> None:
    """If swap delta exceeds prefilled frames, skip debt carries forward until exact alignment."""
    sr = 48_000
    ramp = np.linspace(0.0, 1.0, sr * 2, dtype=np.float32)
    ramp_st = np.ascontiguousarray(np.column_stack((ramp, ramp)), dtype=np.float32)

    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("ramp", ramp_st, stem_kind=StemKind.OTHER)
        mixer.play()
        mixer.step_feeder(max_chunks_per_lane=8)
        _ = mixer.render_block(4_000)  # playhead == 4_000

        # Publish ring starting at frame 1_000 with only 1_024 prefilled frames (delta=3_000)
        swapped, written, _ = mixer.engine.swap_lane_ring_source(
            0, ramp_st[1_000:2_024].copy(), 1_000, True, mixer.engine.seek_generation
        )
        assert swapped is True
        assert written == 1_024

        # Callback consumes before producer pushes next chunk: drains 1_024 and carries 2_232 debt
        _ = mixer.render_block(256)  # playhead == 4_256
        assert mixer.engine.push_lane_frames(0, ramp_st[2_024 : 2_024 + 4_096]) == 4_096

        # Next block skips exact remaining 2_232 frames and aligns to playhead 4_256
        out = mixer.render_block(2_048)
        # Timeline frame at index 1_000 is 5_256; allow only LR4 AP2 DC group delay (~96 samples)
        got_val = float(out[1_000, 0])
        exp_val = float(ramp[5_256])
        frame_err = round((got_val - exp_val) * len(ramp))
        assert -120 <= frame_err <= 20, f"Skip debt drifted by {frame_err} frames"


def test_rapid_seek_burst_and_cross_epoch_seek_storm_stay_sample_aligned() -> None:
    """Burst seeks (>8 in <1 ms) and concurrent seek storms must never desync lane rings."""
    sr = 48_000
    ramp = np.linspace(0.0, 1.0, sr * 2, dtype=np.float32)
    ramp_st = np.ascontiguousarray(np.column_stack((ramp, ramp)), dtype=np.float32)

    # 1. Burst of 15 rapid seeks within <1 ms while headless stream is active
    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("ramp", ramp_st, stem_kind=StemKind.OTHER)
        mixer.play()
        mixer.start_headless_stream(
            frames_per_buffer=256, realtime_pacing=True, capture_output=False
        )
        time.sleep(0.02)
        for k in range(1, 16):
            mixer.seek(k * 3_000)  # final target = 45_000
        mixer.stop_headless_stream()

        playhead = mixer.stats.playhead_frame
        assert playhead >= 45_000
        mixer.step_feeder(max_chunks_per_lane=8)
        _ = mixer.render_block(512)  # settle LR4 DC step transient
        mixer.step_feeder(max_chunks_per_lane=8)
        blk = mixer.render_block(512)
        target_idx = playhead + 512 + 256
        exp_val = float(ramp[target_idx])
        got_val = float(blk[256, 0])
        frame_err = round((got_val - exp_val) * len(ramp))
        assert -120 <= frame_err <= 20, f"Burst seek desynced by {frame_err} frames"

    # 2. 100 concurrent seeks with feeder + unpaced headless callback
    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("ramp", ramp_st, stem_kind=StemKind.OTHER)
        mixer.play()
        mixer.start_feeder()
        mixer.start_headless_stream(
            frames_per_buffer=256, realtime_pacing=False, capture_output=False
        )
        for i in range(100):
            mixer.seek(0 if i % 2 == 0 else 48_000)
            time.sleep(0.0005)
        mixer.stop_headless_stream()
        mixer.stop_feeder()

        mixer.seek(48_000)
        mixer.step_feeder(max_chunks_per_lane=8)
        _ = mixer.render_block(512)
        mixer.step_feeder(max_chunks_per_lane=8)
        blk = mixer.render_block(512)
        exp_val = float(ramp[48_000 + 512 + 256])
        got_val = float(blk[256, 0])
        frame_err = round((got_val - exp_val) * len(ramp))
        assert -120 <= frame_err <= 20, f"Seek storm desynced by {frame_err} frames"


def test_concurrent_remove_and_add_prevents_stale_lane_slot_hijacking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale references to removed lanes must never overwrite or mute a reused lane slot."""
    sr = 48_000
    a_sig = np.full((sr * 2, 2), 0.1, dtype=np.float32)
    b_sig = np.full((sr * 2, 2), 0.9, dtype=np.float32)

    with MashupMixer(sample_rate_hz=sr, max_lanes=1, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("a", a_sig, muted=False)
        orig_get = mixer._get_lane
        ev_got = threading.Event()
        ev_replaced = threading.Event()

        def delayed_get(lid: str) -> object:
            lane = orig_get(lid)
            ev_got.set()
            ev_replaced.wait(timeout=2.0)
            return lane

        monkeypatch.setattr(mixer, "_get_lane", delayed_get)
        caught: list[KeyError] = []

        def stale_mutator() -> None:
            try:
                mixer.update_lane_dsp("a", muted=True)
            except KeyError as err:
                caught.append(err)

        t = threading.Thread(target=stale_mutator)
        t.start()
        assert ev_got.wait(timeout=2.0)
        mixer.remove_lane("a")
        mixer.add_lane("b", b_sig, muted=False)
        ev_replaced.set()
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert len(caught) == 1

        mixer.play()
        for _ in range(8):
            mixer.step_feeder(max_chunks_per_lane=8)
            blk = mixer.render_block(512)
        assert np.allclose(blk[-128:], 0.9, atol=1e-3)


def test_render_callback_block_rejects_concurrent_active_stream() -> None:
    """Synchronous render_block must fail cleanly while a live/headless callback thread runs."""
    with MashupMixer(sample_rate_hz=48_000) as mixer:
        mixer.start_headless_stream(
            frames_per_buffer=256, realtime_pacing=True, capture_output=False
        )
        try:
            with pytest.raises(RuntimeError, match="stream is active"):
                mixer.render_block(256)
        finally:
            mixer.stop_headless_stream()


def test_live_preview_stream_variable_tempo_offsets_and_seek_edges() -> None:
    """Exercise LivePreviewStream on 0.5x->2.0x maps, leading silence, source origin, and seeks."""
    sr = 48_000
    imp = np.zeros((sr * 2, 2), dtype=np.float32)
    imp[12_000, :] = 1.0
    imp[24_000, :] = 1.0
    imp[60_000, :] = 1.0

    # Variable tempo: 0.5x on [0, 24000) -> [0, 48000), 2.0x on [24000, 96000) -> [48000, 84000)
    var_map = (WarpAnchor(0, 0), WarpAnchor(24_000, 48_000), WarpAnchor(96_000, 84_000))
    ps_var = LivePreviewStream(
        imp,
        sr,
        source_in_frame=0,
        source_out_frame=len(imp),
        timeline_offset_frames=0,
        time_map=var_map,
        pitch_shift=PitchShiftSpec(semitone_interval=0, formant_base_hz=0.01),
    )
    chunks = [ps_var.read_frames(pos, min(512, 84_000 - pos)) for pos in range(0, 84_000, 512)]
    out_var = np.concatenate(chunks, axis=0)
    assert np.all(np.isfinite(out_var))
    for expected_target in (24_000, 48_000, 66_000):
        win = out_var[expected_target - 1_000 : expected_target + 1_000, 0]
        peak = expected_target - 1_000 + int(np.argmax(np.abs(win)))
        assert abs(peak - expected_target) <= 2

    # leading_silence_frames > 0
    imp_single = np.zeros((sr, 2), dtype=np.float32)
    imp_single[20_000, :] = 1.0
    ps_lead = LivePreviewStream(
        imp_single,
        sr,
        source_in_frame=0,
        source_out_frame=sr,
        timeline_offset_frames=0,
        time_map=(WarpAnchor(0, 5_000), WarpAnchor(sr, sr + 5_000)),
        pitch_shift=PitchShiftSpec(),
    )
    out_lead = np.concatenate(
        [ps_lead.read_frames(pos, 512) for pos in range(0, sr + 5_000, 512)], axis=0
    )
    assert abs(int(np.argmax(np.abs(out_lead[:, 0]))) - 25_000) <= 2

    # source_origin > 0
    ps_orig = LivePreviewStream(
        imp_single,
        sr,
        source_in_frame=0,
        source_out_frame=sr,
        timeline_offset_frames=0,
        time_map=(WarpAnchor(10_000, 0), WarpAnchor(sr, sr - 10_000)),
        pitch_shift=PitchShiftSpec(),
    )
    out_orig = np.concatenate(
        [ps_orig.read_frames(pos, 512) for pos in range(0, sr - 10_000, 512)], axis=0
    )
    assert abs(int(np.argmax(np.abs(out_orig[:, 0]))) - 10_000) <= 2

    # Seek past clip end -> silence; then seek back inside clip -> valid audio
    sine = _make_sine_stereo(440.0, sr, sr, amplitude=0.5)
    ps_seek = LivePreviewStream(
        sine,
        sr,
        source_in_frame=0,
        source_out_frame=sr,
        timeline_offset_frames=0,
        time_map=build_constant_tempo_time_map(sr, 120.0, 128.0),
        pitch_shift=PitchShiftSpec(semitone_interval=2),
    )
    ps_seek.seek(200_000)
    assert float(np.max(np.abs(ps_seek.read_frames(200_000, 512)))) == 0.0
    ps_seek.seek(10_000)
    back = np.concatenate([ps_seek.read_frames(10_000 + i * 512, 512) for i in range(16)], axis=0)
    assert np.all(np.isfinite(back))
    assert float(np.sqrt(np.mean(back[4_096:] ** 2))) > 0.2


def test_recycled_slot_deferred_initial_swap_never_leaks_stale_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recycled slots whose initial ring swap defers must stay silent until their own swap lands."""

    class _DeferringEngineProxy:
        def __init__(self, real: _rt_audio.RealtimeMixerEngine) -> None:
            self._real = real
            self.defer_swaps = False
            self.seek_after_telemetry = False

        def __getattr__(self, name: str) -> object:
            return getattr(self._real, name)

        def telemetry(self) -> _rt_audio.TelemetryDict:
            out = self._real.telemetry()
            if self.seek_after_telemetry:
                self.seek_after_telemetry = False
                self._real.seek(out["playhead_frame"])
            return out

        def swap_lane_ring_source(
            self,
            lane_index: int,
            prefill_audio: NDArray[np.float32],
            start_timeline_frame: int,
            is_offline_master: bool = True,
            expected_seek_generation: int | None = None,
        ) -> tuple[bool, int, int]:
            if self.defer_swaps:
                gen = self._real.lane_source_info(lane_index)["producer_source_generation"]
                return (False, 0, gen)
            return self._real.swap_lane_ring_source(
                lane_index,
                prefill_audio,
                start_timeline_frame,
                is_offline_master,
                expected_seek_generation,
            )

    sr = 48_000
    old_sig = np.full((sr * 2, 2), 0.8, dtype=np.float32)
    new_neg = np.full((sr * 2, 2), -0.4, dtype=np.float32)
    seek_pos = np.full((sr * 2, 2), 0.35, dtype=np.float32)
    offline_neg = np.full((sr * 2, 2), -0.5, dtype=np.float32)
    race_pos = np.full((sr * 2, 2), 0.25, dtype=np.float32)

    def _render_clean_midstream_reference(
        signal: NDArray[np.float32],
        *,
        gain_db: float = 0.0,
        blocks: int = 8,
    ) -> NDArray[np.float32]:
        with MashupMixer(
            sample_rate_hz=sr,
            max_lanes=1,
            ring_buffer_frames=4_096,
            smoothing_ms=5.0,
        ) as ref:
            ref.play()
            _ = ref.render_block(512)  # enter mid-playback state so new lane fades in identically
            ref.add_lane("ref", signal, stem_kind=StemKind.OTHER, gain_db=gain_db)
            ref_blocks: list[NDArray[np.float32]] = []
            for _ in range(blocks):
                ref.step_feeder(max_chunks_per_lane=8)
                ref_blocks.append(ref.render_block(512))
            return np.concatenate(ref_blocks, axis=0)

    with MashupMixer(
        sample_rate_hz=sr,
        max_lanes=1,
        ring_buffer_frames=4_096,
        smoothing_ms=5.0,
    ) as mixer:
        # 1. Populate slot 0 with loud positive DC (+0.8), then remove it leaving audio in its ring.
        mixer.add_lane("old", old_sig, stem_kind=StemKind.OTHER)
        mixer.play()
        for _ in range(6):
            mixer.step_feeder(max_chunks_per_lane=8)
            settled = mixer.render_block(512)
        assert np.allclose(settled[-128:], 0.8, atol=1e-3)
        mixer.remove_lane("old")

        proxy = _DeferringEngineProxy(mixer.engine)
        monkeypatch.setattr(mixer, "_engine", proxy)

        # 2. Recycle slot 0 while initial swap defers -> must remain silent even after DSP updates.
        proxy.defer_swaps = True
        slot = mixer.add_lane("new", new_neg, stem_kind=StemKind.OTHER)
        assert slot == 0
        assert mixer.lane_state("new").ring_available_frames == 0

        assert float(np.max(np.abs(mixer.render_block(512)))) == 0.0

        # update_lane_dsp and update_lane_stretch must NOT activate the slot while swap is pending.
        mixer.update_lane_dsp("new", gain_db=-6.0)
        assert float(np.max(np.abs(mixer.render_block(512)))) == 0.0
        mixer.update_lane_stretch("new", time_map=(), trigger_offline_render=False)
        assert float(np.max(np.abs(mixer.render_block(512)))) == 0.0
        assert mixer.step_feeder(max_chunks_per_lane=4) == 0
        assert float(np.max(np.abs(mixer.render_block(512)))) == 0.0

        # Once deferred swap lands in step_feeder, slot activates cleanly with preserved -6 dB gain.
        proxy.defer_swaps = False
        mixer.step_feeder(max_chunks_per_lane=8)
        blocks_a: list[NDArray[np.float32]] = []
        for _ in range(8):
            mixer.step_feeder(max_chunks_per_lane=8)
            blocks_a.append(mixer.render_block(512))
        out_a = np.concatenate(blocks_a, axis=0)
        expected_a = -0.4 * (10.0 ** (-6.0 / 20.0))
        ref_a = _render_clean_midstream_reference(new_neg, gain_db=-6.0)
        assert np.array_equal(out_a, ref_a), "Stale audio or filter state leaked from removed lane."
        assert np.allclose(out_a[-256:], expected_a, atol=1e-3)

        # 3. Deferred initial swap activated via seek() must also never leak stale negative audio.
        mixer.remove_lane("new")
        proxy.defer_swaps = True
        assert mixer.add_lane("via_seek", seek_pos, stem_kind=StemKind.OTHER) == 0
        assert float(np.max(np.abs(mixer.render_block(512)))) == 0.0

        proxy.defer_swaps = False
        mixer.seek(0)
        blocks_b: list[NDArray[np.float32]] = []
        for _ in range(8):
            mixer.step_feeder(max_chunks_per_lane=8)
            blocks_b.append(mixer.render_block(512))
        out_b = np.concatenate(blocks_b, axis=0)
        ref_b = _render_clean_midstream_reference(seek_pos)
        assert np.array_equal(out_b, ref_b), "Stale audio leaked across seek activation."
        assert np.allclose(out_b[-256:], 0.35, atol=1e-3)

        # 4. Deferred initial swap activated via swap_lane_offline_buffer must not leak stale audio.
        mixer.remove_lane("via_seek")
        proxy.defer_swaps = True
        assert mixer.add_lane("via_offline", np.zeros((sr * 2, 2), dtype=np.float32)) == 0
        assert float(np.max(np.abs(mixer.render_block(512)))) == 0.0

        proxy.defer_swaps = False
        assert mixer.swap_lane_offline_buffer("via_offline", offline_neg) == 1
        blocks_c: list[NDArray[np.float32]] = []
        for _ in range(8):
            mixer.step_feeder(max_chunks_per_lane=8)
            blocks_c.append(mixer.render_block(512))
        out_c = np.concatenate(blocks_c, axis=0)
        ref_c = _render_clean_midstream_reference(offline_neg)
        assert np.array_equal(out_c, ref_c), "Stale audio leaked across offline swap activation."
        assert np.allclose(out_c[-256:], -0.5, atol=1e-3)

        # 5. Real C++ expected_seek_generation mismatch during add_lane defers & recovers cleanly.
        mixer.remove_lane("via_offline")
        proxy.seek_after_telemetry = True
        assert mixer.add_lane("via_real_race", race_pos, stem_kind=StemKind.OTHER) == 0
        assert mixer.lane_state("via_real_race").ring_available_frames == 0
        assert float(np.max(np.abs(mixer.render_block(512)))) == 0.0

        mixer.step_feeder(max_chunks_per_lane=8)
        blocks_d: list[NDArray[np.float32]] = []
        for _ in range(8):
            mixer.step_feeder(max_chunks_per_lane=8)
            blocks_d.append(mixer.render_block(512))
        out_d = np.concatenate(blocks_d, axis=0)
        ref_d = _render_clean_midstream_reference(race_pos)
        assert np.array_equal(out_d, ref_d), "Stale audio leaked across real seek-race recovery."
        assert np.allclose(out_d[-256:], 0.25, atol=1e-3)


def test_new_lane_seek_race_preserves_smooth_fade_in_and_swap_count() -> None:
    """New-lane activation racing a seek must stay silent, then fade in cleanly with zero click."""
    sr = 48_000
    old_dc = np.full((2_048, 2), 0.8, dtype=np.float32)
    old_xf = np.full((2_048, 2), 0.6, dtype=np.float32)
    new_dc = np.full((2_048, 2), -0.8, dtype=np.float32)

    # Clean mid-playback reference for a newly added -0.8 DC lane
    ref = _rt_audio.RealtimeMixerEngine(sr, 4_096, 7.5, 4)
    ref.set_playing(True)
    _ = ref.render_callback_block(512)
    ref.swap_lane_ring_source(0, new_dc, 512, True, 0)
    ref.configure_lane(0, active=True, reset_dsp=True)
    ref_blk = ref.render_callback_block(512)

    # Recycled slot whose removed lane was mid-crossfade when deactivated, followed by a
    # seek() between swap_lane_ring_source(seek_gen=0) and configure_lane(active=True).
    eng = _rt_audio.RealtimeMixerEngine(sr, 4_096, 7.5, 4)
    eng.swap_lane_ring_source(0, old_dc, 0, True, 0)
    eng.configure_lane(0, active=True, reset_dsp=True)
    eng.set_playing(True)
    _ = eng.render_callback_block(512)
    # Start a crossfade on the old lane and stop mid-crossfade
    eng.swap_lane_ring_source(0, old_xf, 512, True, 0)
    _ = eng.render_callback_block(64)
    assert bin(eng.lane_source_info(0)["consumer_busy_mask"]).count("1") == 2
    eng.configure_lane(0, active=False)

    # New lane swaps at seek_gen=0, then concurrent seek(5000) bumps seek_gen=1 before activation
    eng.swap_lane_ring_source(0, new_dc, 576, True, 0)
    eng.seek(5_000)
    eng.configure_lane(0, active=True, reset_dsp=True)

    # Callback 1 runs before seek() swaps slot 0 to seek_gen=1: must output exact digital silence
    # and release the stale fadeout ring bit without burning the 7.5 ms fade-in ramp.
    swaps_before = eng.telemetry()["completed_ring_swaps"]
    b1 = eng.render_callback_block(512)
    assert float(np.max(np.abs(b1))) == 0.0
    assert bin(eng.lane_source_info(0)["consumer_busy_mask"]).count("1") == 1

    # Now seek() publishes slot 0's ring for seek_gen=1 -> must fade in identically to reference!
    swapped, _, _ = eng.swap_lane_ring_source(0, new_dc, 5_512, True, 1)
    assert swapped is True
    b2 = eng.render_callback_block(512)
    assert np.array_equal(b2, ref_blk), "Seek race broke new-lane fade-in or leaked filter state."
    max_jump = float(np.max(np.abs(np.diff(np.concatenate((b1[-4:, 0], b2[:64, 0]))))))
    assert max_jump < 0.02, f"Hard click detected across seek-race activation: {max_jump:.4f}"
    assert eng.telemetry()["completed_ring_swaps"] == swaps_before


def test_swap_lane_offline_buffer_nan_rollback_and_add_lane_oserror_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid offline buffers and add_lane I/O failures must roll back without poisoning state."""
    sr = 48_000
    clean = np.full((sr, 2), 0.25, dtype=np.float32)

    with MashupMixer(sample_rate_hz=sr, max_lanes=2) as mixer:
        mixer.add_lane("a", clean, stem_kind=StemKind.OTHER)
        mixer.play()
        rev_before = mixer.lane_state("a").render_revision

        # 1. In-memory NaN ndarray (even past prefill window) rejected cleanly with no mutation.
        bad_arr = clean.copy()
        bad_arr[10_000, 1] = float("nan")
        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.swap_lane_offline_buffer("a", bad_arr)
        assert mixer.lane_state("a").render_revision == rev_before
        mixer.step_feeder(max_chunks_per_lane=4)
        blk = mixer.render_block(512)
        assert np.all(np.isfinite(blk))

        # 2. Corrupted memmap file with NaN at frame 0 rolls back pending_offline_swap cleanly.
        bad_mm_path = tmp_path / "corrupt_nan.f32"
        bad_mm_path.write_bytes(np.full((2_048, 2), float("inf"), dtype=np.float32).tobytes())
        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.swap_lane_offline_buffer("a", bad_mm_path)
        assert mixer.lane_state("a").render_revision == rev_before
        # Feeder must NOT remain poisoned after the rejected memmap swap.
        mixer.step_feeder(max_chunks_per_lane=4)
        blk2 = mixer.render_block(512)
        assert np.all(np.isfinite(blk2))

        # 3. OSError during add_lane rolls back lane_id, slot_index, and C++ activation cleanly.
        orig_read = mixer._read_lane_audio_locked

        def _failing_read(*args: object, **kwargs: object) -> NDArray[np.float32]:
            raise OSError("simulated memmap fault")

        monkeypatch.setattr(mixer, "_read_lane_audio_locked", _failing_read)
        with pytest.raises(OSError, match="simulated memmap fault"):
            mixer.add_lane("b", clean)

        monkeypatch.setattr(mixer, "_read_lane_audio_locked", orig_read)
        slot_b = mixer.add_lane("b", clean)
        assert slot_b == 1


def test_wait_for_offline_render_superseded_stretch_and_deferred_auto_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """wait_for_offline_render tracks superseded revisions and deferred recycled-slot workers."""
    sr = 48_000
    tone = _make_sine_stereo(440.0, sr * 2, sr, amplitude=0.4)

    # 1. Concurrent update_lane_stretch superseding an in-flight render during wait
    with MashupMixer(sample_rate_hz=sr, offline_workers=2) as mixer:
        mixer.add_lane("lead", tone, stem_kind=StemKind.OTHER)
        mixer.update_lane_stretch("lead", pitch_shift=PitchShiftSpec(semitone_interval=1))
        results: list[bool] = []

        def _waiter() -> None:
            results.append(mixer.wait_for_offline_render("lead", timeout_s=20.0))

        t_wait = threading.Thread(target=_waiter)
        t_wait.start()
        time.sleep(0.005)
        final_rev = mixer.update_lane_stretch(
            "lead", pitch_shift=PitchShiftSpec(semitone_interval=3)
        )
        t_wait.join(timeout=20.0)
        assert not t_wait.is_alive()
        assert results == [True]
        st = mixer.lane_state("lead")
        assert st.stretch_mode is StretchQualityMode.OFFLINE_MASTER
        assert st.active_render_revision == final_rev

    # 2. Recycled slot with needs_stretch=True, auto_offline_render=True, and deferred initial swap
    class _DeferSwapProxy:
        def __init__(self, real: _rt_audio.RealtimeMixerEngine) -> None:
            self._real = real
            self.defer = False

        def __getattr__(self, name: str) -> object:
            return getattr(self._real, name)

        def swap_lane_ring_source(
            self,
            lane_index: int,
            prefill_audio: NDArray[np.float32],
            start_timeline_frame: int,
            is_offline_master: bool = True,
            expected_seek_generation: int | None = None,
        ) -> tuple[bool, int, int]:
            if self.defer:
                gen = self._real.lane_source_info(lane_index)["producer_source_generation"]
                return (False, 0, gen)
            return self._real.swap_lane_ring_source(
                lane_index,
                prefill_audio,
                start_timeline_frame,
                is_offline_master,
                expected_seek_generation,
            )

    with MashupMixer(
        sample_rate_hz=sr,
        max_lanes=1,
        smoothing_ms=5.0,
        cache_dir=tmp_path / "offline_deferred",
    ) as mixer:
        mixer.add_lane("old", np.full((sr, 2), 0.9, dtype=np.float32))
        mixer.play()
        for _ in range(6):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)
        mixer.remove_lane("old")

        proxy = _DeferSwapProxy(mixer.engine)
        monkeypatch.setattr(mixer, "_engine", proxy)
        proxy.defer = True

        mixer.add_lane(
            "st",
            tone,
            stem_kind=StemKind.OTHER,
            pitch_shift=PitchShiftSpec(semitone_interval=2),
            auto_offline_render=True,
        )
        # Wait for the background worker to finish while swaps are still deferred
        fut = mixer._lanes["st"].offline_future
        assert fut is not None
        fut.result(timeout=20.0)
        assert float(np.max(np.abs(mixer.render_block(512)))) == 0.0

        # Un-defer swaps -> wait_for_offline_render activates the slot cleanly with +2st audio
        proxy.defer = False
        assert mixer.wait_for_offline_render("st", timeout_s=10.0) is True
        assert mixer.lane_state("st").stretch_mode is StretchQualityMode.OFFLINE_MASTER
        chunks: list[NDArray[np.float32]] = []
        for _ in range(32):
            mixer.step_feeder(max_chunks_per_lane=4)
            chunks.append(mixer.render_block(512))
        out = np.concatenate(chunks, axis=0)
        expected_hz = 440.0 * (2.0 ** (2.0 / 12.0))
        measured_hz = _estimate_peak_freq_hz(out[4_096:, 0], sr, expected_hz)
        assert abs(1200.0 * math.log2(measured_hz / expected_hz)) < 6.0

        # 3. Deferred initial swap + auto_offline_render=True + immediate remove_lane + slot reuse:
        #    old offline worker finishing later must never corrupt or activate the reused slot.
        mixer.remove_lane("st")
        proxy.defer = True
        mixer.add_lane(
            "ephemeral",
            tone,
            stem_kind=StemKind.OTHER,
            pitch_shift=PitchShiftSpec(semitone_interval=-3),
            auto_offline_render=True,
        )
        ephemeral_fut = mixer._lanes["ephemeral"].offline_future
        assert ephemeral_fut is not None
        mixer.remove_lane("ephemeral")

        # Immediately reuse slot 0 while ephemeral's offline worker is still in flight
        proxy.defer = False
        mixer.add_lane(
            "clean_reused",
            np.full((sr, 2), -0.3, dtype=np.float32),
            stem_kind=StemKind.OTHER,
        )
        ephemeral_fut.result(timeout=20.0)
        reused_chunks: list[NDArray[np.float32]] = []
        for _ in range(10):
            mixer.step_feeder(max_chunks_per_lane=8)
            reused_chunks.append(mixer.render_block(512))
        reused_out = np.concatenate(reused_chunks, axis=0)
        assert np.allclose(reused_out[-256:], -0.3, atol=1e-3)


def test_spsc_concurrent_observer_bounds_and_headless_lifecycle_exclusion() -> None:
    """Concurrent SPSC observers stay in [0, capacity] and headless stop excludes render_block."""
    cap = 128
    ring = _rt_audio.SpscRingBuffer(cap)
    stop = threading.Event()
    chunk = np.ones((64, 2), dtype=np.float32)

    def _prod() -> None:
        while not stop.is_set():
            ring.push(chunk)

    def _cons() -> None:
        while not stop.is_set():
            ring.pop(64)

    t_p = threading.Thread(target=_prod)
    t_c = threading.Thread(target=_cons)
    t_p.start()
    t_c.start()
    try:
        for _ in range(10_000):
            assert 0 <= ring.available_read <= cap
            assert 0 <= ring.available_write <= cap
    finally:
        stop.set()
        t_p.join(timeout=5.0)
        t_c.join(timeout=5.0)

    # Concurrent stop_headless_stream + render_callback_block must serialize cleanly via mutex
    eng = _rt_audio.RealtimeMixerEngine(48_000, 4_096, 7.5, 4)
    eng.configure_lane(0, active=True)
    eng.set_playing(True)
    for _ in range(10):
        eng.start_headless_stream(
            frames_per_buffer=256,
            realtime_pacing=False,
            capture_output=False,
        )
        time.sleep(0.002)
        t_stop = threading.Thread(target=eng.stop_headless_stream)
        t_stop.start()
        try:
            blk = eng.render_callback_block(256)
            assert blk.shape == (256, 2)
        except RuntimeError:
            pass
        t_stop.join(timeout=5.0)
        assert not t_stop.is_alive()
    assert eng.is_headless_running is False


# ---------------------------------------------------------------------------
# 9. Regression Tests: Late Non-Finite Samples, Feeder Isolation & Cache Pruning
# ---------------------------------------------------------------------------


def _write_raw_corrupt_memmap(path: Path, data: NDArray[np.float32]) -> Path:
    """Write a float32 stereo memmap file directly (bypassing write_stem_memmap finiteness)."""
    arr = np.ascontiguousarray(data, dtype=np.float32)
    path.write_bytes(arr.tobytes())
    return path


def test_add_lane_eagerly_rejects_late_nonfinite_ndarray_and_preserves_memmap_laziness(
    tmp_path: Path,
) -> None:
    """In-memory ndarrays with late NaN/Inf fail eagerly in add_lane; memmaps stay lazily paged."""
    sr = 48_000
    late_idx = 20_000  # Well beyond initial prefill window (1_024 frames)

    late_nan = np.full((sr, 2), 0.25, dtype=np.float32)
    late_nan[late_idx, 1] = float("nan")

    late_inf = np.full((sr, 2), 0.25, dtype=np.float32)
    late_inf[late_idx, 0] = float("-inf")

    # Float64 value that overflows float32 to +inf during conversion
    overflow_f64 = np.full((sr, 2), 0.25, dtype=np.float64)
    overflow_f64[late_idx, 0] = 1e40

    corrupt_mm_path = _write_raw_corrupt_memmap(tmp_path / "late_nan_lazy.f32", late_nan)

    with MashupMixer(sample_rate_hz=sr, max_lanes=1, ring_buffer_frames=4_096) as mixer:
        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.add_lane("arr_nan", late_nan)
        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.add_lane("arr_inf", late_inf)
        with np.errstate(over="ignore"), pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.add_lane("arr_overflow", cast("NDArray[np.float32]", overflow_f64))

        # None of the rejected in-memory arrays leaked the single lane slot.
        opened_mm = open_stem_memmap(corrupt_mm_path, channels=2)
        slot = mixer.add_lane("lazy_mm", opened_mm, stem_kind=StemKind.OTHER)
        assert slot == 0
        assert mixer.stats.active_lanes == 1


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_corrupt_path_memmap_beyond_prefill_raises_audio_processing_error_in_step_feeder(
    tmp_path: Path,
    bad_value: float,
) -> None:
    """A Path memmap with NaN/Inf beyond prefill raises AudioProcessingError in step_feeder."""
    sr = 48_000
    corrupt_idx = 6_000  # Well beyond initial prefill (1_024 frames) and initial ring (4_096)
    data = np.full((sr, 2), 0.25, dtype=np.float32)
    data[corrupt_idx, 0] = bad_value
    corrupt_path = _write_raw_corrupt_memmap(tmp_path / f"late_bad_{bad_value}.f32", data)

    with MashupMixer(
        sample_rate_hz=sr,
        ring_buffer_frames=4_096,
        feeder_chunk_frames=512,
    ) as mixer:
        # Lazy memmap open + clean initial prefill succeeds.
        mixer.add_lane("corrupt", corrupt_path, stem_kind=StemKind.OTHER)
        mixer.play()

        # Advance synchronously until step_feeder reaches the corrupt chunk past prefill.
        hit_error: AudioProcessingError | None = None
        for _ in range(32):
            try:
                mixer.step_feeder(max_chunks_per_lane=4)
            except AudioProcessingError as err:
                hit_error = err
                break
            blk = mixer.render_block(512)
            assert np.all(np.isfinite(blk))

        assert hit_error is not None, "Expected AudioProcessingError when feeding late NaN/Inf"
        assert "NaN or Inf" in str(hit_error)


def test_background_feeder_isolates_corrupt_path_memmap_and_keeps_healthy_lane_streaming(
    tmp_path: Path,
) -> None:
    """Background feeder catches late memmap NaN per lane, isolates it, and keeps healthy lanes."""
    sr = 48_000
    corrupt_idx = 6_000  # Beyond initial prefill (1_024) and ring capacity (4_096)
    corrupt_data = np.full((sr * 3, 2), 0.15, dtype=np.float32)
    corrupt_data[corrupt_idx, 1] = float("nan")
    corrupt_path = _write_raw_corrupt_memmap(tmp_path / "corrupt_stream.f32", corrupt_data)

    healthy_data = np.full((sr * 3, 2), 0.5, dtype=np.float32)
    healthy_path = write_stem_memmap(tmp_path / "healthy_stream.f32", healthy_data)

    with MashupMixer(
        sample_rate_hz=sr,
        ring_buffer_frames=4_096,
        smoothing_ms=5.0,
        feeder_chunk_frames=512,
        feeder_poll_interval_s=0.001,
    ) as mixer:
        # Even if the corrupted lane is soloed before faulting, deactivating it on fault must
        # release solo so the healthy lane continues outputting audio uninterrupted.
        mixer.add_lane("corrupt", corrupt_path, stem_kind=StemKind.OTHER, solo=True)
        mixer.add_lane("healthy", healthy_path, stem_kind=StemKind.OTHER)
        mixer.play()
        mixer.start_feeder()
        mixer.start_headless_stream(
            frames_per_buffer=256, realtime_pacing=True, capture_output=True
        )

        # Wait for the background feeder to advance past frame 6_000 and isolate "corrupt".
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            if "corrupt" in mixer.feeder_errors:
                break
            time.sleep(0.01)

        assert "corrupt" in mixer.feeder_errors
        err = mixer.feeder_errors["corrupt"]
        assert isinstance(err, AudioProcessingError)
        assert "NaN or Inf" in str(err)
        assert mixer.last_feeder_error is err
        assert mixer.is_feeder_running is True

        corrupt_st = mixer.lane_state("corrupt")
        assert corrupt_st.faulted is True
        assert corrupt_st.fault_error is not None
        assert "NaN or Inf" in corrupt_st.fault_error
        assert corrupt_st.ring_available_frames == 0

        healthy_st = mixer.lane_state("healthy")
        assert healthy_st.faulted is False
        assert healthy_st.fault_error is None

        # Discard earlier capture, let healthy lane keep streaming for another ~150 ms,
        # and verify the feeder stays alive and feeds continuous finite 0.5 DC audio.
        _ = mixer.read_headless_capture(65_536)
        underruns_after_isolation = mixer.stats.underrun_count
        time.sleep(0.15)

        assert mixer.is_feeder_running is True
        post_capture = mixer.read_headless_capture(65_536)
        assert post_capture.shape[0] >= 2_048
        assert np.all(np.isfinite(post_capture))
        # Healthy lane continues streaming smoothly at 0.5 with zero new underruns.
        assert np.allclose(post_capture[-1_024:], 0.5, atol=1e-3)
        assert mixer.stats.underrun_count == underruns_after_isolation

        mixer.stop_headless_stream()
        mixer.stop_feeder()

    # Recorded feeder errors remain inspectable after mixer.close() and clear cleanly.
    assert "corrupt" in mixer.feeder_errors
    assert mixer.last_feeder_error is not None
    mixer.clear_feeder_errors()
    assert mixer.feeder_errors == {}
    assert mixer.last_feeder_error is None


def test_live_preview_seek_and_stretch_wrap_nonfinite_memmap_errors_consistently(
    tmp_path: Path,
) -> None:
    """LivePreviewStream, seek, update_lane_stretch, and background feeder wrap ValueError."""
    sr = 48_000
    corrupt_idx = 12_000
    bad_data = np.full((sr * 2, 2), 0.2, dtype=np.float32)
    bad_data[corrupt_idx, 0] = float("nan")
    bad_path = _write_raw_corrupt_memmap(tmp_path / "preview_late_nan.f32", bad_data)
    good_data = np.full((sr * 2, 2), 0.4, dtype=np.float32)
    good_path = write_stem_memmap(tmp_path / "good_companion.f32", good_data)

    # 1. Direct LivePreviewStream.seek & read_frames wrap C++ ValueError into AudioProcessingError.
    mm = open_stem_memmap(bad_path, channels=2)
    ps = LivePreviewStream(
        mm,
        sr,
        source_in_frame=0,
        source_out_frame=len(mm),
        timeline_offset_frames=0,
        time_map=(),
        pitch_shift=PitchShiftSpec(semitone_interval=2),
    )
    with pytest.raises(AudioProcessingError, match="NaN or Inf"):
        ps.seek(corrupt_idx)

    ps.seek(0)

    def _drain_preview() -> None:
        for pos in range(0, sr, 512):
            _ = ps.read_frames(pos, 512)

    with pytest.raises(AudioProcessingError, match="NaN or Inf"):
        _drain_preview()

    # 2. MashupMixer.seek onto corrupt frame raises AudioProcessingError while still priming
    #    healthy sibling lanes so they remain aligned and never starve.
    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096, smoothing_ms=5.0) as mixer:
        mixer.add_lane("bad", bad_path, stem_kind=StemKind.OTHER)
        mixer.add_lane("good", good_path, stem_kind=StemKind.OTHER)
        mixer.play()

        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.seek(corrupt_idx)

        # Sibling lane "good" was primed at seek_gen and renders 0.4 cleanly while "bad"
        # stays silent (stale seek_gen in C++) and raises AudioProcessingError on step_feeder.
        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.step_feeder(max_chunks_per_lane=4)
        blk = mixer.render_block(512)
        assert np.all(np.isfinite(blk))
        # Immediately after seek, only "good" (0.4) plays (LR4 DC settles to 0.4 within ~100 frames)
        assert np.allclose(blk[-128:], 0.4, atol=1e-3)

    # 3. update_lane_stretch hitting NaN at current playhead wraps into AudioProcessingError and
    #    rolls back lane revision and stretch_mode cleanly.
    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("bad", bad_path, stem_kind=StemKind.OTHER)
        mixer.play()
        # Seek just before corrupt_idx so unstretched prefill [10_500, 11_524) is clean, while
        # presetCheaper outputSeek pre-roll (~6_240 frames) reaches past frame 12_000.
        mixer.seek(10_500)
        st_before = mixer.lane_state("bad")
        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.update_lane_stretch(
                "bad",
                pitch_shift=PitchShiftSpec(semitone_interval=2),
                trigger_offline_render=False,
            )
        st_after = mixer.lane_state("bad")
        assert st_after.render_revision == st_before.render_revision
        assert st_after.stretch_mode is st_before.stretch_mode

    # 4. Background feeder isolates a live-preview stretched lane that hits late NaN while keeping
    #    a healthy companion lane running uninterrupted.
    with MashupMixer(
        sample_rate_hz=sr,
        ring_buffer_frames=4_096,
        smoothing_ms=5.0,
        feeder_chunk_frames=512,
        feeder_poll_interval_s=0.001,
    ) as mixer:
        mixer.add_lane(
            "bad_stretched",
            bad_path,
            stem_kind=StemKind.OTHER,
            pitch_shift=PitchShiftSpec(semitone_interval=2),
            auto_offline_render=False,
        )
        mixer.add_lane("good", good_path, stem_kind=StemKind.OTHER)
        mixer.play()
        mixer.start_feeder()
        mixer.start_headless_stream(
            frames_per_buffer=256, realtime_pacing=True, capture_output=True
        )

        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            if "bad_stretched" in mixer.feeder_errors:
                break
            time.sleep(0.01)

        assert "bad_stretched" in mixer.feeder_errors
        assert mixer.lane_state("bad_stretched").faulted is True
        assert mixer.is_feeder_running is True

        _ = mixer.read_headless_capture(65_536)
        time.sleep(0.12)
        post = mixer.read_headless_capture(65_536)
        assert post.shape[0] >= 1_024
        assert np.all(np.isfinite(post))
        assert np.allclose(post[-512:], 0.4, atol=1e-3)

        mixer.stop_headless_stream()
        mixer.stop_feeder()


def test_offline_cache_prunes_superseded_files_and_tolerates_unlink_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Superseded offline_slot*.f32 cache files are pruned while active/external files survive."""
    sr = 48_000
    tone = _make_sine_stereo(440.0, sr, sr, amplitude=0.4)
    cache_dir = tmp_path / "offline_prune_cache"
    external_path = write_stem_memmap(
        tmp_path / "user_external.f32",
        _make_sine_stereo(660.0, sr, sr, amplitude=0.4),
    )

    with MashupMixer(
        sample_rate_hz=sr,
        ring_buffer_frames=4_096,
        cache_dir=cache_dir,
    ) as mixer:
        mixer.add_lane("lead", tone, stem_kind=StemKind.OTHER)
        mixer.play()

        # Revision 2 offline render creates 1 active cache file.
        mixer.update_lane_stretch("lead", pitch_shift=PitchShiftSpec(semitone_interval=1))
        assert mixer.wait_for_offline_render("lead", timeout_s=20.0) is True
        rev2_files = list(cache_dir.glob("offline_slot*.f32"))
        assert len(rev2_files) == 1
        rev2_file = rev2_files[0]

        # Revision 3 offline render supersedes rev 2 -> rev 2 pruned, only rev 3 remains.
        mixer.update_lane_stretch("lead", pitch_shift=PitchShiftSpec(semitone_interval=2))
        assert mixer.wait_for_offline_render("lead", timeout_s=20.0) is True
        rev3_files = list(cache_dir.glob("offline_slot*.f32"))
        assert len(rev3_files) == 1
        rev3_file = rev3_files[0]
        assert rev3_file != rev2_file
        assert not rev2_file.exists()

        # Swapping to an external user-supplied Path prunes rev 3 (owned) while preserving the
        # external user file across subsequent swaps.
        mixer.swap_lane_offline_buffer("lead", external_path)
        assert not rev3_file.exists()
        assert external_path.exists()

        mixer.update_lane_stretch("lead", pitch_shift=PitchShiftSpec(semitone_interval=3))
        assert mixer.wait_for_offline_render("lead", timeout_s=20.0) is True
        assert external_path.exists(), "External caller file must never be pruned."
        rev4_files = list(cache_dir.glob("offline_slot*.f32"))
        assert len(rev4_files) == 1
        rev4_file = rev4_files[0]

        # Simulate Windows mmap PermissionError/OSError on unlink -> swap still succeeds cleanly.
        orig_unlink = type(rev4_file).unlink

        def _failing_unlink(self: Path, missing_ok: bool = False) -> None:
            if self == rev4_file:
                raise PermissionError("simulated Windows mmap lock")
            orig_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(type(rev4_file), "unlink", _failing_unlink)
        mixer.update_lane_stretch("lead", pitch_shift=PitchShiftSpec(semitone_interval=4))
        assert mixer.wait_for_offline_render("lead", timeout_s=20.0) is True
        assert mixer.lane_state("lead").stretch_mode is StretchQualityMode.OFFLINE_MASTER
        # rev4_file remained because unlink raised PermissionError, and rev5 was created cleanly.
        assert rev4_file.exists()
        assert len(list(cache_dir.glob("offline_slot*.f32"))) == 2

        # Removing a lane prunes its owned offline cache file cleanly.
        rev5_files = [p for p in cache_dir.glob("offline_slot*.f32") if p != rev4_file]
        assert len(rev5_files) == 1
        rev5_file = rev5_files[0]
        mixer.remove_lane("lead")
        assert not rev5_file.exists()


def test_swap_offline_buffer_memmap_laziness_nonfinite_materialization_and_no_warnings(
    tmp_path: Path,
) -> None:
    """swap_lane_offline_buffer keeps 1D memmap lazy and rejects late NaN in RAM-copied views."""
    sr = 48_000
    clean = np.full((sr, 2), 0.2, dtype=np.float32)

    # 1D float32 memmap with late NaN stays lazy (zero-copy np.memmap) in swap_lane_offline_buffer
    mono_bad = np.full(sr, 0.25, dtype=np.float32)
    mono_bad[20_000] = float("nan")
    mono_path = tmp_path / "mono_late_nan.f32"
    mono_path.write_bytes(mono_bad.tobytes())
    mm_mono = open_stem_memmap(mono_path, channels=1)

    # float64 memmap and strided non-contiguous memmap view must copy to RAM and eagerly reject NaN
    f64_bad = np.full((sr, 2), 0.25, dtype=np.float64)
    f64_bad[20_000, 0] = float("nan")
    f64_path = tmp_path / "f64_late_nan.f64"
    f64_path.write_bytes(f64_bad.tobytes())
    mm_f64 = np.memmap(f64_path, dtype=np.float64, mode="r", shape=(sr, 2))

    st_bad = np.full((sr * 2, 2), 0.25, dtype=np.float32)
    st_bad[40_000, 1] = float("-inf")
    st_path = _write_raw_corrupt_memmap(tmp_path / "stride_late_inf.f32", st_bad)
    mm_stride = open_stem_memmap(st_path, channels=2)[::2]

    f64_overflow = np.full((sr, 2), 0.25, dtype=np.float64)
    f64_overflow[20_000, 1] = 1e40

    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("a", clean, stem_kind=StemKind.OTHER)

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            with pytest.raises(AudioProcessingError, match="NaN or Inf"):
                mixer.add_lane("ov", cast("NDArray[np.float32]", f64_overflow))
            with pytest.raises(AudioProcessingError, match="NaN or Inf"):
                mixer.swap_lane_offline_buffer("a", cast("NDArray[np.float32]", f64_overflow))
        assert not [w for w in caught_warnings if issubclass(w.category, RuntimeWarning)]

        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.swap_lane_offline_buffer("a", cast("NDArray[np.float32]", mm_f64))
        with pytest.raises(AudioProcessingError, match="NaN or Inf"):
            mixer.swap_lane_offline_buffer("a", mm_stride)

        mixer.swap_lane_offline_buffer("a", mm_mono)
        assert isinstance(mixer._lanes["a"].offline_audio, np.memmap)


def test_faulted_lane_lifecycle_readd_vocal_sidechain_release_and_step_feeder_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Faulted lanes release vocal sidechain, reject mutations, clear stale errors on re-add."""
    sr = 48_000
    bad_vox = _make_sine_stereo(650.0, sr * 3, sr, amplitude=0.35)
    bad_vox[6_000, 0] = float("nan")
    bad_vox_path = _write_raw_corrupt_memmap(tmp_path / "bad_vox.f32", bad_vox)
    good_inst_path = write_stem_memmap(
        tmp_path / "good_inst.f32",
        _make_sine_stereo(316.0, sr * 3, sr, amplitude=0.3),
    )

    with MashupMixer(
        sample_rate_hz=sr,
        ring_buffer_frames=4_096,
        smoothing_ms=5.0,
        feeder_chunk_frames=512,
        feeder_poll_interval_s=0.001,
    ) as mixer:
        mixer.add_lane("vox", bad_vox_path, stem_kind=StemKind.LEAD_VOCALS)
        mixer.add_lane(
            "inst",
            good_inst_path,
            stem_kind=StemKind.OTHER,
            isolator=IsolatorSettings(vocal_pocket_carve_db=-6.0),
        )
        mixer.play()
        mixer.start_feeder()
        mixer.start_headless_stream(
            frames_per_buffer=256, realtime_pacing=True, capture_output=True
        )

        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            if "vox" in mixer.feeder_errors:
                break
            time.sleep(0.01)

        assert "vox" in mixer.feeder_errors
        assert mixer.lane_state("vox").faulted is True
        assert mixer.is_feeder_running is True

        # Faulted lane rejects stretch/swap updates, returns False from wait_for_offline_render,
        # and cannot reactivate or hijack solo via update_lane_dsp.
        with pytest.raises(AudioProcessingError, match="faulted lane"):
            mixer.update_lane_stretch("vox", pitch_shift=PitchShiftSpec(semitone_interval=1))
        with pytest.raises(AudioProcessingError, match="faulted lane"):
            mixer.swap_lane_offline_buffer("vox", good_inst_path)
        assert mixer.wait_for_offline_render("vox", timeout_s=0.5) is False
        mixer.update_lane_dsp("vox", solo=True, muted=False, gain_db=0.0)

        # Vocal sidechain decays back to 0 once faulted vocal lane is deactivated.
        time.sleep(0.25)
        assert mixer.stats.vocal_presence < 0.02

        mixer.stop_headless_stream()
        mixer.stop_feeder()

        # Removing faulted lane and re-adding a healthy lane with the same ID clears stale error.
        mixer.remove_lane("vox")
        mixer.add_lane("vox", good_inst_path, stem_kind=StemKind.LEAD_VOCALS)
        assert "vox" not in mixer.feeder_errors
        assert mixer.lane_state("vox").faulted is False

    # Synchronous step_feeder wraps OSError into AudioProcessingError while still feeding siblings.
    clean_a = np.full((sr, 2), 0.25, dtype=np.float32)
    clean_b = np.full((sr, 2), 0.5, dtype=np.float32)
    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096, feeder_chunk_frames=512) as m2:
        m2.add_lane("a", clean_a)
        m2.add_lane("b", clean_b)
        m2.play()
        # Drain enough frames so both rings have >= feeder_chunk_frames write space
        _ = m2.render_block(1_024)
        orig_read = m2._read_lane_audio_locked

        def _oserror_for_a(
            lane: _ManagedLane,
            timeline_frame: int,
            num_frames: int,
        ) -> NDArray[np.float32]:
            if lane.lane_id == "a":
                raise OSError("simulated disk read error")
            return orig_read(lane, timeline_frame, num_frames)

        monkeypatch.setattr(m2, "_read_lane_audio_locked", _oserror_for_a)
        b_avail_before = m2.lane_state("b").ring_available_frames
        with pytest.raises(AudioProcessingError, match="Feeder I/O failed"):
            m2.step_feeder(max_chunks_per_lane=4)
        # Sibling lane "b" was still refilled despite lane "a" hitting OSError!
        assert m2.lane_state("b").ring_available_frames > b_avail_before


def test_update_lane_offset_preserves_pending_stretch_swap_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repositioning a lane while a stretch source-reset is queued must preserve swap_count."""

    class _DeferSwapProxy:
        def __init__(self, real: _rt_audio.RealtimeMixerEngine) -> None:
            self._real = real
            self.defer = True

        def __getattr__(self, name: str) -> object:
            return getattr(self._real, name)

        def swap_lane_ring_source(
            self,
            lane_index: int,
            prefill_audio: NDArray[np.float32],
            start_timeline_frame: int,
            is_offline_master: bool = True,
            expected_seek_generation: int | None = None,
        ) -> tuple[bool, int, int]:
            if self.defer:
                gen = self._real.lane_source_info(lane_index)["producer_source_generation"]
                return (False, 0, gen)
            return self._real.swap_lane_ring_source(
                lane_index,
                prefill_audio,
                start_timeline_frame,
                is_offline_master,
                expected_seek_generation,
            )

    sr = 48_000
    audio = np.full((sr, 2), 0.2, dtype=np.float32)
    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096, feeder_chunk_frames=512) as mixer:
        mixer.add_lane("lane-1", audio, stem_kind=StemKind.OTHER, auto_offline_render=False)
        before_swaps = mixer.lane_state("lane-1").swap_count

        proxy = _DeferSwapProxy(mixer._engine)
        monkeypatch.setattr(mixer, "_engine", proxy)
        mixer.update_lane_stretch(
            "lane-1",
            pitch_shift=PitchShiftSpec(semitone_interval=2),
            trigger_offline_render=False,
        )
        lane = mixer._lanes["lane-1"]
        assert lane.pending_source_reset is True
        assert lane.pending_source_reset_counts_swap is True

        # Moving the lane before the feeder retries MUST NOT clear pending_source_reset_counts_swap
        mixer.update_lane_offset("lane-1", 4_096)
        assert lane.timeline_offset_frames == 4_096
        assert lane.pending_source_reset is True
        assert lane.pending_source_reset_counts_swap is True

        # Once the C++ ring accepts the swap, swap_count increments cleanly
        proxy.defer = False
        mixer.step_feeder(max_chunks_per_lane=2)
        updated_lane = mixer._lanes["lane-1"]
        assert updated_lane.pending_source_reset is False
        assert updated_lane.pending_source_reset_counts_swap is False
        assert mixer.lane_state("lane-1").swap_count == before_swaps + 1


def test_cpp_underrun_skips_missed_frames_preserving_inter_stem_sample_alignment() -> None:
    """P1-2: After a ring underrun, missed frames are skipped so sibling stems stay phase-locked."""
    sr = 48_000
    block = 256
    engine = _rt_audio.RealtimeMixerEngine(
        sample_rate_hz=sr,
        max_lanes=4,
        ring_buffer_frames=4_096,
    )
    engine.configure_lane(0, active=True, gain_db=0.0, is_vocal_sidechain=False)
    engine.configure_lane(1, active=True, gain_db=0.0, is_vocal_sidechain=False)

    # Identical linear ramp signal on both lanes; lane 1 has inverted sign so perfect alignment
    # cancels to 0.0 when summed (whereas a 256-frame drift leaves a permanent ~0.05 DC offset!).
    total = block * 16
    ramp = np.linspace(0.1, 0.9, total, dtype=np.float32)
    sig_a = np.ascontiguousarray(np.column_stack([ramp, ramp]), dtype=np.float32)
    sig_b = -sig_a

    # Prefill lane 0 with all 16 blocks, but starve lane 1 to only 1 block so block 1 underruns!
    assert engine.push_lane_frames(0, sig_a) == total
    assert engine.push_lane_frames(1, sig_b[:block]) == block
    engine.set_playing(True)

    # Block 0: both lanes aligned -> cancels to 0
    out0 = engine.render_callback_block(block)
    np.testing.assert_allclose(out0, 0.0, atol=1e-5)

    # Block 1: lane 1 underruns (misses `block` frames)
    out1 = engine.render_callback_block(block)
    assert engine.telemetry()["underrun_count"] >= 1
    assert float(np.max(np.abs(out1))) > 0.05

    # Now feed remaining frames of lane 1 starting right after block 0 (frames [block : total]).
    # Because _rt_audio.cpp recorded `pending_skip_frames += block`, block 1 of sig_b is skipped
    # and block 2+ align sample-exactly with lane 0; after the LR4 crossover transient settles,
    # the two opposite-phase ramps cancel back to < 1e-4 (no permanent 0.05 drift!).
    assert engine.push_lane_frames(1, sig_b[block:]) == total - block
    blocks_after = [engine.render_callback_block(block) for _ in range(10)]
    np.testing.assert_allclose(blocks_after[-1], 0.0, atol=1e-4)


def test_cpp_swap_crossfade_waits_for_pending_lead_in_without_silence_dip() -> None:
    """P1-2: Swapping with a future start_timeline_frame must play old ring until lead-in ends."""
    sr = 48_000
    block = 256
    engine = _rt_audio.RealtimeMixerEngine(
        sample_rate_hz=sr,
        max_lanes=2,
        ring_buffer_frames=8_192,
    )
    engine.configure_lane(0, active=True, gain_db=0.0, is_vocal_sidechain=False)
    old_audio = np.full((block * 20, 2), 0.5, dtype=np.float32)
    new_audio = np.full((block * 12, 2), 0.5, dtype=np.float32)
    assert engine.push_lane_frames(0, old_audio) == block * 20
    engine.set_playing(True)

    # Warm up the LR4 3-band crossover to steady-state DC (8 blocks = 2048 frames)
    warmup = np.vstack([engine.render_callback_block(block) for _ in range(8)])
    np.testing.assert_allclose(warmup[-64:], 0.5, atol=5e-4)

    # Schedule swap starting 2 blocks in the future (start_timeline_frame = block * 10)
    swapped, _, _ = engine.swap_lane_ring_source(0, new_audio, block * 10, True, None)
    assert swapped is True

    # Render 5 blocks across the lead-in boundary and crossfade window.
    # Because old_audio == new_audio == 0.5, ANY premature crossfade to silence during lead-in
    # would dip toward 0.0 and then hard-step back to 0.5!
    rendered = np.vstack([engine.render_callback_block(block) for _ in range(5)])
    assert float(np.min(rendered)) > 0.498
    assert float(np.max(rendered)) < 0.502


def test_mixer_32_lanes_mmap_cleanup_cache_reuse_and_offline_error_surfacing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-6 & P1-14: 32-lane cap, safe mmap close, cache cleanup/reuse, and error surfacing."""
    import mashup_studio.mixer as mixer_mod

    sr = 48_000
    tone = np.full((sr // 2, 2), 0.05, dtype=np.float32)

    # 1. Default max_lanes == 32 supports > 16 concurrent lanes
    with MashupMixer(sample_rate_hz=sr) as m32:
        assert m32.max_lanes == 32
        for idx in range(20):
            m32.add_lane(
                f"lane-{idx}",
                tone,
                stem_kind=StemKind.OTHER,
                auto_offline_render=False,
            )
        assert len(m32.lane_ids) == 20

    # 2. Ephemeral cache cleanup on close() vs deterministic persistent_cache reuse
    ephemeral_dir = tmp_path / "ephemeral_cache"
    with MashupMixer(
        sample_rate_hz=sr,
        cache_dir=ephemeral_dir,
        persistent_cache=False,
    ) as m_eph:
        m_eph.add_lane(
            "stretch-eph",
            tone,
            stem_kind=StemKind.OTHER,
            pitch_shift=PitchShiftSpec(semitone_interval=2),
            auto_offline_render=True,
        )
        assert m_eph.wait_for_offline_render("stretch-eph", timeout_s=15.0) is True
        assert list(ephemeral_dir.glob("*.f32"))
    assert list(ephemeral_dir.glob("*.f32")) == []

    persist_dir = tmp_path / "persist_cache"
    with MashupMixer(
        sample_rate_hz=sr,
        cache_dir=persist_dir,
        persistent_cache=True,
    ) as m_p1:
        m_p1.add_lane(
            "stretch-p1",
            tone,
            stem_kind=StemKind.OTHER,
            pitch_shift=PitchShiftSpec(semitone_interval=2),
            auto_offline_render=True,
        )
        assert m_p1.wait_for_offline_render("stretch-p1", timeout_s=15.0) is True
        cached_files = list(persist_dir.glob("*.f32"))
        assert len(cached_files) == 1
        mtime_before = cached_files[0].stat().st_mtime_ns

    # Second mixer reuses the deterministic cache file without overwriting it
    with MashupMixer(
        sample_rate_hz=sr,
        cache_dir=persist_dir,
        persistent_cache=True,
    ) as m_p2:
        m_p2.add_lane(
            "stretch-p2",
            tone,
            stem_kind=StemKind.OTHER,
            pitch_shift=PitchShiftSpec(semitone_interval=2),
            auto_offline_render=True,
        )
        assert m_p2.wait_for_offline_render("stretch-p2", timeout_s=15.0) is True
        assert list(persist_dir.glob("*.f32")) == cached_files
        assert cached_files[0].stat().st_mtime_ns == mtime_before

    # 3. Safe deferred source_audio._mmap close when remove_lane() races in-flight offline stretch
    src_f32 = tmp_path / "memmap_src.f32"
    write_stem_memmap(src_f32, tone)
    release_evt = threading.Event()
    entered_evt = threading.Event()

    class _SlowStretcher:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process_offline(
            self,
            audio: NDArray[np.float32],
            sample_rate_hz: int,
            *,
            time_map: tuple[WarpAnchor, ...],
            pitch_shift: PitchShiftSpec,
        ) -> NDArray[np.float32]:
            del sample_rate_hz, time_map, pitch_shift
            entered_evt.set()
            release_evt.wait(timeout=5.0)
            # Touch source audio after remove_lane() was called — must NOT crash on closed mmap!
            return np.ascontiguousarray(audio * 0.5, dtype=np.float32)

    monkeypatch.setattr(mixer_mod, "SignalsmithStretcher", _SlowStretcher)
    with MashupMixer(
        sample_rate_hz=sr,
        cache_dir=tmp_path / "mmap_race_cache",
    ) as m_race:
        m_race.add_lane(
            "race-lane",
            src_f32,
            stem_kind=StemKind.OTHER,
            pitch_shift=PitchShiftSpec(semitone_interval=1),
            auto_offline_render=True,
        )
        raw_mmap = getattr(m_race._lanes["race-lane"].source_audio, "_mmap", None)
        assert raw_mmap is not None
        assert entered_evt.wait(timeout=5.0)
        fut = m_race._lanes["race-lane"].offline_future
        assert fut is not None
        # Remove lane mid-stretch: mmap must stay open until worker finishes, then close!
        m_race.remove_lane("race-lane")
        assert not raw_mmap.closed
        release_evt.set()
        fut.result(timeout=5.0)
        deadline = time.monotonic() + 2.0
        while not raw_mmap.closed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert raw_mmap.closed is True

    # 4. Offline stretch worker exception is recorded & surfaced via callback + telemetry
    class _FailingStretcher:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process_offline(
            self,
            audio: NDArray[np.float32],
            sample_rate_hz: int,
            *,
            time_map: tuple[WarpAnchor, ...],
            pitch_shift: PitchShiftSpec,
        ) -> NDArray[np.float32]:
            del audio, sample_rate_hz, time_map, pitch_shift
            raise AudioProcessingError("synthetic offline stretch failure")

    monkeypatch.setattr(mixer_mod, "SignalsmithStretcher", _FailingStretcher)
    reported_errors: list[tuple[str, AudioProcessingError]] = []
    with MashupMixer(
        sample_rate_hz=sr,
        cache_dir=tmp_path / "fail_cache",
        on_offline_render_error=lambda cid, err: reported_errors.append((cid, err)),
    ) as m_fail:
        m_fail.add_lane(
            "bad-lane",
            tone,
            stem_kind=StemKind.OTHER,
            pitch_shift=PitchShiftSpec(semitone_interval=3),
            auto_offline_render=True,
        )
        assert m_fail.wait_for_offline_render("bad-lane", timeout_s=5.0) is False
        st = m_fail.lane_state("bad-lane")
        assert st.offline_render_error is not None
        assert "synthetic offline stretch failure" in st.offline_render_error
        assert m_fail.stats.offline_render_error_count == 1
        assert m_fail.last_offline_render_error is not None
        assert len(reported_errors) == 1
        assert reported_errors[0][0] == "bad-lane"


def test_peek_lane_window_bounded_and_remove_lane_waits_for_all_inflight_futures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """peek_lane_window returns O(1) bounded slices; remove_lane waits for ALL in-flight futures."""
    import mashup_studio.mixer as mixer_mod

    sr = 48_000
    t = np.arange(sr, dtype=np.float64) / float(sr)
    tone = np.column_stack(
        [
            (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
            (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
        ]
    )
    src_f32 = write_stem_memmap(tmp_path / "multi_fut.f32", tone)

    # 1. peek_lane_window returns strictly bounded 256-frame slice
    with MashupMixer(sample_rate_hz=sr) as m:
        m.add_lane("peek-lane", tone, stem_kind=StemKind.OTHER, timeline_offset_frames=1_000)
        assert m.peek_lane_window("peek-lane", 500, 256) is None
        win = m.peek_lane_window("peek-lane", 1_100, 256)
        assert win is not None
        assert win.shape == (256, 2)
        assert np.allclose(win, tone[100:356], atol=1e-6)
        assert m.peek_lane_window("peek-lane", 1_000 + sr + 10, 256) is None

    # 2. Two overlapping offline workers: future 1 stays blocked AFTER future 2 completes.
    # remove_lane() MUST keep source_audio._mmap open until BOTH futures finish!
    f1_entered = threading.Event()
    f1_release = threading.Event()
    f2_done = threading.Event()
    call_counter = [0]
    counter_lock = threading.Lock()

    class _StaggeredStretcher:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process_offline(
            self,
            audio: NDArray[np.float32],
            sample_rate_hz: int,
            *,
            time_map: tuple[WarpAnchor, ...],
            pitch_shift: PitchShiftSpec,
        ) -> NDArray[np.float32]:
            del sample_rate_hz, time_map, pitch_shift
            with counter_lock:
                call_counter[0] += 1
                idx = call_counter[0]
            if idx == 1:
                f1_entered.set()
                f1_release.wait(timeout=5.0)
            else:
                f2_done.set()
            return np.ascontiguousarray(audio * 0.5, dtype=np.float32)

    monkeypatch.setattr(mixer_mod, "SignalsmithStretcher", _StaggeredStretcher)
    with MashupMixer(
        sample_rate_hz=sr,
        offline_workers=2,
        cache_dir=tmp_path / "stagger_cache",
    ) as m2:
        m2.add_lane(
            "stagger-lane",
            src_f32,
            stem_kind=StemKind.OTHER,
            pitch_shift=PitchShiftSpec(semitone_interval=1),
            auto_offline_render=True,
        )
        lane = m2._lanes["stagger-lane"]
        raw_mmap = getattr(lane.source_audio, "_mmap", None)
        assert raw_mmap is not None
        assert f1_entered.wait(timeout=5.0)
        fut1 = lane.offline_future
        assert fut1 is not None

        # Dispatch second stretch that finishes BEFORE fut1!
        m2.update_lane_stretch(
            "stagger-lane",
            pitch_shift=PitchShiftSpec(semitone_interval=2),
            trigger_offline_render=True,
        )
        fut2 = lane.offline_future
        assert fut2 is not None
        assert fut2 is not fut1
        fut2.result(timeout=5.0)
        assert f2_done.is_set()

        # Remove lane while fut1 is STILL running: mmap MUST remain open until fut1 completes!
        m2.remove_lane("stagger-lane")
        assert not raw_mmap.closed

        f1_release.set()
        fut1.result(timeout=5.0)
        deadline = time.monotonic() + 2.0
        while not raw_mmap.closed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert raw_mmap.closed is True


def test_persistent_cache_fingerprint_distinguishes_silence_padded_in_memory_buffers(
    tmp_path: Path,
) -> None:
    """Full-slice fingerprinting prevents silence-padded 440 Hz vs 880 Hz cache collisions."""
    sr = 48_000
    n_frames = sr  # 48_000 > 16_384 (where head/mid/tail sampling collided on silence!)
    t = np.arange(9_000, dtype=np.float64) / float(sr)

    buf_a = np.zeros((n_frames, 2), dtype=np.float32)
    tone_a = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf_a[1_000:10_000, 0] = tone_a
    buf_a[1_000:10_000, 1] = tone_a

    buf_b = np.zeros((n_frames, 2), dtype=np.float32)
    tone_b = (0.5 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    buf_b[1_000:10_000, 0] = tone_b
    buf_b[1_000:10_000, 1] = tone_b

    # Direct fingerprint check (contiguous + non-contiguous strided views + C vs F memmap)
    fp_a = MashupMixer._fingerprint_source_slice(buf_a, 0, n_frames)
    fp_b = MashupMixer._fingerprint_source_slice(buf_b, 0, n_frames)
    assert fp_a != fp_b
    assert MashupMixer._fingerprint_source_slice(buf_a[::2], 0, n_frames // 2) != (
        MashupMixer._fingerprint_source_slice(buf_b[::2], 0, n_frames // 2)
    )
    order_file = tmp_path / "order_mm.f32"
    np.arange(2_000, dtype=np.float32).tofile(order_file)
    mm_c = np.memmap(order_file, dtype=np.float32, mode="r", shape=(1_000, 2), order="C")
    mm_f = np.memmap(order_file, dtype=np.float32, mode="r", shape=(1_000, 2), order="F")
    try:
        assert not np.array_equal(mm_c, mm_f)
        assert MashupMixer._fingerprint_source_slice(mm_c, 0, 1_000) != (
            MashupMixer._fingerprint_source_slice(mm_f, 0, 1_000)
        )
    finally:
        MashupMixer._close_memmap_handle(mm_c)
        MashupMixer._close_memmap_handle(mm_f)

    # End-to-end persistent_cache=True mixer check: Lane B must NOT serve Lane A's audio!
    cache_dir = tmp_path / "persistent_collision_cache"
    pitch = PitchShiftSpec(semitone_interval=2)
    with MashupMixer(
        sample_rate_hz=sr,
        ring_buffer_frames=4_096,
        cache_dir=cache_dir,
        persistent_cache=True,
    ) as mixer:
        mixer.add_lane("lane_a", buf_a, stem_kind=StemKind.OTHER, pitch_shift=pitch)
        assert mixer.wait_for_offline_render("lane_a", timeout_s=20.0) is True
        mixer.add_lane("lane_b", buf_b, stem_kind=StemKind.OTHER, pitch_shift=pitch)
        assert mixer.wait_for_offline_render("lane_b", timeout_s=20.0) is True

        cached_files = list(cache_dir.glob("offline_slot*.f32"))
        assert len(cached_files) == 2

        lane_a = mixer._lanes["lane_a"]
        lane_b = mixer._lanes["lane_b"]
        assert lane_a.offline_audio is not None
        assert lane_b.offline_audio is not None
        assert lane_a.offline_memmap_path != lane_b.offline_memmap_path

        expected_a = 440.0 * (2.0 ** (2.0 / 12.0))
        expected_b = 880.0 * (2.0 ** (2.0 / 12.0))
        measured_a = _estimate_peak_freq_hz(lane_a.offline_audio[2_000:9_000, 0], sr, expected_a)
        measured_b = _estimate_peak_freq_hz(lane_b.offline_audio[2_000:9_000, 0], sr, expected_b)
        assert abs(1200.0 * math.log2(measured_a / expected_a)) < 15.0
        assert abs(1200.0 * math.log2(measured_b / expected_b)) < 15.0


def test_ephemeral_cache_revision_scoped_toggle_and_windows_persistent_replace_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ephemeral paths are revision/nonce-scoped on (A)->(B)->(A); persistent handles replace."""
    import mashup_studio.mixer as mixer_mod

    sr = 48_000
    tone = _make_sine_stereo(440.0, sr // 2, sr, amplitude=0.4)

    # 1. Ephemeral (persistent_cache=False): toggling (A)->(B)->(A) yields distinct paths,
    #    and a slow stale revision A1 racing behind A2 must NEVER unlink A2's active file.
    eph_dir = tmp_path / "eph_toggle_cache"
    a1_entered = threading.Event()
    a1_release = threading.Event()
    call_idx = [0]
    call_lock = threading.Lock()

    class _RaceStretcher:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process_offline(
            self,
            audio: NDArray[np.float32],
            sample_rate_hz: int,
            *,
            time_map: tuple[WarpAnchor, ...],
            pitch_shift: PitchShiftSpec,
        ) -> NDArray[np.float32]:
            del sample_rate_hz, time_map
            with call_lock:
                call_idx[0] += 1
                n = call_idx[0]
            if n == 1:
                a1_entered.set()
                a1_release.wait(timeout=5.0)
            scale = np.float32(0.25 * (1 + abs(pitch_shift.semitone_interval)))
            return np.ascontiguousarray(audio * scale, dtype=np.float32)

    monkeypatch.setattr(mixer_mod, "SignalsmithStretcher", _RaceStretcher)
    pitch_a = PitchShiftSpec(semitone_interval=1)
    pitch_b = PitchShiftSpec(semitone_interval=2)

    with MashupMixer(
        sample_rate_hz=sr,
        cache_dir=eph_dir,
        persistent_cache=False,
        offline_workers=2,
    ) as mixer:
        mixer.add_lane("lead", tone, stem_kind=StemKind.OTHER, pitch_shift=pitch_a)
        assert a1_entered.wait(timeout=5.0)
        fut_a1 = mixer._lanes["lead"].offline_future
        assert fut_a1 is not None

        # Toggle to (B) and wait for completion
        mixer.update_lane_stretch("lead", pitch_shift=pitch_b, trigger_offline_render=True)
        assert mixer.wait_for_offline_render("lead", timeout_s=5.0) is True
        path_b = mixer._lanes["lead"].offline_memmap_path
        assert path_b is not None
        assert path_b.is_file()

        # Toggle back to (A): must get a brand-new revision/nonce path distinct from B and A1
        mixer.update_lane_stretch("lead", pitch_shift=pitch_a, trigger_offline_render=True)
        assert mixer.wait_for_offline_render("lead", timeout_s=5.0) is True
        path_a2 = mixer._lanes["lead"].offline_memmap_path
        assert path_a2 is not None
        assert path_a2.is_file()
        assert path_a2 != path_b
        assert not path_b.exists()

        # Release stale revision A1: it must not overwrite or unlink A2's active cache file!
        a1_release.set()
        fut_a1.result(timeout=5.0)
        assert path_a2.is_file()
        assert list(eph_dir.glob("offline_slot*.f32")) == [path_a2]

        # Another full (A)->(B)->(A) round verifies A3 != A2 even sequentially
        mixer.update_lane_stretch("lead", pitch_shift=pitch_b, trigger_offline_render=True)
        assert mixer.wait_for_offline_render("lead", timeout_s=5.0) is True
        mixer.update_lane_stretch("lead", pitch_shift=pitch_a, trigger_offline_render=True)
        assert mixer.wait_for_offline_render("lead", timeout_s=5.0) is True
        path_a3 = mixer._lanes["lead"].offline_memmap_path
        assert path_a3 is not None
        assert path_a3.is_file()
        assert path_a3 != path_a2
        assert f"_p{os.getpid()}_" in path_a3.name

    # 2. Persistent (persistent_cache=True): simulated Windows os.replace PermissionError
    #    on an already-existing valid persistent cache target reuses it cleanly without failing
    #    or unlinking the shared cache file.
    persist_dir = tmp_path / "persist_replace_conflict"
    both_entered = threading.Barrier(2, timeout=5.0)
    first_published = threading.Event()
    race_calls = [0]

    class _ConcurrentPersistentStretcher:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process_offline(
            self,
            audio: NDArray[np.float32],
            sample_rate_hz: int,
            *,
            time_map: tuple[WarpAnchor, ...],
            pitch_shift: PitchShiftSpec,
        ) -> NDArray[np.float32]:
            del sample_rate_hz, time_map, pitch_shift
            with call_lock:
                race_calls[0] += 1
                my_id = race_calls[0]
            # Both workers miss the initial is_file() check simultaneously
            both_entered.wait()
            if my_id == 2:
                assert first_published.wait(timeout=5.0)
            return np.ascontiguousarray(audio * 0.5, dtype=np.float32)

    orig_replace = os.replace
    replace_hits = [0]

    def _windows_conflict_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        dst_path = Path(dst)
        if dst_path.parent == persist_dir and dst_path.name.startswith("offline_slot_"):
            with call_lock:
                replace_hits[0] += 1
                hit = replace_hits[0]
            if hit == 1:
                orig_replace(src, dst)
                first_published.set()
                return
            raise PermissionError("simulated Windows mapped target lock on os.replace")
        orig_replace(src, dst)

    monkeypatch.setattr(mixer_mod, "SignalsmithStretcher", _ConcurrentPersistentStretcher)
    monkeypatch.setattr(os, "replace", _windows_conflict_replace)

    with MashupMixer(
        sample_rate_hz=sr,
        cache_dir=persist_dir,
        persistent_cache=True,
        offline_workers=2,
    ) as pmixer:
        pmixer.add_lane("p1", tone, stem_kind=StemKind.OTHER, pitch_shift=pitch_a)
        pmixer.add_lane("p2", tone, stem_kind=StemKind.OTHER, pitch_shift=pitch_a)
        assert pmixer.wait_for_offline_render("p1", timeout_s=5.0) is True
        assert pmixer.wait_for_offline_render("p2", timeout_s=5.0) is True
        assert pmixer.offline_render_errors == {}
        assert replace_hits[0] == 2
        cached = list(persist_dir.glob("offline_slot_*.f32"))
        assert len(cached) == 1
        assert cached[0].is_file()
        assert pmixer._lanes["p1"].offline_audio is not None
        assert pmixer._lanes["p2"].offline_audio is not None
        assert np.allclose(pmixer._lanes["p2"].offline_audio, tone * 0.5, atol=1e-5)
    # Shared persistent file survives mixer close
    assert len(list(persist_dir.glob("offline_slot_*.f32"))) == 1

    # 3. Persistent cache rejects truncated (wrong-length) or NaN-corrupted pre-existing
    #    files and re-renders cleanly; when os.replace raises PermissionError on a corrupt
    #    file, it propagates an error without unlinking the file or leaking temp files.
    monkeypatch.setattr(os, "replace", orig_replace)

    class _SimpleScaleStretcher:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def process_offline(
            self,
            audio: NDArray[np.float32],
            sample_rate_hz: int,
            *,
            time_map: tuple[WarpAnchor, ...],
            pitch_shift: PitchShiftSpec,
        ) -> NDArray[np.float32]:
            del sample_rate_hz, time_map, pitch_shift
            return np.ascontiguousarray(audio * 0.5, dtype=np.float32)

    monkeypatch.setattr(mixer_mod, "SignalsmithStretcher", _SimpleScaleStretcher)

    trunc_dir = tmp_path / "persist_truncated_recovery"
    with MashupMixer(sample_rate_hz=sr, cache_dir=trunc_dir, persistent_cache=True) as tmixer:
        fp = tmixer._fingerprint_source_slice(tone, 0, tone.shape[0])
        target_p = tmixer._compute_offline_cache_path(
            slot_index=0,
            revision=1,
            source_fingerprint=fp,
            source_in=0,
            source_out=tone.shape[0],
            sample_rate_hz=sr,
            time_map=(),
            pitch_shift=pitch_a,
        )
        assert target_p is not None
        trunc_dir.mkdir(parents=True, exist_ok=True)
        # Valid multiple of 8 bytes (2 frames), but wrong frame count for tone (sr // 2)!
        target_p.write_bytes(np.zeros((2, 2), dtype=np.float32).tobytes())
        tmixer.add_lane("t1", tone, stem_kind=StemKind.OTHER, pitch_shift=pitch_a)
        assert tmixer.wait_for_offline_render("t1", timeout_s=5.0) is True
        assert tmixer._lanes["t1"].offline_audio is not None
        assert tmixer._lanes["t1"].offline_audio.shape == tone.shape
        assert np.allclose(tmixer._lanes["t1"].offline_audio, tone * 0.5, atol=1e-5)

    nan_dir = tmp_path / "persist_nan_recovery"
    with MashupMixer(sample_rate_hz=sr, cache_dir=nan_dir, persistent_cache=True) as nmixer:
        fp = nmixer._fingerprint_source_slice(tone, 0, tone.shape[0])
        target_p = nmixer._compute_offline_cache_path(
            slot_index=0,
            revision=1,
            source_fingerprint=fp,
            source_in=0,
            source_out=tone.shape[0],
            sample_rate_hz=sr,
            time_map=(),
            pitch_shift=pitch_a,
        )
        assert target_p is not None
        nan_dir.mkdir(parents=True, exist_ok=True)
        target_p.write_bytes(np.full(tone.shape, np.nan, dtype=np.float32).tobytes())
        nmixer.add_lane("n1", tone, stem_kind=StemKind.OTHER, pitch_shift=pitch_a)
        assert nmixer.wait_for_offline_render("n1", timeout_s=5.0) is True
        assert nmixer._lanes["n1"].offline_audio is not None
        assert bool(np.all(np.isfinite(nmixer._lanes["n1"].offline_audio)))
        assert np.allclose(nmixer._lanes["n1"].offline_audio, tone * 0.5, atol=1e-5)

    corrupt_lock_dir = tmp_path / "persist_corrupt_perm"
    with MashupMixer(sample_rate_hz=sr, cache_dir=corrupt_lock_dir, persistent_cache=True) as cmix:
        fp = cmix._fingerprint_source_slice(tone, 0, tone.shape[0])
        target_p = cmix._compute_offline_cache_path(
            slot_index=0,
            revision=1,
            source_fingerprint=fp,
            source_in=0,
            source_out=tone.shape[0],
            sample_rate_hz=sr,
            time_map=(),
            pitch_shift=pitch_a,
        )
        assert target_p is not None
        corrupt_lock_dir.mkdir(parents=True, exist_ok=True)
        target_p.write_bytes(np.full(tone.shape, np.nan, dtype=np.float32).tobytes())

        def _always_perm_err(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            if Path(dst) == target_p:
                raise PermissionError("locked corrupt persistent target")
            orig_replace(src, dst)

        monkeypatch.setattr(os, "replace", _always_perm_err)
        cmix.add_lane("c1", tone, stem_kind=StemKind.OTHER, pitch_shift=pitch_a)
        assert cmix.wait_for_offline_render("c1", timeout_s=5.0) is False
        assert "c1" in cmix.offline_render_errors
        assert target_p.is_file()
        assert list(corrupt_lock_dir.glob("*.tmp")) == []


def test_goal2_slice_a_ring_overflow_slot_recycle_and_validation_fixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression suite for C1 heap overflow, H1 recycled-slot race, M1 hash skip, M6, and L4."""
    from typing import Any

    sr = 48_000

    # C1: 64-bit integer wraparound in PySpscRingBuffer::pop and read_headless_capture
    ring = _rt_audio.SpscRingBuffer(256)
    payload = np.full((64, 2), 0.25, dtype=np.float32)
    assert ring.push(payload) == 64
    popped = ring.pop((1 << 63) + 1)
    assert popped.shape == (64, 2)
    assert np.allclose(popped, 0.25)

    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=2_048) as mixer:
        mixer.add_lane("t", np.full((sr, 2), 0.2, dtype=np.float32))
        mixer.play()
        mixer.step_feeder(max_chunks_per_lane=4)
        mixer.start_headless_stream(
            frames_per_buffer=256, realtime_pacing=False, capture_output=True
        )
        time.sleep(0.02)
        captured = mixer.read_headless_capture((1 << 63) + 1)
        mixer.stop_headless_stream()
        assert captured.ndim == 2
        assert captured.shape[1] == 2
        assert captured.shape[0] <= 65_536

    # H1: Removing active lane & immediately reusing slot mid-playback must not leak or double-skip
    a_sig = np.full((sr * 2, 2), 0.25, dtype=np.float32)
    ramp = np.linspace(0.5, 1.0, sr * 2, dtype=np.float32)
    b_sig = np.ascontiguousarray(np.column_stack((ramp, ramp)), dtype=np.float32)
    with MashupMixer(sample_rate_hz=sr, max_lanes=1, ring_buffer_frames=4_096) as mixer:
        mixer.add_lane("lane-a", a_sig)
        mixer.play()
        mixer.step_feeder(max_chunks_per_lane=4)
        _ = mixer.render_block(512)
        # Deactivate lane-a and simulate an audio callback firing while lane-b's new ring is
        # swapped BEFORE lane_generation increments (the exact race condition in H1).
        mixer.engine.configure_lane(0, active=False)
        swapped, _, _ = mixer.engine.swap_lane_ring_source(
            0, b_sig[512 : 512 + 2_048].copy(), 512, True, mixer.engine.seek_generation
        )
        assert swapped is True
        # Fade-out callback must NOT adopt b_sig (0.5+) during lane-a's (0.25) fade-out!
        fade_blk = mixer.render_block(256)
        assert float(np.max(np.abs(fade_blk))) <= 0.30

        # Now activate lane-b cleanly on slot 0 and verify it was NOT double-skipped!
        mixer.engine.configure_lane(0, active=True, reset_dsp=True)
        blk_b = mixer.render_block(512)
        # Lane B should be aligned at playhead 768 (after fade_blk), NOT double-skipped past 1024
        assert float(blk_b[-1, 0]) > 0.45

    # M1: _fingerprint_source_slice must NOT run when cache_dir=None
    with MashupMixer(sample_rate_hz=sr, cache_dir=None) as mixer:
        fp_calls = 0

        def _spy_fp(*args: object, **kwargs: object) -> str:
            nonlocal fp_calls
            fp_calls += 1
            return "deadbeef"

        monkeypatch.setattr(mixer, "_fingerprint_source_slice", _spy_fp)
        mixer.add_lane(
            "stretched",
            np.zeros((sr // 4, 2), dtype=np.float32),
            pitch_shift=PitchShiftSpec(semitone_interval=2),
        )
        assert mixer.wait_for_offline_render("stretched", timeout_s=5.0) is True
        assert fp_calls == 0

    # M6: Strict int/float validation rejects floats for ints and strings for floats
    bad_val: Any = 1.5
    with pytest.raises(ContractValidationError, match="offline_workers"):
        MashupMixer(sample_rate_hz=sr, offline_workers=bad_val)
    with pytest.raises(ContractValidationError, match="feeder_chunk_frames"):
        MashupMixer(sample_rate_hz=sr, feeder_chunk_frames=bad_val)
    bad_str: Any = "0.0"
    with pytest.raises(ContractValidationError, match="feeder_poll_interval_s"):
        MashupMixer(sample_rate_hz=sr, feeder_poll_interval_s=bad_str)
    with MashupMixer(sample_rate_hz=sr) as mixer:
        with pytest.raises(ContractValidationError, match="master_gain_db"):
            mixer.set_master_gain_db(bad_str)
        with pytest.raises(ContractValidationError, match="source frame range"):
            mixer.add_lane("f", np.zeros((100, 2), dtype=np.float32), source_in_frame=bad_val)
        with pytest.raises(ContractValidationError, match="max_frames"):
            mixer.read_headless_capture(-1)

    # L4: Unexpected exception in one lane faults only that lane without killing feeder
    with MashupMixer(sample_rate_hz=sr) as mixer:
        mixer.add_lane("bad", np.full((sr, 2), 0.1, dtype=np.float32))
        mixer.add_lane("good", np.full((sr, 2), 0.4, dtype=np.float32))
        orig_step = mixer._step_lane_locked

        def _fault_bad(lane: _ManagedLane, max_chunks: int) -> int:
            if lane.lane_id == "bad":
                raise TypeError("simulated unexpected lane error")
            return orig_step(lane, max_chunks)

        monkeypatch.setattr(mixer, "_step_lane_locked", _fault_bad)
        mixer._step_lanes_for_background_feeder(max_chunks_per_lane=2)
        assert "bad" in mixer.feeder_errors
        assert "good" not in mixer.feeder_errors

    # Pass-2 #5 & #12: update_lane_stretch vs close() stays safe; mono export returns 2ch stereo
    with MashupMixer(sample_rate_hz=sr) as mixer:
        mono_1d = np.full(4_096, 0.3, dtype=np.float32)
        mixer.add_lane("mono-exp", mono_1d, auto_offline_render=False)
        mixer.swap_lane_offline_buffer("mono-exp", mono_1d)
        exp_buf = mixer.get_lane_audio_for_export("mono-exp")
        assert exp_buf is not None
        assert exp_buf.shape == (4_096, 2)
        clip_ref = StemClip("mono-exp", "t1", StemKind.OTHER, 4_096)
        clip_res = mixer.get_lane_audio_slice_for_clip(clip_ref)
        assert clip_res is not None
        assert clip_res[0].shape == (4_096, 2)

        # Simulate close() racing right after _get_lane() before lane.lock in update_lane_stretch()
        orig_get_lane = mixer._get_lane

        def _close_on_get(lid: str) -> _ManagedLane:
            lane_obj = orig_get_lane(lid)
            mixer.close()
            return lane_obj

        monkeypatch.setattr(mixer, "_get_lane", _close_on_get)
        with pytest.raises(AudioProcessingError, match="closed"):
            mixer.update_lane_stretch("mono-exp", pitch_shift=PitchShiftSpec(semitone_interval=1))


def test_pass3_concurrent_close_guards_swap_wait_and_remove_lane(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass-3 #8: swap_lane_offline_buffer, wait_for_offline_render, remove_lane guard _closed."""
    sr = 48_000
    clean = np.full((4_096, 2), 0.25, dtype=np.float32)
    mm_path = write_stem_memmap(tmp_path / "swap_close_guard.f32", clean)

    # 1. swap_lane_offline_buffer racing mid-close (self._closed=True before lane.removed=True)
    with MashupMixer(sample_rate_hz=sr) as mixer:
        mixer.add_lane("a", clean, auto_offline_render=False)
        orig_get_lane = mixer._get_lane

        def _mark_closed_on_get(lid: str) -> _ManagedLane:
            lane_obj = orig_get_lane(lid)
            mixer._closed = True
            return lane_obj

        monkeypatch.setattr(mixer, "_get_lane", _mark_closed_on_get)
        with pytest.raises(AudioProcessingError, match="closed"):
            mixer.swap_lane_offline_buffer("a", mm_path)
        assert mixer._lanes["a"].pending_offline_swap is None
        # Reset _closed so context manager close() cleans up properly
        mixer._closed = False

    # 2. swap_lane_offline_buffer racing completed close() raises AudioProcessingError, not KeyError
    with MashupMixer(sample_rate_hz=sr) as mixer:
        mixer.add_lane("a", clean, auto_offline_render=False)
        orig_get_lane = mixer._get_lane

        def _full_close_on_get(lid: str) -> _ManagedLane:
            lane_obj = orig_get_lane(lid)
            mixer.close()
            return lane_obj

        monkeypatch.setattr(mixer, "_get_lane", _full_close_on_get)
        with pytest.raises(AudioProcessingError, match="closed"):
            mixer.swap_lane_offline_buffer("a", clean)

    # 3. wait_for_offline_render racing mid-close returns False without applying pending swap
    from mashup_studio.mixer import _PendingOfflineSwap

    with MashupMixer(sample_rate_hz=sr) as mixer:
        mixer.add_lane(
            "w",
            clean,
            pitch_shift=PitchShiftSpec(semitone_interval=1),
            auto_offline_render=False,
        )
        lane_w = mixer._lanes["w"]
        lane_w.pending_offline_swap = _PendingOfflineSwap(
            revision=lane_w.render_revision,
            audio=clean,
            memmap_path=None,
            owned_cache_file=False,
            owned_mmap_handle=False,
        )
        apply_calls = 0
        orig_apply = mixer._try_apply_pending_offline_swap_locked

        def _spy_apply(lane: _ManagedLane) -> bool:
            nonlocal apply_calls
            apply_calls += 1
            return orig_apply(lane)

        monkeypatch.setattr(mixer, "_try_apply_pending_offline_swap_locked", _spy_apply)
        orig_get_lane = mixer._get_lane

        def _mark_closed_on_wait(lid: str) -> _ManagedLane:
            lane_obj = orig_get_lane(lid)
            mixer._closed = True
            return lane_obj

        monkeypatch.setattr(mixer, "_get_lane", _mark_closed_on_wait)
        assert mixer.wait_for_offline_render("w", timeout_s=1.0) is False
        assert apply_calls == 0
        mixer._closed = False

    # 4. remove_lane racing mid-close after outer _require_open() before acquiring _lanes_lock
    with MashupMixer(sample_rate_hz=sr) as mixer:
        mixer.add_lane("r", clean, auto_offline_render=False)
        req_calls = 0
        orig_require_open = mixer._require_open

        def _flip_closed_after_outer_check() -> None:
            nonlocal req_calls
            req_calls += 1
            orig_require_open()
            if req_calls == 1:
                # Simulate close() setting _closed=True before remove_lane acquires _lanes_lock
                mixer._closed = True

        monkeypatch.setattr(mixer, "_require_open", _flip_closed_after_outer_check)
        with pytest.raises(AudioProcessingError, match="closed"):
            mixer.remove_lane("r")
        assert req_calls == 2
        assert "r" in mixer._lanes
        assert mixer._lanes["r"].removed is False
        mixer._closed = False


def test_pulseaudio_backend_constant_and_live_stream_when_available() -> None:
    """Verify Linux PulseAudio/PipeWire dynamic backend exposes valid device or rejects cleanly."""
    assert isinstance(_rt_audio.PULSEAUDIO_DEVICE_INDEX, int)
    assert _rt_audio.PULSEAUDIO_DEVICE_INDEX > 0

    devices = list_audio_devices()
    for dev in devices:
        assert dev.index >= 0
        assert dev.host_api_name != ""
        assert dev.default_sample_rate > 0.0

    pulse_devs = [d for d in devices if d.index == _rt_audio.PULSEAUDIO_DEVICE_INDEX]
    sr = 48_000
    silence = np.zeros((sr // 4, 2), dtype=np.float32)

    if pulse_devs:
        pulse = pulse_devs[0]
        assert pulse.max_output_channels >= 2
        assert "PulseAudio" in pulse.host_api_name
        with MashupMixer(sample_rate_hz=sr) as mixer:
            mixer.add_lane("silent", silence)
            mixer.play()
            mixer.start_feeder()
            mixer.start_audio_stream(device_index=pulse.index)
            active_before_stop = bool(mixer._engine.is_stream_active)
            assert active_before_stop is True
            time.sleep(0.08)
            stats = mixer.stats
            mixer.stop_audio_stream()
            mixer.stop_feeder()
            active_after_stop = bool(mixer._engine.is_stream_active)
            assert active_after_stop is False
            assert stats.callback_count >= 1
            assert stats.ftz_daz_active is True
    else:
        # Without a running PulseAudio/PipeWire server, synthetic index must fail cleanly.
        with MashupMixer(sample_rate_hz=sr) as mixer, pytest.raises(AudioProcessingError):
            mixer.start_audio_stream(device_index=_rt_audio.PULSEAUDIO_DEVICE_INDEX)


def test_goal2_remediation_slice_a_mixer_and_rt_audio_fixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression tests for Defects 4, 6, 7, 9, 12, 13, and 14."""
    import shutil
    import subprocess
    from typing import Any

    from mashup_studio.mixer import _TimeMapEvaluator

    sr = 48_000

    # Defect 4: _TimeMapEvaluator.source_at_target clamps post-end extrapolated slope to 64.0
    tmap = _TimeMapEvaluator(
        10_000_000,
        (WarpAnchor(0, 0), WarpAnchor(10_000_000, 1)),
    )
    assert tmap.source_at_target(1.0) == pytest.approx(10_000_000.0)
    assert tmap.source_at_target(101.0) == pytest.approx(10_000_000.0 + 100.0 * 64.0)
    # LivePreviewStream.read_frames on extreme end-of-clip warp does not OOM
    small_buf = np.zeros((200_000, 2), dtype=np.float32)
    preview = LivePreviewStream(
        small_buf,
        sr,
        source_in_frame=0,
        source_out_frame=200_000,
        timeline_offset_frames=0,
        time_map=(WarpAnchor(0, 0), WarpAnchor(200_000, 2)),
        pitch_shift=PitchShiftSpec(),
    )
    rendered = preview.read_frames(0, 2)
    assert rendered.shape == (2, 2)
    assert np.all(np.isfinite(rendered))

    # Defect 6: Installed _rt_audio*.so RPATH contains only relative $ORIGIN entries (no host path)
    if sys.platform.startswith("linux") and shutil.which("readelf"):
        rt_so = Path(_rt_audio.__file__)
        proc = subprocess.run(
            ["readelf", "-d", str(rt_so)],
            capture_output=True,
            text=True,
            check=True,
        )
        rpath_lines = [
            ln for ln in proc.stdout.splitlines() if "(RPATH)" in ln or "(RUNPATH)" in ln
        ]
        assert rpath_lines, "Expected RPATH/RUNPATH entry in _rt_audio extension"
        for line in rpath_lines:
            bracket_start = line.index("[") + 1
            bracket_end = line.index("]", bracket_start)
            entries = [e for e in line[bracket_start:bracket_end].split(":") if e]
            assert "$ORIGIN" in entries
            assert "$ORIGIN/../../.." in entries
            assert all(not e.startswith("/") for e in entries), (
                f"Absolute host RPATH baked: {entries}"
            )

    # Defect 7: On Linux with PulseAudio available, default device_index=None aligns with priority
    devices = list_audio_devices()
    pulse_devs = [d for d in devices if d.index == _rt_audio.PULSEAUDIO_DEVICE_INDEX]
    if sys.platform.startswith("linux") and pulse_devs:
        with MashupMixer(sample_rate_hz=sr) as mixer:
            mixer.add_lane("s", np.zeros((sr // 4, 2), dtype=np.float32))
            mixer.play()
            mixer.start_feeder()
            mixer.start_audio_stream(device_index=None)
            assert mixer._engine.is_stream_active is True
            time.sleep(0.05)
            mixer.stop_audio_stream()
            mixer.stop_feeder()

    # Defect 9: stop_feeder keeps _feeder_thread if still alive after timeout, and close() waits
    # for the feeder thread to exit BEFORE calling _close_memmap_handle on active lane memmaps.
    mm_path = write_stem_memmap(
        tmp_path / "feeder_close.f32", np.full((sr, 2), 0.1, dtype=np.float32)
    )
    release_feeder = threading.Event()
    feeder_entered = threading.Event()
    events: list[str] = []

    with MashupMixer(sample_rate_hz=sr) as mixer:
        mixer.add_lane("mm", mm_path, auto_offline_render=False)

        def _slow_feeder_loop() -> None:
            feeder_entered.set()
            release_feeder.wait(timeout=5.0)
            events.append("feeder_exited")

        monkeypatch.setattr(mixer, "_feeder_loop", _slow_feeder_loop)
        mixer.start_feeder()
        assert feeder_entered.wait(timeout=2.0)

        # Simulate stop_feeder timing out while the feeder thread is still alive
        thread_ref = mixer._feeder_thread
        assert thread_ref is not None
        orig_join = thread_ref.join

        def _timeout_once_join(timeout: float | None = None) -> None:
            if timeout is not None:
                return  # Simulate 5.0s timeout expiry with thread still alive
            orig_join(timeout)

        monkeypatch.setattr(thread_ref, "join", _timeout_once_join)
        mixer.stop_feeder()
        # Thread is still alive -> _feeder_thread MUST NOT be dropped to None!
        assert mixer._feeder_thread is thread_ref
        assert bool(mixer.is_feeder_running)

        orig_close_mm = MashupMixer._close_memmap_handle

        def _tracked_close_mm(audio: NDArray[np.float32] | None) -> None:
            events.append("memmap_closed")
            orig_close_mm(audio)

        monkeypatch.setattr(mixer, "_close_memmap_handle", _tracked_close_mm)

        # Release the feeder 50 ms after close() starts and confirm feeder exits BEFORE memmap close
        timer = threading.Timer(0.05, release_feeder.set)
        timer.start()
        try:
            mixer.close()
        finally:
            timer.cancel()

        assert not bool(mixer.is_feeder_running)
        assert cast("threading.Thread | None", mixer._feeder_thread) is None
        assert events.index("feeder_exited") < events.index("memmap_closed")
        with pytest.raises(AudioProcessingError, match="closed"):
            mixer.start_feeder()

    # Defect 12: Toggling is_vocal_sidechain resets pocket_carve biquad state (zero stale tail)
    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096, smoothing_ms=5.0) as mixer:
        vox = _make_sine_stereo(650.0, sr, sr, amplitude=0.35)
        inst = np.zeros((sr, 2), dtype=np.float32)
        inst[: sr // 4] = _make_sine_stereo(316.0, sr // 4, sr, amplitude=0.5)
        mixer.add_lane("vox", vox, stem_kind=StemKind.LEAD_VOCALS)
        mixer.add_lane(
            "inst",
            inst,
            stem_kind=StemKind.OTHER,
            isolator=IsolatorSettings(vocal_pocket_carve_db=-6.0),
        )
        mixer.play()
        # Charge inst's pocket_carve biquads with loud 316 Hz tone + active vocal presence
        for _ in range(16):
            mixer.step_feeder(max_chunks_per_lane=4)
            _ = mixer.render_block(512)
        # Switch inst to vocal sidechain (pocket_carve pauses), then advance into pure silence
        mixer.update_lane_dsp("inst", is_vocal_sidechain=True)
        mixer.update_lane_dsp("vox", muted=True)
        mixer.seek(sr // 2)
        for _ in range(8):
            mixer.step_feeder(max_chunks_per_lane=4)
            _ = mixer.render_block(512)
        # Flip inst back to non-vocal on pure silence: pocket_carve reset -> exact 0.0 output
        mixer.update_lane_dsp("inst", is_vocal_sidechain=False)
        mixer.step_feeder(max_chunks_per_lane=4)
        after_flip = mixer.render_block(512)
        assert float(np.max(np.abs(after_flip))) == 0.0

    # Defect 13: Reject bools in MashupMixer.__init__ and set_vocal_pocket_thresholds_db
    bool_arg: Any = True
    with pytest.raises(ContractValidationError, match="ring_buffer_frames"):
        MashupMixer(ring_buffer_frames=bool_arg)
    with pytest.raises(ContractValidationError, match="smoothing_ms"):
        MashupMixer(smoothing_ms=bool_arg)
    with pytest.raises(ContractValidationError, match="max_lanes"):
        MashupMixer(max_lanes=bool_arg)
    with MashupMixer(sample_rate_hz=sr) as mixer:
        with pytest.raises(ContractValidationError, match="threshold_db"):
            mixer.set_vocal_pocket_thresholds_db(bool_arg, -12.0)
        with pytest.raises(ContractValidationError, match="full_db"):
            mixer.set_vocal_pocket_thresholds_db(-36.0, False)

    # Defect 14: get_lane_audio_for_export returns None while lane is in LIVE_PREVIEW
    tone = _make_sine_stereo(440.0, 4_096, sr, amplitude=0.3)
    with MashupMixer(sample_rate_hz=sr) as mixer:
        mixer.add_lane(
            "stretched_live",
            tone,
            pitch_shift=PitchShiftSpec(semitone_interval=2),
            auto_offline_render=False,
        )
        assert mixer.lane_state("stretched_live").stretch_mode is StretchQualityMode.LIVE_PREVIEW
        assert mixer.get_lane_audio_for_export("stretched_live") is None

        # Once offline buffer is swapped in (OFFLINE_MASTER), export succeeds
        mixer.swap_lane_offline_buffer("stretched_live", tone)
        exported = mixer.get_lane_audio_for_export("stretched_live")
        assert exported is not None
        assert exported.shape == (4_096, 2)

        # Unstretched lane is immediately OFFLINE_MASTER and returns sliced source audio
        mixer.add_lane("clean", tone, auto_offline_render=False)
        clean_export = mixer.get_lane_audio_for_export("clean")
        assert clean_export is not None
        assert clean_export.shape == (4_096, 2)


def test_pass2_slice_a_paused_seek_parks_silently_and_preserves_normal_pause_fade() -> None:
    """Pass-2 Slice A #1: pause()+seek() parks silently at target; normal pause() still fades."""
    sr = 48_000
    target_a = 12_000
    target_b = 24_000
    # Out-of-phase stereo DC (+0.5 L, -0.5 R) so mono_club_check=True cancels to exact 0.0
    anti_phase = np.empty((sr, 2), dtype=np.float32)
    anti_phase[:, 0] = 0.5
    anti_phase[:, 1] = -0.5

    with MashupMixer(sample_rate_hz=sr, ring_buffer_frames=4_096, smoothing_ms=7.5) as mixer:
        n_smooth = mixer.smooth_samples
        assert n_smooth == 360
        mixer.add_lane("dc", anti_phase, stem_kind=StemKind.OTHER)
        mixer.play()

        # Settle steady playback with master_gain_smoother_.current == 1.0
        for _ in range(6):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        # Case 1: Immediate pause() + seek(target_a) (no callback between pause and seek)
        mixer.pause()
        mixer.set_mono_club_check(True)
        mixer.seek(target_a)
        mixer.step_feeder(max_chunks_per_lane=8)

        parked_1 = mixer.render_block(512)
        parked_2 = mixer.render_block(512)
        assert float(np.max(np.abs(parked_1))) == 0.0
        assert float(np.max(np.abs(parked_2))) == 0.0
        assert mixer.stats.playhead_frame == target_a

        # Resuming after snapped mono_blend_smoother_ immediately cancels anti-phase L/R to 0.0
        mixer.play()
        mixer.step_feeder(max_chunks_per_lane=8)
        resumed_mono = mixer.render_block(n_smooth + 128)
        assert float(np.max(np.abs(resumed_mono))) == 0.0

        # Restore stereo, settle steady non-zero output, then test Case 2: mid-fade-out seek
        mixer.set_mono_club_check(False)
        for _ in range(4):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        mixer.pause()
        mixer.step_feeder(max_chunks_per_lane=8)
        partial_fade = mixer.render_block(128)[:, 0]  # 128 < 360 smooth samples
        # Normal pause fade-out tail is active and click-free before seek
        assert float(np.max(np.abs(partial_fade))) > 0.1
        assert float(np.max(np.abs(np.diff(partial_fade)))) <= (0.5 / n_smooth) * 1.15

        mixer.seek(target_b)
        mixer.step_feeder(max_chunks_per_lane=8)
        after_mid_seek = mixer.render_block(512)
        assert float(np.max(np.abs(after_mid_seek))) == 0.0
        assert mixer.stats.playhead_frame == target_b

        # Case 3: Normal pause() without seek still performs smooth 7.5 ms fade-out tail
        mixer.play()
        for _ in range(6):
            mixer.step_feeder(max_chunks_per_lane=8)
            _ = mixer.render_block(512)

        mixer.pause()
        mixer.step_feeder(max_chunks_per_lane=8)
        full_fade = mixer.render_block(n_smooth + 128)[:, 0]
        assert float(full_fade[0]) > 0.45
        assert float(np.max(np.abs(np.diff(full_fade)))) <= (0.5 / n_smooth) * 1.15
        assert np.all(full_fade[n_smooth:] == 0.0)
