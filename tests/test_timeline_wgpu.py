"""Comprehensive real-WebGPU and headless-Qt tests for Phase 5 Step 2.

Zero mocked ``wgpu`` devices and zero skipped GPU tests: every rendering test compiles
and executes the real inline WGSL shaders on an active ``wgpu`` adapter (hardware or
software Vulkan/lavapipe) using real ``BesselRgbMipmapBuilder`` ``.msmp`` pyramids and
validates ``WaveformTimelineWidget(QRenderWidget)`` inside a PySide6 ``QSplitter``.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from mashup_studio.contracts import (
    BeatGrid,
    BeatMarker,
    ContractValidationError,
    IsolatorSettings,
    MashupProjectManifest,
    MipmapDType,
    PhraseLabel,
    PhraseSegment,
    SourceTrackRef,
    StemClip,
    StemKind,
    WarpAnchor,
)
from mashup_studio.mipmap import BesselRgbMipmapBuilder, MemoryMappedMipmap
from mashup_studio.mixer import _TimeMapEvaluator
from mashup_studio.timeline_state import (
    FOUR_STEM_ORDER,
    ActiveSnapGuide,
    ClipTimeMap,
    LaneDisplayMode,
    MagneticSnapConfig,
    TimelineController,
    TimelineInteractionMode,
    TimelineLayoutConfig,
    TimelineState,
    TimelineUndoStack,
    TimelineViewport,
    compute_eq_rgb_multipliers,
    compute_timeline_layout,
    mapped_beat_timeline_frames,
    move_warp_anchor_in_clip,
    overlaid_layer_alpha,
    pin_warp_anchor_in_clip,
    remove_warp_anchor_in_clip,
    slip_beatgrid_offset,
    snap_timeline_frame,
    source_to_timeline_frame,
    timeline_to_source_frame,
)
from mashup_studio.timeline_wgpu import (
    OffscreenTimelineRenderer,
    WaveformTimelineWidget,
    _glyph_uv_rect,
    _short_track_display_name,
    create_wgpu_device,
    save_rgba_png,
)

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    import wgpu
    from numpy.typing import NDArray


SR = 48_000


# ---------------------------------------------------------------------------
# Shared Real-GPU & Qt Fixtures (Zero Mocks)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wgpu_device() -> tuple[wgpu.GPUAdapter, wgpu.GPUDevice]:
    return create_wgpu_device()


@pytest.fixture(scope="module")
def offscreen_renderer(
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
) -> Generator[OffscreenTimelineRenderer]:
    _adapter, device = wgpu_device
    with OffscreenTimelineRenderer(device=device, width=640, height=320) as renderer:
        yield renderer


@pytest.fixture(scope="module")
def qt_app() -> QtWidgets.QApplication:
    existing = QtWidgets.QApplication.instance()
    if isinstance(existing, QtWidgets.QApplication):
        return existing
    return QtWidgets.QApplication([])


# ---------------------------------------------------------------------------
# Synthetic Audio, Mipmap, BeatGrid, & Manifest Builders
# ---------------------------------------------------------------------------


def _digest(ch: str) -> str:
    return ch * 64


def _make_sine(
    freq_hz: float,
    frames: int,
    *,
    amplitude: float = 0.85,
    sr: int = SR,
) -> NDArray[np.float32]:
    t = np.arange(frames, dtype=np.float64) / float(sr)
    return np.ascontiguousarray(amplitude * np.sin(2.0 * math.pi * freq_hz * t), dtype=np.float32)


def _make_beat_grid(
    total_frames: int,
    *,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    sr: int = SR,
    first_downbeat_frame: int = 0,
    slip_offset_frames: int = 0,
) -> BeatGrid:
    beat_frames = (60.0 / bpm) * sr
    beats: list[BeatMarker] = []
    idx = 0
    while True:
        frame = first_downbeat_frame + round(idx * beat_frames)
        if frame >= total_frames:
            break
        beat_in_bar = (idx % beats_per_bar) + 1
        bar_index = idx // beats_per_bar
        beats.append(
            BeatMarker(
                time_seconds=frame / float(sr),
                sample_frame=frame,
                beat_in_bar=beat_in_bar,
                bar_index=bar_index,
                is_downbeat=(beat_in_bar == 1),
                confidence=1.0,
            )
        )
        idx += 1
    return BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=tuple(beats),
        beats_per_bar=beats_per_bar,
        first_downbeat_frame=first_downbeat_frame,
        slip_offset_frames=slip_offset_frames,
    )


def _make_phrases_from_grid(
    grid: BeatGrid,
    sections: tuple[tuple[PhraseLabel, int, int], ...],
) -> tuple[PhraseSegment, ...]:
    downbeats = {db.bar_index: db for db in grid.downbeats}
    segs: list[PhraseSegment] = []
    for label, start_bar, end_bar in sections:
        s_frame = downbeats[start_bar].sample_frame if start_bar in downbeats else 0
        e_frame = downbeats[end_bar].sample_frame if end_bar in downbeats else grid.total_frames
        segs.append(
            PhraseSegment(
                label=label,
                start_seconds=s_frame / float(grid.sample_rate_hz),
                end_seconds=e_frame / float(grid.sample_rate_hz),
                start_frame=s_frame,
                end_frame=e_frame,
                start_bar=start_bar,
                end_bar=end_bar,
                confidence=0.95,
                snapped_to_downbeat=True,
            )
        )
    return tuple(segs)


def _build_mipmap_file(
    tmp_path: Path,
    name: str,
    audio: NDArray[np.float32],
    *,
    stem_kind: StemKind = StemKind.FULL_MIX,
    digest_char: str = "a",
    dtype: MipmapDType = MipmapDType.FLOAT32,
    sr: int = SR,
) -> Path:
    path = tmp_path / f"{name}.msmp"
    builder = BesselRgbMipmapBuilder()
    builder.build_to_file(
        audio,
        path,
        source_digest=_digest(digest_char),
        stem_kind=stem_kind,
        sample_rate_hz=sr,
        dtype=dtype,
    )
    return path


def _make_single_clip_state(
    total_frames: int,
    *,
    width: int = 640,
    height: int = 240,
    fpp: float = 256.0,
    start_frame: float = 0.0,
    isolator: IsolatorSettings | None = None,
    gain_db: float = 0.0,
    muted: bool = False,
    time_map: tuple[WarpAnchor, ...] = (),
    header_width: float = 0.0,
    beat_grid: BeatGrid | None = None,
    phrases: tuple[PhraseSegment, ...] = (),
    stem_kind: StemKind = StemKind.FULL_MIX,
    clip_offset: int = 0,
    digest_char: str = "a",
) -> TimelineState:
    track = SourceTrackRef(
        track_id="track_a",
        audio_sha256=_digest(digest_char),
        original_filename="track_a.wav",
        duration_frames=total_frames,
        sample_rate_hz=SR,
        beat_grid=beat_grid,
        phrases=phrases,
    )
    clip = StemClip(
        clip_id="clip_a",
        track_id="track_a",
        stem_kind=stem_kind,
        source_out_frame=total_frames,
        timeline_offset_frames=clip_offset,
        time_map=time_map,
        gain_db=gain_db,
        muted=muted,
        isolator=isolator if isolator is not None else IsolatorSettings(),
    )
    manifest = MashupProjectManifest(
        project_id="proj_1",
        title="Test",
        sample_rate_hz=SR,
        tracks=(track,),
        clips=(clip,),
    )
    cfg = TimelineLayoutConfig(header_width_px=header_width)
    vp = TimelineViewport(
        sample_rate_hz=SR,
        start_frame=start_frame,
        frames_per_pixel=fpp,
        viewport_width_px=float(width),
        viewport_height_px=float(height),
        timeline_left_px=header_width,
        max_timeline_frames=max(total_frames + SR * 16, int(start_frame + width * fpp) + SR),
    )
    return TimelineState(manifest=manifest, viewport=vp, layout_config=cfg)


# ---------------------------------------------------------------------------
# 1. Pure Deterministic Timeline State, Snapping, Warp, EQ, & Undo Tests
# ---------------------------------------------------------------------------


class TestViewportAndLod:
    def test_cursor_anchored_zoom_pan_clamp_and_lod_selection(self, tmp_path: Path) -> None:
        audio = _make_sine(440.0, SR * 20)
        msmp_path = _build_mipmap_file(tmp_path, "lod", audio)
        with MemoryMappedMipmap.open(msmp_path) as mm:
            vp = TimelineViewport(
                sample_rate_hz=SR,
                start_frame=100_000.0,
                frames_per_pixel=512.0,
                viewport_width_px=1_132.0,
                viewport_height_px=400.0,
                timeline_left_px=132.0,
                max_timeline_frames=SR * 20,
            )
            cursor_x = 532.0  # 400 px into waveform area
            anchor_before = vp.x_to_frame(cursor_x)
            assert math.isclose(vp.frame_to_x(anchor_before), cursor_x, abs_tol=1e-9)

            zoomed_in = vp.zoom_at_pixel(cursor_x, 0.5)
            assert zoomed_in.frames_per_pixel == pytest.approx(256.0)
            assert zoomed_in.x_to_frame(cursor_x) == pytest.approx(anchor_before, abs=1e-6)
            assert zoomed_in.select_mipmap_level(mm.header).frames_per_bucket == 256

            # Extreme 1-pixel zoom clamps safely to 1.0 fpp without divide-by-zero
            ultra = zoomed_in.zoom_at_pixel(cursor_x, 1e-6)
            assert ultra.frames_per_pixel == 1.0
            assert ultra.select_mipmap_level(mm.header).frames_per_bucket == 64

            # Pan clamping at both start (0) and max_start_frame
            panned_left = vp.pan_by_pixels(10_000.0)
            assert panned_left.start_frame == 0.0
            panned_right = vp.pan_by_pixels(-10_000.0)
            assert panned_right.start_frame == pytest.approx(vp.max_start_frame)


class TestWarpAnchorsAndBeatgridSlip:
    def test_clip_time_map_exact_parity_with_mixer_evaluator(self) -> None:
        clip_len = 240_000
        cases = (
            (),
            (WarpAnchor(0, 0), WarpAnchor(120_000, 100_000), WarpAnchor(clip_len, 260_000)),
            # Implicit (0, 0) prepended + tail slope extrapolation
            (WarpAnchor(48_000, 52_000), WarpAnchor(144_000, 140_000)),
            # Leading silence (0, >0) + interior anchor + tail extrapolation
            (WarpAnchor(0, 8_000), WarpAnchor(96_000, 112_000)),
            # Single interior anchor
            (WarpAnchor(60_000, 72_000),),
        )
        for anchors in cases:
            clip = StemClip(
                clip_id="c_warp",
                track_id="t1",
                stem_kind=StemKind.DRUMS,
                source_in_frame=12_000,
                source_out_frame=12_000 + clip_len,
                timeline_offset_frames=24_000,
                time_map=anchors,
            )
            tmap = ClipTimeMap.from_clip(clip)
            mixer_eval = _TimeMapEvaluator(clip_len, anchors)
            assert tmap.leading_silence_frames == mixer_eval.leading_silence_frames
            assert tmap.total_output_frames == mixer_eval.total_output_frames
            assert tmap.stretched_output_frames == mixer_eval.stretched_output_frames

            # Sample across full stretched range and verify exact match + analytical inverse
            for frac in (0.0, 0.15, 0.37, 0.5, 0.73, 0.99, 1.0):
                stretched_t = frac * float(mixer_eval.stretched_output_frames)
                raw_t = stretched_t + float(mixer_eval.leading_silence_frames)
                expected_src = mixer_eval.source_at_target(stretched_t)
                got_src = tmap.clip_target_to_source(raw_t)
                assert got_src == pytest.approx(expected_src, abs=1e-9)

                tl_frame = source_to_timeline_frame(clip, got_src, clip_relative=True)
                assert tl_frame == pytest.approx(clip.timeline_offset_frames + raw_t, abs=1e-9)
                round_trip = timeline_to_source_frame(clip, tl_frame, clip_relative=True)
                assert round_trip == pytest.approx(got_src, abs=1e-9)

    def test_warp_anchor_pin_move_clamp_and_remove_monotonicity(self) -> None:
        clip = StemClip(
            clip_id="c1",
            track_id="t1",
            stem_kind=StemKind.VOCALS,
            source_out_frame=192_000,
            time_map=(
                WarpAnchor(0, 0),
                WarpAnchor(96_000, 96_000),
                WarpAnchor(192_000, 192_000),
            ),
        )
        # Auto-target pin causes zero jump
        pinned = pin_warp_anchor_in_clip(clip, 48_000)
        assert len(pinned.time_map) == 4
        assert pinned.time_map[1] == WarpAnchor(48_000, 48_000, pinned=True)

        # Duplicate source_frame rejected
        with pytest.raises(ContractValidationError):
            pin_warp_anchor_in_clip(pinned, 48_000)

        # Dragging anchor 1 past neighbor anchor 2 clamps strictly to (anchor2.target - 1)
        clamped_hi = move_warp_anchor_in_clip(pinned, 1, 150_000, clamp_to_neighbors=True)
        assert clamped_hi.time_map[1].target_frame == 95_999

        # Dragging anchor 1 below neighbor anchor 0 clamps strictly to (anchor0.target + 1)
        clamped_lo = move_warp_anchor_in_clip(pinned, 1, -500, clamp_to_neighbors=True)
        assert clamped_lo.time_map[1].target_frame == 1

        # Strict mode rejects inversion
        with pytest.raises(ContractValidationError):
            move_warp_anchor_in_clip(pinned, 1, 96_000, clamp_to_neighbors=False)

        removed = remove_warp_anchor_in_clip(pinned, 1)
        assert removed.time_map == clip.time_map

    def test_first_interior_warp_anchor_never_zeroes_target_or_amputates_intro(self) -> None:
        clip_len = 192_000
        bare_clip = StemClip(
            clip_id="c_bare",
            track_id="t1",
            stem_kind=StemKind.VOCALS,
            source_out_frame=clip_len,
        )
        # Pinning first interior anchor (source > 0) at target=0 must be rejected
        with pytest.raises(ContractValidationError):
            pin_warp_anchor_in_clip(bare_clip, 48_000, 0)
        # Pinning (clip_len, 0) which would collapse clip to 0 length must be rejected
        with pytest.raises(ContractValidationError):
            pin_warp_anchor_in_clip(bare_clip, clip_len, 0)

        # Moving an interior first anchor down to 0 clamps strictly to >= 1
        pinned = pin_warp_anchor_in_clip(bare_clip, 48_000, 50_000)
        clamped = move_warp_anchor_in_clip(pinned, 0, 0, clamp_to_neighbors=True)
        assert clamped.time_map[0].target_frame == 1
        tmap = ClipTimeMap.from_clip(clamped)
        assert tmap.knot_source_frames[0] == 0
        assert tmap.knot_target_frames[0] == 0
        assert tmap.total_output_frames > 0

        with pytest.raises(ContractValidationError):
            move_warp_anchor_in_clip(pinned, 0, 0, clamp_to_neighbors=False)

    def test_same_track_multi_clip_move_snaps_to_other_clips_ref_offset(self) -> None:
        total = SR * 16
        grid = _make_beat_grid(total, bpm=120.0)
        phrases = _make_phrases_from_grid(
            grid,
            (
                (PhraseLabel.INTRO, 0, 4),
                (PhraseLabel.CHORUS, 4, 8),
            ),
        )
        bar2 = grid.downbeats[2].sample_frame  # 192_000
        bar4 = grid.downbeats[4].sample_frame  # 384_000
        track = SourceTrackRef(
            track_id="t1",
            audio_sha256=_digest("a"),
            original_filename="stems.wav",
            duration_frames=total,
            sample_rate_hz=SR,
            beat_grid=grid,
            phrases=phrases,
        )
        drums = StemClip(
            clip_id="c_drums",
            track_id="t1",
            stem_kind=StemKind.DRUMS,
            source_out_frame=total,
            timeline_offset_frames=bar2,
        )
        vocals = StemClip(
            clip_id="c_vocals",
            track_id="t1",
            stem_kind=StemKind.VOCALS,
            source_out_frame=total,
            timeline_offset_frames=bar2,
        )
        manifest = MashupProjectManifest(
            project_id="p_ref",
            title="Ref Offset",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(drums, vocals),
        )
        state = TimelineState(
            manifest=manifest,
            viewport=TimelineViewport(
                sample_rate_hz=SR,
                start_frame=0.0,
                frames_per_pixel=1_000.0,
                viewport_width_px=1_280.0,
                viewport_height_px=400.0,
                timeline_left_px=0.0,
            ),
        )
        ctrl = TimelineController(state)
        # Phrase ruler Chorus boundary is shifted by drums offset (bar2 + bar4)
        chorus_tl = bar2 + bar4
        moved, guide = ctrl.move_clip("c_vocals", chorus_tl + 5_000)
        assert moved.timeline_offset_frames == chorus_tl
        assert guide is not None
        assert guide.phrase_label is PhraseLabel.CHORUS

    def test_beatgrid_slip_lossless_and_warped_beat_positions(self) -> None:
        grid = _make_beat_grid(SR * 8, bpm=120.0)
        slipped = slip_beatgrid_offset(grid, -1_200)
        assert slipped.slip_offset_frames == -1_200
        # Beats array itself stays unmutated so slipping back to 0 is lossless
        assert slipped.beats == grid.beats
        restored = slip_beatgrid_offset(slipped, 0)
        assert restored == grid

        # Combine slip + warp anchors: beat 4 (source 96_000) slips to 94_800, then warps 2x
        clip = StemClip(
            clip_id="c1",
            track_id="t1",
            stem_kind=StemKind.DRUMS,
            source_out_frame=SR * 8,
            timeline_offset_frames=10_000,
            time_map=(WarpAnchor(0, 0), WarpAnchor(SR * 4, SR * 8)),
        )
        mapped = mapped_beat_timeline_frames(slipped, clip)
        beat4_tl, beat4 = mapped[4]
        assert beat4.sample_frame == 96_000
        expected_tl = 10_000.0 + (96_000.0 - 1_200.0) * 2.0
        assert beat4_tl == pytest.approx(expected_tl, abs=1e-6)


class TestMagneticPhraseSnapping:
    def test_phrase_snapping_zoom_radius_hysteresis_alt_bypass_and_out_of_bounds(self) -> None:
        # 16 bars @ 120 BPM = 32 s = 1_536_000 frames (bar = 96_000 frames)
        total_frames = SR * 32
        grid = _make_beat_grid(total_frames, bpm=120.0, slip_offset_frames=2_000)
        phrases = _make_phrases_from_grid(
            grid,
            (
                (PhraseLabel.INTRO, 0, 4),
                (PhraseLabel.VERSE, 4, 8),
                (PhraseLabel.CHORUS, 8, 16),
            ),
        )
        vp = TimelineViewport(
            sample_rate_hz=SR,
            start_frame=0.0,
            frames_per_pixel=1_000.0,
            viewport_width_px=1_280.0,
            viewport_height_px=400.0,
            timeline_left_px=0.0,
            max_timeline_frames=total_frames * 2,
        )
        cfg = MagneticSnapConfig(
            enabled=True,
            phrase_bars=8,
            capture_radius_px=12.0,  # 12_000 frames at 1000 fpp
            release_hysteresis_px=20.0,  # 20_000 frames latch
        )

        # Invalid hysteresis < capture rejected
        with pytest.raises(ContractValidationError):
            MagneticSnapConfig(capture_radius_px=15.0, release_hysteresis_px=10.0)

        # Chorus starts at bar 8 = 768_000 + slip 2_000 = 770_000
        chorus_tl = 8 * 96_000 + 2_000
        snapped, guide = snap_timeline_frame(chorus_tl + 8_000, grid, phrases, vp, cfg)
        assert snapped == chorus_tl
        assert guide is not None
        assert guide.is_snapped is True
        assert guide.phrase_label is PhraseLabel.CHORUS
        assert guide.bar_index == 8

        # Hysteresis: dragging to +16_000 (> capture 12k, <= release 20k) stays latched!
        snapped_latched, guide_latched = snap_timeline_frame(
            chorus_tl + 16_000,
            grid,
            phrases,
            vp,
            cfg,
            previous_snap_guide=guide,
        )
        assert snapped_latched == chorus_tl
        assert guide_latched is not None
        assert guide_latched.frame == chorus_tl

        # Dragging past release radius (+25_000) breaks free cleanly
        snapped_free, guide_free = snap_timeline_frame(
            chorus_tl + 25_000,
            grid,
            phrases,
            vp,
            cfg,
            previous_snap_guide=guide,
        )
        assert snapped_free == chorus_tl + 25_000
        assert guide_free is None

        # Alt modifier (fine_nudge=True) bypasses snapping for millisecond groove nudging
        fine, fine_guide = snap_timeline_frame(
            chorus_tl + 240,  # 5 ms off chorus downbeat
            grid,
            phrases,
            vp,
            cfg,
            fine_nudge=True,
            previous_snap_guide=guide,
        )
        assert fine == chorus_tl + 240
        assert fine_guide is None

        # Zoom-scaled capture radius: zooming in 10x (100 fpp -> 1_200 frame capture)
        vp_zoomed = vp.zoom_at_pixel(500.0, 0.1)
        snapped_z, guide_z = snap_timeline_frame(chorus_tl + 8_000, grid, phrases, vp_zoomed, cfg)
        assert snapped_z == chorus_tl + 8_000
        assert guide_z is None

        # Guard out-of-range: local_frame < 0 (raw=500 < slip=2000) AND > total_frames NEVER crash
        neg_local, _ = snap_timeline_frame(500, grid, phrases, vp, cfg)
        assert neg_local >= 0

        # Virtual 8-bar boundary at bar 24 = 24 * 96_000 + 2_000 = 2_306_000 (past total_frames!)
        bar24_tl = 24 * 96_000 + 2_000
        ext_snapped, ext_guide = snap_timeline_frame(bar24_tl + 5_000, grid, phrases, vp, cfg)
        assert ext_snapped == bar24_tl
        assert ext_guide is not None
        assert ext_guide.bar_index == 24


class TestEqMultipliersLayoutAndUndo:
    def test_eq_multipliers_full_kill_hpf_pocket_carve_solo_and_overlaid_weights(self) -> None:
        killed_low = compute_eq_rgb_multipliers(IsolatorSettings(low_kill=True))
        assert killed_low.r_scale == 0.0
        assert killed_low.g_scale == pytest.approx(1.0)
        assert killed_low.b_scale == pytest.approx(1.0)

        killed_mid = compute_eq_rgb_multipliers(IsolatorSettings(mid_kill=True))
        assert killed_mid.g_scale == 0.0

        killed_high = compute_eq_rgb_multipliers(IsolatorSettings(high_kill=True))
        assert killed_high.b_scale == 0.0

        hpf = compute_eq_rgb_multipliers(IsolatorSettings(high_pass_enabled=True))
        assert 0.15 <= hpf.r_scale < 0.85

        carved = compute_eq_rgb_multipliers(IsolatorSettings(vocal_pocket_carve_db=-12.0))
        assert carved.g_scale == pytest.approx(10.0 ** (-12.0 / 20.0), rel=1e-6)

        solo_muted = compute_eq_rgb_multipliers(
            IsolatorSettings(),
            muted=False,
            solo=False,
            any_solo_active=True,
        )
        assert solo_muted.is_muted is True
        assert solo_muted.alpha <= 0.25

        # Porter-Duff 4-layer overlaid weights remain balanced (20%-32% each) and sum <= 1.0
        alphas = [overlaid_layer_alpha(k, 4) for k in range(4)]
        weights = []
        for k in range(4):
            w = alphas[k]
            for j in range(k + 1, 4):
                w *= 1.0 - alphas[j]
            weights.append(w)
        assert sum(weights) < 1.0
        assert all(0.18 <= w <= 0.35 for w in weights)

    def test_lane_modes_layout_and_undo_redo_symmetry_with_coalescing(self) -> None:
        total = SR * 8
        grid = _make_beat_grid(total, bpm=120.0)
        track = SourceTrackRef(
            track_id="t1",
            audio_sha256=_digest("b"),
            original_filename="song.wav",
            duration_frames=total,
            sample_rate_hz=SR,
            beat_grid=grid,
        )
        clips = tuple(
            StemClip(
                clip_id=f"c_{kind.value}",
                track_id="t1",
                stem_kind=kind,
                source_out_frame=total,
            )
            for kind in (StemKind.FULL_MIX, *FOUR_STEM_ORDER)
        )
        manifest = MashupProjectManifest(
            project_id="p_undo",
            title="Undo Test",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=clips,
        )
        state = TimelineState(manifest=manifest)
        ctrl = TimelineController(state)

        # Collapsed -> 1 lane (FULL_MIX)
        lay_col = compute_timeline_layout(ctrl.manifest, ctrl.viewport, state.lane_modes)
        assert len(lay_col.lanes) == 1
        assert lay_col.lanes[0].stem_kind is StemKind.FULL_MIX

        # Expanded stacked -> 1 header + 4 canonical sub-lanes in FOUR_STEM_ORDER
        ctrl.set_track_lane_mode("t1", LaneDisplayMode.EXPANDED_STACKED)
        lay_exp = compute_timeline_layout(ctrl.manifest, ctrl.viewport, state.lane_modes)
        assert len(lay_exp.lanes) == 5
        assert lay_exp.lanes[0].is_track_header is True
        assert tuple(lane.stem_kind for lane in lay_exp.lanes[1:]) == FOUR_STEM_ORDER

        # Overlaid -> 1 lane with all 4 stems
        ctrl.set_track_lane_mode("t1", LaneDisplayMode.OVERLAID)
        lay_ovr = compute_timeline_layout(ctrl.manifest, ctrl.viewport, state.lane_modes)
        assert len(lay_ovr.lanes) == 1
        assert lay_ovr.lanes[0].is_overlaid is True
        assert len(lay_ovr.lanes[0].layers) == 4

        # Coalesced drag transaction across 10 steps -> 1 undo step
        ctrl.begin_transaction("Drag vocals")
        for step in range(1, 11):
            ctrl.move_clip("c_vocals", step * 1_000, fine_nudge=True, record_undo=False)
        assert ctrl.commit_transaction() is True
        assert ctrl.manifest.clips[-1].timeline_offset_frames == 10_000
        assert ctrl.undo_stack.undo_count == 3  # expand, overlay, drag

        # Slip beatgrid, pin warp anchor, change EQ -> undo all the way back, redo all forward
        ctrl.set_beatgrid_slip("t1", 1_500)
        ctrl.pin_warp_anchor("c_vocals", 48_000, 50_000)
        ctrl.set_clip_isolator("c_vocals", IsolatorSettings(low_kill=True))
        final_manifest = ctrl.manifest
        final_mode = state.lane_modes["t1"]

        while ctrl.undo_stack.can_undo:
            assert ctrl.undo() is True
        assert ctrl.manifest == manifest
        assert state.lane_modes["t1"] is LaneDisplayMode.COLLAPSED

        while ctrl.undo_stack.can_redo:
            assert ctrl.redo() is True
        assert ctrl.manifest == final_manifest
        assert state.lane_modes["t1"] is final_mode

        # Cancelled transaction (Escape) restores exact state
        ctrl.begin_transaction("Abortable drag")
        ctrl.move_clip("c_vocals", 80_000, fine_nudge=True, record_undo=False)
        assert ctrl.cancel_transaction() is True
        assert ctrl.manifest == final_manifest
        assert TimelineUndoStack(max_depth=2).max_depth == 2


# ---------------------------------------------------------------------------
# 2. Real WebGPU / WGSL Offscreen RGBA Pixel Verification (0 Mocks, 0 Skips)
# ---------------------------------------------------------------------------


class TestWgpuOffscreenRendering:
    def test_rgb_spectral_colors_and_eq_full_kill_pixel_dimming(
        self,
        tmp_path: Path,
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        frames = SR * 2
        low_path = _build_mipmap_file(tmp_path, "low", _make_sine(120.0, frames), digest_char="1")
        mid_path = _build_mipmap_file(tmp_path, "mid", _make_sine(1_500.0, frames), digest_char="2")
        high_path = _build_mipmap_file(
            tmp_path, "high", _make_sine(8_000.0, frames), digest_char="3"
        )
        broad_audio = (
            _make_sine(120.0, frames, amplitude=0.32)
            + _make_sine(1_500.0, frames, amplitude=0.32)
            + _make_sine(8_000.0, frames, amplitude=0.32)
        ).astype(np.float32)
        broad_path = _build_mipmap_file(tmp_path, "broad", broad_audio, digest_char="4")

        with (
            MemoryMappedMipmap.open(low_path) as mm_low,
            MemoryMappedMipmap.open(mid_path) as mm_mid,
            MemoryMappedMipmap.open(high_path) as mm_high,
            MemoryMappedMipmap.open(broad_path) as mm_broad,
        ):
            # Sample strictly inside the opaque inner RMS band of the lane (away from playhead x=0)
            def _lane_center_rgb(
                state: TimelineState,
                mm: MemoryMappedMipmap,
            ) -> NDArray[np.float64]:
                rgba = offscreen_renderer.render_rgba(
                    state,
                    {"clip_a": mm},
                    width=512,
                    height=200,
                )
                lane = state.compute_layout().lanes[0]
                cy = round(lane.y + 0.5 * lane.height)
                patch = rgba[cy - 6 : cy + 6, 80:420, :3].astype(np.float64)
                return patch.mean(axis=(0, 1))

            # 1. Pure low/mid/high spectral RGB verification
            st_low = _make_single_clip_state(
                frames, width=512, height=200, fpp=180.0, digest_char="1"
            )
            rgb_low = _lane_center_rgb(st_low, mm_low)
            assert rgb_low[0] > 170.0
            assert rgb_low[0] > rgb_low[1] * 2.5
            assert rgb_low[0] > rgb_low[2] * 2.5

            st_mid = _make_single_clip_state(
                frames, width=512, height=200, fpp=180.0, digest_char="2"
            )
            rgb_mid = _lane_center_rgb(st_mid, mm_mid)
            assert rgb_mid[1] > 170.0
            assert rgb_mid[1] > rgb_mid[0] * 2.5
            assert rgb_mid[1] > rgb_mid[2] * 2.5

            st_high = _make_single_clip_state(
                frames, width=512, height=200, fpp=180.0, digest_char="3"
            )
            rgb_high = _lane_center_rgb(st_high, mm_high)
            assert rgb_high[2] > 170.0
            assert rgb_high[2] > rgb_high[0] * 2.5
            assert rgb_high[2] > rgb_high[1] * 2.5

            # 2. EQ-linked full-kill zeroes out each RGB channel in rendered pixels!
            rgb_flat = _lane_center_rgb(
                _make_single_clip_state(frames, width=512, height=200, fpp=180.0, digest_char="4"),
                mm_broad,
            )
            assert rgb_flat[0] > 120.0
            assert rgb_flat[1] > 120.0
            assert rgb_flat[2] > 120.0

            rgb_low_kill = _lane_center_rgb(
                _make_single_clip_state(
                    frames,
                    width=512,
                    height=200,
                    fpp=180.0,
                    isolator=IsolatorSettings(low_kill=True),
                    digest_char="4",
                ),
                mm_broad,
            )
            assert rgb_low_kill[0] == 0.0
            assert rgb_low_kill[1] > 120.0
            assert rgb_low_kill[2] > 120.0

            rgb_mid_kill = _lane_center_rgb(
                _make_single_clip_state(
                    frames,
                    width=512,
                    height=200,
                    fpp=180.0,
                    isolator=IsolatorSettings(mid_kill=True),
                    digest_char="4",
                ),
                mm_broad,
            )
            assert rgb_mid_kill[1] == 0.0
            assert rgb_mid_kill[0] > 120.0
            assert rgb_mid_kill[2] > 120.0

            rgb_high_kill = _lane_center_rgb(
                _make_single_clip_state(
                    frames,
                    width=512,
                    height=200,
                    fpp=180.0,
                    isolator=IsolatorSettings(high_kill=True),
                    digest_char="4",
                ),
                mm_broad,
            )
            assert rgb_high_kill[2] == 0.0
            assert rgb_high_kill[0] > 120.0
            assert rgb_high_kill[1] > 120.0

            # Vocal pocket carve (-12 dB) visibly dims Green; vocal HPF visibly dims Red
            rgb_carve = _lane_center_rgb(
                _make_single_clip_state(
                    frames,
                    width=512,
                    height=200,
                    fpp=180.0,
                    isolator=IsolatorSettings(vocal_pocket_carve_db=-12.0),
                    digest_char="4",
                ),
                mm_broad,
            )
            assert rgb_carve[1] < rgb_flat[1] * 0.45

            rgb_hpf = _lane_center_rgb(
                _make_single_clip_state(
                    frames,
                    width=512,
                    height=200,
                    fpp=180.0,
                    isolator=IsolatorSettings(high_pass_enabled=True, high_pass_hz=180.0),
                    digest_char="4",
                ),
                mm_broad,
            )
            assert rgb_hpf[0] < rgb_flat[0] * 0.70

    def test_outer_peak_vs_brighter_rms_core_even_under_12db_boost(
        self,
        tmp_path: Path,
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        # Low-crest sustain (0.28) + periodic +/-0.95 spikes inside every 64-sample bucket
        # -> peak ~ 0.95 while RMS ~ 0.30, giving clean separation between outer peak and RMS core!
        frames = SR * 2
        audio = _make_sine(1_200.0, frames, amplitude=0.28)
        audio[::64] = 0.95
        audio[1::64] = -0.95
        msmp_path = _build_mipmap_file(tmp_path, "crest", audio, digest_char="5")

        with MemoryMappedMipmap.open(msmp_path) as mm:
            for iso in (
                IsolatorSettings(),
                IsolatorSettings(low_gain_db=12.0, mid_gain_db=12.0, high_gain_db=12.0),
            ):
                state = _make_single_clip_state(
                    frames,
                    width=512,
                    height=220,
                    fpp=128.0,
                    isolator=iso,
                    digest_char="5",
                )
                rgba = offscreen_renderer.render_rgba(state, {"clip_a": mm}, width=512, height=220)
                lane = state.compute_layout().lanes[0]
                cy = lane.y + 0.5 * lane.height
                half_h = 0.5 * lane.height * 0.90

                # Inner RMS core (~center) vs outer peak region (~0.70 amplitude, well outside RMS!)
                inner_y = round(cy)
                outer_y = round(cy - 0.72 * half_h)
                inner_g = float(rgba[inner_y, 80:420, 1].mean())
                outer_g = float(rgba[outer_y, 80:420, 1].mean())
                assert outer_g > 90.0  # Outer transient peaks preserved (never flattened!)
                assert inner_g > outer_g + 40.0  # Inner RMS visibly brighter even at +12 dB!
                assert outer_g <= 185.0  # Outer peak ceiling <= 0.72 * 255 even at +12 dB!

    def test_unipolar_and_clipped_peak_containment(
        self,
        tmp_path: Path,
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        frames = SR * 2
        # 1. Strictly positive unipolar signal: [0.0, +0.85]
        t = np.arange(frames, dtype=np.float64) / float(SR)
        unipolar = (0.42 + 0.42 * np.sin(2.0 * math.pi * 1_500.0 * t)).astype(np.float32)
        uni_path = _build_mipmap_file(tmp_path, "unipolar", unipolar, digest_char="6")

        # 2. Clipped signal exceeding +/-1.5
        clipped = _make_sine(1_500.0, frames, amplitude=2.0)
        clip_path = _build_mipmap_file(tmp_path, "clipped", clipped, digest_char="7")

        with (
            MemoryMappedMipmap.open(uni_path) as mm_uni,
            MemoryMappedMipmap.open(clip_path) as mm_clip,
        ):
            # Unipolar must never draw waveform pixels below lane center!
            st_uni = _make_single_clip_state(
                frames, width=512, height=200, fpp=128.0, digest_char="6"
            )
            rgba_uni = offscreen_renderer.render_rgba(
                st_uni, {"clip_a": mm_uni}, width=512, height=200
            )
            lane = st_uni.compute_layout().lanes[0]
            cy = round(lane.y + 0.5 * lane.height)
            upper_max_g = int(rgba_uni[int(lane.y + 6) : cy - 2, 80:420, 1].max())
            lower_max_g = int(rgba_uni[cy + 4 : int(lane.bottom - 4), 80:420, 1].max())
            assert upper_max_g > 150
            assert lower_max_g < 45  # Strictly background color only in negative half!

            # Clipped |sample|=2.0 on Track A must never bleed into empty Track B below!
            t_a = SourceTrackRef(
                track_id="t_a",
                audio_sha256=_digest("7"),
                original_filename="clip.wav",
                duration_frames=frames,
                sample_rate_hz=SR,
            )
            t_b = SourceTrackRef(
                track_id="t_b",
                audio_sha256=_digest("8"),
                original_filename="empty.wav",
                duration_frames=frames,
                sample_rate_hz=SR,
            )
            c_a = StemClip(
                clip_id="c_a",
                track_id="t_a",
                stem_kind=StemKind.FULL_MIX,
                source_out_frame=frames,
            )
            manifest = MashupProjectManifest(
                project_id="p_clip",
                title="Clipped",
                sample_rate_hz=SR,
                tracks=(t_a, t_b),
                clips=(c_a,),
            )
            st_clip = TimelineState(
                manifest=manifest,
                viewport=TimelineViewport(
                    sample_rate_hz=SR,
                    start_frame=0.0,
                    frames_per_pixel=128.0,
                    viewport_width_px=512.0,
                    viewport_height_px=280.0,
                    timeline_left_px=0.0,
                ),
                layout_config=TimelineLayoutConfig(header_width_px=0.0),
            )
            rgba_clip = offscreen_renderer.render_rgba(
                st_clip, {"c_a": mm_clip}, width=512, height=280
            )
            lanes = st_clip.compute_layout().lanes
            lane_a, lane_b = lanes[0], lanes[1]
            # Lane A has bright green clipped waveform; Lane B stays dark studio background
            assert int(rgba_clip[int(lane_a.y + 8) : int(lane_a.bottom - 8), 80:420, 1].max()) > 200
            assert int(rgba_clip[int(lane_b.y + 4) : int(lane_b.bottom - 4), 80:420, 1].max()) < 60

    def test_float32_vs_float16_mipmap_rgba_parity_and_mmap_close_safety(
        self,
        tmp_path: Path,
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        frames = SR * 2
        audio = (
            _make_sine(140.0, frames, amplitude=0.45) + _make_sine(1_800.0, frames, amplitude=0.35)
        ).astype(np.float32)
        p32 = _build_mipmap_file(tmp_path, "m32", audio, dtype=MipmapDType.FLOAT32, digest_char="a")
        p16 = _build_mipmap_file(tmp_path, "m16", audio, dtype=MipmapDType.FLOAT16, digest_char="a")

        mm32 = MemoryMappedMipmap.open(p32)
        mm16 = MemoryMappedMipmap.open(p16)
        state = _make_single_clip_state(frames, width=512, height=200, fpp=180.0)
        rgba32 = offscreen_renderer.render_rgba(state, {"clip_a": mm32}, width=512, height=200)
        rgba16 = offscreen_renderer.render_rgba(state, {"clip_a": mm16}, width=512, height=200)

        mean_diff = float(np.abs(rgba32.astype(np.int16) - rgba16.astype(np.int16)).mean())
        assert mean_diff < 1.5

        # Zero-copy memoryview must be released cleanly so close() succeeds with no BufferError
        mm32.close()
        mm16.close()
        assert mm32.is_closed
        assert mm16.is_closed

    def test_long_track_over_2_to_24_frames_1px_zoom_precision(
        self,
        tmp_path: Path,
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        # 17_000_000 frames > 2^24 (16_777_216): verifies zero f32 precision drift!
        total_frames = 17_000_000
        impulse_frame = (16_900_000 // 64) * 64  # Exact 64-frame bucket boundary (16_899_968)
        assert impulse_frame % 64 == 0
        assert impulse_frame > (1 << 24)
        builder = BesselRgbMipmapBuilder()
        acc = builder.create_accumulator(sample_rate_hz=SR)
        chunk_len = 200_000
        silent = np.zeros(chunk_len, dtype=np.float32)
        for pos in range(0, total_frames, chunk_len):
            end = min(total_frames, pos + chunk_len)
            if pos <= impulse_frame < end:
                buf = np.zeros(end - pos, dtype=np.float32)
                rel = impulse_frame - pos
                # 128-frame sharp high-frequency burst right at impulse_frame
                burst = _make_sine(8_000.0, 128, amplitude=0.95)
                buf[rel : rel + 128] = burst
                acc.feed(buf)
            else:
                acc.feed(silent[: end - pos])

        msmp_path = tmp_path / "long_17m.msmp"
        acc.finalize_to_file(
            msmp_path,
            source_digest=_digest("9"),
            stem_kind=StemKind.OTHER,
        )

        start_frame = float(impulse_frame - 200)
        state = _make_single_clip_state(
            total_frames,
            width=512,
            height=200,
            fpp=1.0,  # Extreme 1 frame per pixel zoom!
            start_frame=start_frame,
            digest_char="9",
        )
        with MemoryMappedMipmap.open(msmp_path) as mm:
            rgba = offscreen_renderer.render_rgba(state, {"clip_a": mm}, width=512, height=200)
            lane = state.compute_layout().lanes[0]
            cy = round(lane.y + 0.5 * lane.height)
            blue_row = rgba[cy, :, 2]
            bright_xs = np.flatnonzero(blue_row > 140)
            assert bright_xs.size >= 100
            # Burst spans [200, 328) logical pixels; verify exact placement within <= 2 px!
            assert abs(int(bright_xs[0]) - 200) <= 2
            assert abs(int(bright_xs[-1]) - 327) <= 2

    def test_warp_anchor_visual_pixel_shift(
        self,
        tmp_path: Path,
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        frames = SR * 4  # 192_000
        audio = np.zeros(frames, dtype=np.float32)
        # Sharp mid-band burst centered at source_frame = 48_000 (width 2048 frames)
        burst_start = 48_000
        audio[burst_start : burst_start + 2_048] = _make_sine(1_500.0, 2_048, amplitude=0.95)
        msmp_path = _build_mipmap_file(tmp_path, "warp_vis", audio, digest_char="c")

        fpp = 256.0
        st_unwarped = _make_single_clip_state(
            frames, width=640, height=200, fpp=fpp, digest_char="c"
        )
        # Warp source 48_000 -> target 73_600 (+25_600 frames = +100.0 px at fpp=256!)
        st_warped = _make_single_clip_state(
            frames,
            width=640,
            height=200,
            fpp=fpp,
            time_map=(
                WarpAnchor(0, 0),
                WarpAnchor(48_000, 73_600),
                WarpAnchor(frames, frames),
            ),
            digest_char="c",
        )
        with MemoryMappedMipmap.open(msmp_path) as mm:
            rgba_0 = offscreen_renderer.render_rgba(
                st_unwarped, {"clip_a": mm}, width=640, height=200
            )
            rgba_w = offscreen_renderer.render_rgba(
                st_warped, {"clip_a": mm}, width=640, height=200
            )
            lane = st_unwarped.compute_layout().lanes[0]
            cy = round(lane.y + 0.5 * lane.height)
            x0 = int(np.argmax(rgba_0[cy, 20:620, 1])) + 20
            xw = int(np.argmax(rgba_w[cy, 20:620, 1])) + 20
            # Expected shift = +100 px (+25_600 / 256)
            assert abs((xw - x0) - 100) <= 4

    def test_collapsed_vs_stacked_vs_overlaid_non_saturation_and_overlays(
        self,
        tmp_path: Path,
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        frames = SR * 8
        grid = _make_beat_grid(frames, bpm=120.0)
        phrases = _make_phrases_from_grid(
            grid,
            (
                (PhraseLabel.INTRO, 0, 2),
                (PhraseLabel.CHORUS, 2, 4),
            ),
        )
        stem_audios = {
            StemKind.DRUMS: _make_sine(90.0, frames, amplitude=0.90),
            StemKind.BASS: _make_sine(180.0, frames, amplitude=0.90),
            StemKind.OTHER: _make_sine(1_400.0, frames, amplitude=0.90),
            StemKind.VOCALS: _make_sine(7_500.0, frames, amplitude=0.90),
        }
        paths = {
            k: _build_mipmap_file(tmp_path, k.value, a, stem_kind=k, digest_char="d")
            for k, a in stem_audios.items()
        }
        track = SourceTrackRef(
            track_id="t1",
            audio_sha256=_digest("d"),
            original_filename="stems.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
            beat_grid=grid,
            phrases=phrases,
        )
        clips = tuple(
            StemClip(
                clip_id=f"c_{k.value}",
                track_id="t1",
                stem_kind=k,
                source_out_frame=frames,
                time_map=(WarpAnchor(0, 0), WarpAnchor(frames // 2, frames // 2)),
            )
            for k in FOUR_STEM_ORDER
        )
        manifest = MashupProjectManifest(
            project_id="p_modes",
            title="Modes",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=clips,
        )

        mms = {("t1", k): MemoryMappedMipmap.open(p) for k, p in paths.items()}
        try:
            # 1. EXPANDED_STACKED: 4 vertically distinct stem bands
            st_exp = TimelineState(
                manifest=manifest,
                viewport=TimelineViewport(
                    sample_rate_hz=SR,
                    start_frame=0.0,
                    frames_per_pixel=600.0,
                    viewport_width_px=640.0,
                    viewport_height_px=400.0,
                    timeline_left_px=132.0,
                ),
                lane_modes={"t1": LaneDisplayMode.EXPANDED_STACKED},
                playhead_frame=SR * 2,
                active_snap_guide=ActiveSnapGuide(
                    frame=SR * 4,
                    bar_index=2,
                    phrase_label=PhraseLabel.CHORUS,
                    distance_frames=0,
                    is_snapped=True,
                ),
                selected_warp_anchor=("c_drums", 1),
            )
            rgba_exp = offscreen_renderer.render_rgba(st_exp, mms, width=640, height=400)
            exp_lanes = st_exp.compute_layout().lanes
            # Verify each of the 4 stacked sub-lanes contains bright waveform pixels
            for sub_lane in exp_lanes[1:]:
                cy = round(sub_lane.y + 0.5 * sub_lane.height)
                assert int(rgba_exp[cy, 200:500, :3].max()) > 160

            # Verify phrase ruler painted Intro (blue-ish) vs Chorus (red-ish)
            pr = st_exp.compute_layout().phrase_ruler_rect
            ry = round(pr.y + 0.5 * pr.height)
            intro_x = round(st_exp.viewport.frame_to_x(SR * 1.0))
            chorus_x = round(st_exp.viewport.frame_to_x(SR * 5.0))
            assert int(rgba_exp[ry, intro_x, 2]) > int(rgba_exp[ry, intro_x, 0])
            assert int(rgba_exp[ry, chorus_x, 0]) > int(rgba_exp[ry, chorus_x, 2])

            # Verify playhead (red) and active magnetic snap guide (emerald/cyan) rendered
            ph_x = round(st_exp.viewport.frame_to_x(float(st_exp.playhead_frame)))
            assert int(rgba_exp[20, ph_x, 0]) > 200
            snap_x = round(st_exp.viewport.frame_to_x(float(SR * 4)))
            # Sample across a full dash period vertically
            snap_col = rgba_exp[60:120, snap_x, :3]
            assert int(snap_col[:, 1].max()) > 180
            assert int(snap_col[:, 2].max()) > 150

            # 2. OVERLAID: 4 bright stems blended cleanly WITHOUT white mush saturation!
            st_ovr = TimelineState(
                manifest=manifest,
                viewport=TimelineViewport(
                    sample_rate_hz=SR,
                    start_frame=0.0,
                    frames_per_pixel=600.0,
                    viewport_width_px=640.0,
                    viewport_height_px=240.0,
                    timeline_left_px=132.0,
                ),
                lane_modes={"t1": LaneDisplayMode.OVERLAID},
            )
            rgba_ovr = offscreen_renderer.render_rgba(st_ovr, mms, width=640, height=240)
            ovr_lane = st_ovr.compute_layout().lanes[0]
            cy = round(ovr_lane.y + 0.5 * ovr_lane.height)
            patch = rgba_ovr[cy - 8 : cy + 8, 200:500, :3]
            # Must contain visible signal across R, G, and B channels...
            assert patch[:, :, 0].mean() > 50.0
            assert patch[:, :, 1].mean() > 40.0
            assert patch[:, :, 2].mean() > 50.0
            # ...and ZERO pure-white saturated mush pixels (all 3 channels >= 245)!
            white_mush = np.all(patch >= 245, axis=-1)
            assert int(white_mush.sum()) == 0
        finally:
            for mm in mms.values():
                mm.close()

    def test_empty_silent_offscreen_and_fast_path_dirty_skip(
        self,
        tmp_path: Path,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        _adapter, device = wgpu_device
        frames = SR * 2
        silent = np.zeros(frames, dtype=np.float32)
        sine = _make_sine(1_000.0, frames)
        p_sil = _build_mipmap_file(tmp_path, "silent", silent, digest_char="e")
        p_sin = _build_mipmap_file(tmp_path, "sine", sine, digest_char="f")

        with (
            OffscreenTimelineRenderer(device=device, width=480, height=200) as renderer,
            MemoryMappedMipmap.open(p_sil) as mm_sil,
            MemoryMappedMipmap.open(p_sin) as mm_sin,
        ):
            # 1. Empty manifest (0 tracks, 0 clips) -> no wgpu validation error
            empty_manifest = MashupProjectManifest(project_id="empty", title="Empty")
            st_empty = TimelineState(manifest=empty_manifest)
            rgba_empty = renderer.render_rgba(st_empty, {}, width=480, height=200)
            assert rgba_empty.shape == (200, 480, 4)

            # 2. Silent waveform + triple-kill + off-screen clip -> clean dark studio pixels
            st_sil = _make_single_clip_state(frames, width=480, height=200, digest_char="e")
            rgba_sil = renderer.render_rgba(st_sil, {"clip_a": mm_sil}, width=480, height=200)
            assert rgba_sil.shape == (200, 480, 4)

            st_off = _make_single_clip_state(
                frames,
                width=480,
                height=200,
                start_frame=float(frames + 100_000),
                digest_char="f",
            )
            rgba_off = renderer.render_rgba(st_off, {"clip_a": mm_sin}, width=480, height=200)
            assert rgba_off.shape == (200, 480, 4)

            # 3. Dirty-path telemetry: playhead & live EQ updates MUST NOT re-upload buckets!
            grid = _make_beat_grid(frames, bpm=120.0)
            st_live = _make_single_clip_state(
                frames,
                width=480,
                height=200,
                fpp=180.0,
                beat_grid=grid,
                digest_char="f",
            )
            ctrl = TimelineController(st_live)
            rgba_base = renderer.render_rgba(st_live, {"clip_a": mm_sin}, width=480, height=200)
            uploads_after_init = renderer.engine.bucket_upload_count

            # 10 playhead ticks + 4 live EQ updates + beatgrid slip -> ZERO bucket re-uploads!
            for tick in range(1, 11):
                ctrl.set_playhead_frame(tick * 4_000)
                rgba_tick = renderer.render_rgba(st_live, {"clip_a": mm_sin}, width=480, height=200)
                assert renderer.engine.bucket_upload_count == uploads_after_init
            assert not np.array_equal(rgba_tick, rgba_base)

            for gain in (-3.0, -6.0, -12.0, 6.0):
                ctrl.set_clip_isolator(
                    "clip_a",
                    IsolatorSettings(mid_gain_db=gain),
                    record_undo=False,
                )
                renderer.render_rgba(st_live, {"clip_a": mm_sin}, width=480, height=200)
                assert renderer.engine.bucket_upload_count == uploads_after_init

            ctrl.set_beatgrid_slip("track_a", 1_200, record_undo=False)
            renderer.render_rgba(st_live, {"clip_a": mm_sin}, width=480, height=200)
            assert renderer.engine.bucket_upload_count == uploads_after_init

            # Zooming changes mipmap slice -> bucket_upload_count MUST increment by 1
            ctrl.zoom_at_pixel(240.0, 0.5)
            renderer.render_rgba(st_live, {"clip_a": mm_sin}, width=480, height=200)
            assert renderer.engine.bucket_upload_count == uploads_after_init + 1

    def test_hidpi_render_readonly_state_trimmed_warp_and_scissor_containment(
        self,
        tmp_path: Path,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        _adapter, device = wgpu_device
        frames = SR * 4  # 192_000
        # Audio with sharp mid-band burst at track frame 96_000 (clip-relative 48_000 when in=48k)
        audio = np.zeros(frames, dtype=np.float32)
        audio[96_000 : 96_000 + 1_024] = _make_sine(1_500.0, 1_024, amplitude=0.95)
        msmp_path = _build_mipmap_file(tmp_path, "trim_warp", audio, digest_char="c")

        track = SourceTrackRef(
            track_id="t1",
            audio_sha256=_digest("c"),
            original_filename="trim.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
        )
        # Trimmed clip [48_000..144_000] (len=96_000) with warp anchor at frame 0 (header edge!)
        # AND interior warp mapping clip-relative 48_000 -> 64_000
        clip = StemClip(
            clip_id="c_trim",
            track_id="t1",
            stem_kind=StemKind.OTHER,
            source_in_frame=48_000,
            source_out_frame=144_000,
            timeline_offset_frames=0,
            time_map=(
                WarpAnchor(0, 0),
                WarpAnchor(48_000, 64_000),
                WarpAnchor(96_000, 96_000),
            ),
        )
        manifest = MashupProjectManifest(
            project_id="p_trim",
            title="Trimmed Warp",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(clip,),
        )
        header_w = 132.0
        fpp = 256.0
        vp = TimelineViewport(
            sample_rate_hz=SR,
            start_frame=0.0,
            frames_per_pixel=fpp,
            viewport_width_px=640.0,
            viewport_height_px=240.0,
            timeline_left_px=header_w,
        )
        state = TimelineState(
            manifest=manifest,
            viewport=vp,
            layout_config=TimelineLayoutConfig(header_width_px=header_w),
            selected_warp_anchor=("c_trim", 0),
        )
        vp_snapshot = state.viewport

        with (
            OffscreenTimelineRenderer(device=device, width=640, height=240) as renderer,
            MemoryMappedMipmap.open(msmp_path) as mm,
        ):
            # 1. At 1x, trimmed + warped burst lands at x = 132 + 64_000 / 256 = 382
            rgba_1x = renderer.render_rgba(state, {"c_trim": mm}, width=640, height=240)
            lane = state.compute_layout().lanes[0]
            cy = round(lane.y + 0.5 * lane.height)
            burst_x = int(np.argmax(rgba_1x[cy, 150:600, 1])) + 150
            assert abs(burst_x - round(header_w + 64_000.0 / fpp)) <= 4

            # 2. Scissor containment: selected gold WarpAnchor diamond at x = 132.0 MUST NOT
            #    bleed yellow pixels left into header gutter [120..131]!
            marker_y = round(lane.y + min(14.0, lane.height * 0.25))
            header_strip = rgba_1x[marker_y - 4 : marker_y + 5, 120:131, :3]
            lane_edge_strip = rgba_1x[marker_y - 4 : marker_y + 5, 132:139, :3]
            assert int(header_strip[:, :, 0].max()) < 65  # Dark header only, zero gold bleed
            assert int(lane_edge_strip[:, :, 0].max()) > 200  # Gold diamond present inside lane!

            # 3. HiDPI 2.0x render produces exact (2*H, 2*W, 4) and re-selects LOD cleanly
            uploads_1x = renderer.engine.bucket_upload_count
            rgba_2x = renderer.render_rgba(
                state,
                {"c_trim": mm},
                width=320,
                height=180,
                pixel_ratio=2.0,
            )
            assert rgba_2x.shape == (360, 640, 4)
            assert renderer.engine.bucket_upload_count == uploads_1x + 1
            # Render MUST NOT mutate state.viewport when target size differs!
            assert state.viewport == vp_snapshot

            # 4. Tiny height (< rulers_total_height_px=46) and tiny width (< header_w=132)
            rgba_tiny_h = renderer.render_rgba(state, {"c_trim": mm}, width=640, height=30)
            assert rgba_tiny_h.shape == (30, 640, 4)
            rgba_tiny_w = renderer.render_rgba(state, {"c_trim": mm}, width=80, height=200)
            assert rgba_tiny_w.shape == (200, 80, 4)
            assert state.viewport == vp_snapshot


# ---------------------------------------------------------------------------
# 3. Headless PySide6 `WaveformTimelineWidget(QRenderWidget)` Lifecycle & UX Tests
# ---------------------------------------------------------------------------


class TestWaveformTimelineWidget:
    def test_qsplitter_embedding_events_signals_fast_path_and_cleanup(
        self,
        tmp_path: Path,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        adapter, device = wgpu_device
        frames = SR * 8
        grid = _make_beat_grid(frames, bpm=120.0)
        phrases = _make_phrases_from_grid(
            grid,
            (
                (PhraseLabel.INTRO, 0, 2),
                (PhraseLabel.CHORUS, 2, 4),
            ),
        )
        audio = _make_sine(1_200.0, frames)
        msmp_path = _build_mipmap_file(tmp_path, "qt_widget", audio, digest_char="b")

        track = SourceTrackRef(
            track_id="t1",
            audio_sha256=_digest("b"),
            original_filename="qt.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
            beat_grid=grid,
            phrases=phrases,
        )
        clip = StemClip(
            clip_id="c1",
            track_id="t1",
            stem_kind=StemKind.VOCALS,
            source_out_frame=frames,
        )
        manifest = MashupProjectManifest(
            project_id="p_qt",
            title="Qt Widget",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(clip,),
        )
        state = TimelineState(
            manifest=manifest,
            viewport=TimelineViewport(
                sample_rate_hz=SR,
                start_frame=0.0,
                frames_per_pixel=600.0,
                viewport_width_px=640.0,
                viewport_height_px=300.0,
                timeline_left_px=132.0,
            ),
        )

        mm = MemoryMappedMipmap.open(msmp_path)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        sidebar = QtWidgets.QWidget()
        widget = WaveformTimelineWidget(state, device=device, adapter=adapter)
        assert isinstance(widget, QtWidgets.QWidget)
        assert widget.sizeHint().width() > 0
        assert widget.minimumSizeHint().height() > 0

        splitter.addWidget(sidebar)
        splitter.addWidget(widget)
        splitter.resize(800, 320)
        splitter.setSizes([160, 640])
        splitter.show()
        qt_app.processEvents()

        # Bind mipmap by (track_id, stem_kind)
        widget.bind_track_stem_mipmap("t1", StemKind.VOCALS, mm)
        widget._draw_frame()
        uploads_after_first = widget.gpu_engine.bucket_upload_count
        assert uploads_after_first >= 1

        # Record signals
        moved_events: list[tuple[str, int]] = []
        mode_events: list[tuple[str, str]] = []
        iso_events: list[tuple[str, IsolatorSettings]] = []
        slip_events: list[tuple[str, int]] = []
        warp_events: list[tuple[str, tuple[WarpAnchor, ...]]] = []
        scrub_events: list[int] = []
        vp_events: list[tuple[float, float]] = []

        widget.clip_moved.connect(lambda cid, off: moved_events.append((cid, off)))
        widget.lane_mode_changed.connect(lambda tid, m: mode_events.append((tid, m)))
        widget.isolator_changed.connect(lambda cid, iso: iso_events.append((cid, iso)))
        widget.beatgrid_slipped.connect(lambda tid, s: slip_events.append((tid, s)))
        widget.warp_anchors_changed.connect(lambda cid, w: warp_events.append((cid, w)))
        widget.playhead_scrubbed.connect(lambda f: scrub_events.append(f))
        widget.viewport_changed.connect(lambda s, fpp: vp_events.append((s, fpp)))

        # 1. Live playhead & EQ redraws skip bucket re-upload
        widget.set_playhead_frame(24_000)
        widget._draw_frame()
        widget.set_clip_isolator("c1", IsolatorSettings(low_kill=True), record_undo=False)
        widget._draw_frame()
        assert widget.gpu_engine.bucket_upload_count == uploads_after_first
        assert len(iso_events) == 1
        assert iso_events[0][1].low_kill is True

        # 2. Synthetic wheel zoom event
        fpp_before = widget.state.viewport.frames_per_pixel
        wheel_ev = QtGui.QWheelEvent(
            QtCore.QPointF(300.0, 100.0),
            QtCore.QPointF(300.0, 100.0),
            QtCore.QPoint(0, 0),
            QtCore.QPoint(0, 120),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        widget.wheelEvent(wheel_ev)
        assert widget.state.viewport.frames_per_pixel < fpp_before
        assert len(vp_events) == 1

        # 3. Synthetic click on track left-gutter header toggles lane mode
        lane0 = widget.state.compute_layout().lanes[0]
        hdr_pt = QtCore.QPointF(lane0.header_x + 20.0, lane0.y + 20.0)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                hdr_pt,
                hdr_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert mode_events[-1] == ("t1", LaneDisplayMode.EXPANDED_STACKED.value)

        # Cycle back to collapsed for clip drag / warp tests
        widget.set_track_lane_mode("t1", LaneDisplayMode.COLLAPSED)

        # 4. Synthetic ruler click scrubs playhead
        ruler_pt = QtCore.QPointF(260.0, 12.0)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                ruler_pt,
                ruler_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        widget.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                ruler_pt,
                ruler_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert len(scrub_events) == 1
        assert scrub_events[0] > 0

        # 5. Synthetic Alt+drag clip fine nudge + Ctrl+Z undo + Ctrl+Y redo
        lane_c = widget.state.compute_layout().lanes[0]
        clip_pt = QtCore.QPointF(lane_c.x + 80.0, lane_c.y + 40.0)
        drag_pt = QtCore.QPointF(lane_c.x + 120.0, lane_c.y + 40.0)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                clip_pt,
                clip_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                drag_pt,
                drag_pt,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.AltModifier,
            )
        )
        widget.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                drag_pt,
                drag_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert len(moved_events) >= 1
        assert moved_events[-1][1] > 0
        moved_offset = widget.manifest.clips[0].timeline_offset_frames

        # Ctrl+Z undoes move back to 0; Ctrl+Y redoes it
        widget.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Z,
                QtCore.Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert widget.manifest.clips[0].timeline_offset_frames == 0
        widget.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Y,
                QtCore.Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert widget.manifest.clips[0].timeline_offset_frames == moved_offset

        # 6. Double-click on clip pins a WarpAnchor; Shift+drag slips beatgrid
        pin_pt = QtCore.QPointF(lane_c.x + 150.0, lane_c.y + 40.0)
        widget.mouseDoubleClickEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonDblClick,
                pin_pt,
                pin_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert len(warp_events) == 1
        assert len(warp_events[0][1]) == 1

        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pin_pt,
                pin_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.ShiftModifier,
            )
        )
        slip_pt = QtCore.QPointF(lane_c.x + 170.0, lane_c.y + 40.0)
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                slip_pt,
                slip_pt,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.ShiftModifier,
            )
        )
        widget.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                slip_pt,
                slip_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert len(slip_events) >= 1
        assert slip_events[-1][1] != 0

        # 7. Offscreen screenshot convenience + PNG export must NOT mutate live widget viewport!
        vp_before_offscreen = widget.state.viewport
        rgba = widget.render_offscreen_rgba(width=320, height=180)
        assert rgba.shape == (180, 320, 4)
        assert widget.state.viewport == vp_before_offscreen
        png_path = save_rgba_png(rgba, tmp_path / "preview.png")
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # 8. Zero signal spam while magnetically latched, non-active button release ignored,
        #    Escape cancel, Delete warp anchor, header right-click safety, & undo lane_mode_changed
        manifest_events: list[MashupProjectManifest] = []
        widget.manifest_changed.connect(manifest_events.append)

        # Reset clip offset to 0 with warp anchor at frame 0 (x == lane.x)
        widget.controller.move_clip("c1", 0, fine_nudge=True)
        widget.controller.pin_warp_anchor("c1", 0, 0)
        lane_now = widget.state.compute_layout().lanes[0]
        marker_y = lane_now.y + min(14.0, lane_now.height * 0.25)

        # Right-clicking inside header gutter edge (lane.x - 4) MUST NOT delete anchor at lane.x!
        anchors_before_rclick = widget.manifest.clips[0].time_map
        hdr_edge_pt = QtCore.QPointF(lane_now.x - 4.0, marker_y)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                hdr_edge_pt,
                hdr_edge_pt,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert widget.manifest.clips[0].time_map == anchors_before_rclick

        # Delete key removes currently selected warp anchor
        warp_count_before = len(widget.manifest.clips[0].time_map)
        widget.controller.set_selected_warp_anchor(("c1", 0))
        widget.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Delete,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert len(widget.manifest.clips[0].time_map) == warp_count_before - 1

        # Drag clip inside magnetic snap capture zone: 5 stationary/latched moves -> NO spam!
        # Chorus boundary includes Track 1's current beatgrid slip from Step 6!
        cur_grid = widget.manifest.tracks[0].beat_grid
        assert cur_grid is not None
        bar2_slipped = cur_grid.downbeats[2].sample_frame + cur_grid.slip_offset_frames
        fpp_cur = widget.state.viewport.frames_per_pixel
        dx_to_bar2 = float(bar2_slipped) / fpp_cur
        start_pt = QtCore.QPointF(lane_now.x + 40.0, lane_now.y + 40.0)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                start_pt,
                start_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        moved_before_latch = len(moved_events)
        manifest_before_latch = len(manifest_events)
        # First move snaps onto slipped bar2; next 4 tiny moves stay magnetically latched!
        for jitter_px in (0.0, 2.0, 4.0, -2.0, 3.0):
            pt = QtCore.QPointF(start_pt.x() + dx_to_bar2 + jitter_px, start_pt.y())
            widget.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove,
                    pt,
                    pt,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
        assert widget.manifest.clips[0].timeline_offset_frames == bar2_slipped
        assert len(moved_events) == moved_before_latch + 1
        assert len(manifest_events) == manifest_before_latch + 1

        # Releasing RightButton during LeftButton drag MUST be ignored!
        widget.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                start_pt,
                start_pt,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        mode_after_right_release = widget.state.interaction_mode
        assert mode_after_right_release is TimelineInteractionMode.DRAGGING_CLIP

        # Pressing Escape cancels drag and reverts clip offset to 0
        widget.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        mode_after_escape = widget.state.interaction_mode
        assert mode_after_escape is TimelineInteractionMode.IDLE
        assert widget.manifest.clips[0].timeline_offset_frames == 0

        # Ctrl+Z / Ctrl+Y emit lane_mode_changed when undoing/redoing a lane mode toggle
        widget.set_track_lane_mode("t1", LaneDisplayMode.OVERLAID)
        mode_events.clear()
        widget.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Z,
                QtCore.Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert mode_events[-1] == ("t1", LaneDisplayMode.COLLAPSED.value)
        widget.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Y,
                QtCore.Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert mode_events[-1] == ("t1", LaneDisplayMode.OVERLAID.value)

        # 9. Zero-size guard + idempotent dispose/close + caller mipmap remains open
        widget.resize(0, 0)
        qt_app.processEvents()
        widget._draw_frame()  # Must skip cleanly without error

        widget.dispose()
        widget.dispose()  # Idempotent
        assert widget.is_disposed is True
        splitter.close()
        qt_app.processEvents()

        # Caller-owned mipmap must NOT have been closed by widget.dispose()
        assert mm.is_closed is False
        mm.close()
        assert mm.is_closed is True


# ---------------------------------------------------------------------------
# 7. GPU HUD Typography & Clip Duplicate / Delete / Context Menu Tests
# ---------------------------------------------------------------------------


class TestGpuHudTypographyAndClipEditing:
    def test_gpu_hud_text_renders_labels_preserving_scissor_and_fast_path(
        self,
        tmp_path: Path,
        offscreen_renderer: OffscreenTimelineRenderer,
    ) -> None:
        frames = SR * 8
        grid = _make_beat_grid(frames, bpm=120.0)
        phrases = _make_phrases_from_grid(
            grid,
            (
                (PhraseLabel.INTRO, 0, 2),
                (PhraseLabel.CHORUS, 2, 4),
            ),
        )
        audio = _make_sine(1_200.0, frames, amplitude=0.8)
        msmp_path = _build_mipmap_file(tmp_path, "hud_text", audio, digest_char="e")
        track = SourceTrackRef(
            track_id="t_hud",
            audio_sha256=_digest("e"),
            original_filename="Midnight_Club_120bpm.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
            beat_grid=grid,
            phrases=phrases,
        )
        clip = StemClip(
            clip_id="c_hud",
            track_id="t_hud",
            stem_kind=StemKind.DRUMS,
            source_out_frame=frames,
        )
        manifest = MashupProjectManifest(
            project_id="p_hud",
            title="HUD Text",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(clip,),
        )
        state = TimelineState(
            manifest=manifest,
            viewport=TimelineViewport(
                sample_rate_hz=SR,
                start_frame=0.0,
                frames_per_pixel=750.0,
                viewport_width_px=640.0,
                viewport_height_px=300.0,
                timeline_left_px=132.0,
            ),
            lane_modes={"t_hud": LaneDisplayMode.EXPANDED_STACKED},
            playhead_frame=SR * 3,
        )
        with MemoryMappedMipmap.open(msmp_path) as mm:
            uploads_before = offscreen_renderer.engine.bucket_upload_count
            rgba = offscreen_renderer.render_rgba(
                state, {("t_hud", StemKind.DRUMS): mm}, width=640, height=300
            )
            uploads_after_first = offscreen_renderer.engine.bucket_upload_count
            assert uploads_after_first == uploads_before + 1

            # 1. Top-left PHRASE / BARS labels rendered brightly
            assert int(rgba[4:22, 10:56, :3].max()) > 120
            assert int(rgba[26:44, 10:42, :3].max()) > 80

            # 2. Phrase ruler INTRO label rendered inside phrase block
            assert int(rgba[4:22, 138:192, :3].max()) > 220

            # 3. Left track header + DRUMS sub-lane labels rendered crisply inside x <= 100
            lanes = state.compute_layout().lanes
            hdr_lane = lanes[0]
            drums_lane = lanes[1]
            assert int(rgba[round(hdr_lane.y) : round(hdr_lane.bottom), 14:98, :3].max()) > 200
            assert int(rgba[round(drums_lane.y) : round(drums_lane.bottom), 14:70, :3].max()) > 170

            # 4. Right edge of header gutter x in [120..131] remains strictly dark (scissor check)
            assert int(rgba[round(drums_lane.y) : round(drums_lane.bottom), 120:131, :3].max()) < 65

            # 5. Mutating playhead & EQ isolator updates HUD badge WITHOUT bucket re-upload!
            killed_clip = StemClip(
                clip_id="c_hud",
                track_id="t_hud",
                stem_kind=StemKind.DRUMS,
                source_out_frame=frames,
                isolator=IsolatorSettings(low_kill=True),
            )
            state2 = TimelineState(
                manifest=MashupProjectManifest(
                    project_id="p_hud",
                    title="HUD Text",
                    sample_rate_hz=SR,
                    tracks=(track,),
                    clips=(killed_clip,),
                ),
                viewport=state.viewport,
                lane_modes=state.lane_modes,
                playhead_frame=SR * 5,
            )
            rgba2 = offscreen_renderer.render_rgba(
                state2, {("t_hud", StemKind.DRUMS): mm}, width=640, height=300
            )
            assert offscreen_renderer.engine.bucket_upload_count == uploads_after_first
            # Red KILL L badge renders inside drums sub-lane header row 2
            y0 = round(drums_lane.y) + 18
            y1 = min(round(drums_lane.bottom), y0 + 20)
            assert int(rgba2[y0:y1, 14:70, 0].max()) > 190

    def test_duplicate_remove_clip_undo_redo_delete_key_and_context_menu(
        self,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        adapter, device = wgpu_device
        frames = SR * 4
        track = SourceTrackRef(
            track_id="t1",
            audio_sha256=_digest("f"),
            original_filename="clip_edit_test.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
        )
        clip = StemClip(
            clip_id="c1",
            track_id="t1",
            stem_kind=StemKind.FULL_MIX,
            source_out_frame=frames,
            timeline_offset_frames=0,
        )
        manifest = MashupProjectManifest(
            project_id="p_edit",
            title="Clip Edit",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(clip,),
        )
        widget = WaveformTimelineWidget(
            TimelineState(manifest=manifest), device=device, adapter=adapter
        )
        widget.resize(640, 260)
        widget.show()
        qt_app.processEvents()
        try:
            removed_ids: list[str] = []
            ctx_events: list[tuple[object, QtCore.QPoint]] = []
            widget.clip_removed.connect(removed_ids.append)
            widget.context_menu_requested.connect(lambda cid, pt: ctx_events.append((cid, pt)))

            def _clip_count() -> int:
                return len(widget.manifest.clips)

            # Duplicate selected clip -> placed immediately after original clip end
            widget.controller.set_selected_clip("c1")
            cloned = widget.duplicate_selected_clip()
            assert cloned is not None
            assert cloned.clip_id != "c1"
            assert cloned.timeline_offset_frames == frames
            assert _clip_count() == 2
            assert widget.state.selected_clip_id == cloned.clip_id

            # Undo / redo duplicate cleanly
            assert widget.undo() is True
            assert _clip_count() == 1
            assert widget.redo() is True
            assert _clip_count() == 2

            # Delete key with NO selected warp anchor removes selected clip & emits clip_removed
            widget.controller.set_selected_warp_anchor(None)
            widget.controller.set_selected_clip(cloned.clip_id)
            widget.keyPressEvent(
                QtGui.QKeyEvent(
                    QtCore.QEvent.Type.KeyPress,
                    QtCore.Qt.Key.Key_Delete,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            assert _clip_count() == 1
            assert removed_ids == [cloned.clip_id]

            # Undo restores removed clip cleanly
            assert widget.undo() is True
            assert _clip_count() == 2

            # Right-click on lane area (away from any warp anchor) emits context_menu_requested
            lane = widget.state.compute_layout().lanes[0]
            click_pt = QtCore.QPointF(lane.x + 25.0, lane.y + 0.5 * lane.height)
            widget.mousePressEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    click_pt,
                    click_pt,
                    QtCore.Qt.MouseButton.RightButton,
                    QtCore.Qt.MouseButton.RightButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            assert len(ctx_events) == 1
        finally:
            widget.dispose()
            widget.close()
            qt_app.processEvents()

    def test_hud_unicode_folding_empty_workspace_card_and_vertical_scroll(
        self,
        qt_app: QtWidgets.QApplication,
        offscreen_renderer: OffscreenTimelineRenderer,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    ) -> None:
        # 1. Diacritics fold cleanly to uppercase ASCII without blank holes
        assert _short_track_display_name("Café_Nuit_東京_128.wav") == "CAFE NUIT 128"
        assert _short_track_display_name("Über_Grün-Mix.flac") == "UBER GRUN MIX"

        # 2. Empty workspace renders centered onboarding card + bright HUD typography
        empty_state = TimelineState(
            manifest=MashupProjectManifest(project_id="empty_hud", title="Empty"),
            viewport=TimelineViewport(
                sample_rate_hz=SR,
                viewport_width_px=720.0,
                viewport_height_px=320.0,
            ),
        )
        rgba_empty = offscreen_renderer.render_rgba(empty_state, {}, width=720, height=320)
        assert rgba_empty.shape == (320, 720, 4)
        # Centered empty-state headline pixels exist inside lane area (x > header_w, y > rulers)
        assert int(rgba_empty[90:230, 200:640, :3].max()) > 180

        # 3. Vertical scroll sync emits metrics and updates scroll_y without bucket re-uploads
        adapter, device = wgpu_device
        tracks = tuple(
            SourceTrackRef(
                track_id=f"t{i}",
                audio_sha256=_digest(hex(i)[-1]),
                original_filename=f"Track_{i}.wav",
                duration_frames=SR * 4,
                sample_rate_hz=SR,
            )
            for i in range(6)
        )
        clips = tuple(
            StemClip(
                clip_id=f"c{i}",
                track_id=f"t{i}",
                stem_kind=StemKind.FULL_MIX,
                source_out_frame=SR * 4,
                timeline_offset_frames=0,
            )
            for i in range(6)
        )
        tall_manifest = MashupProjectManifest(
            project_id="p_scroll",
            title="Tall",
            sample_rate_hz=SR,
            tracks=tracks,
            clips=clips,
        )
        widget = WaveformTimelineWidget(
            TimelineState(manifest=tall_manifest), device=device, adapter=adapter
        )
        widget.resize(640, 240)
        widget.show()
        qt_app.processEvents()
        try:
            scroll_events: list[tuple[float, float, float]] = []
            widget.scroll_metrics_changed.connect(
                lambda sy, msy, ph: scroll_events.append((sy, msy, ph))
            )
            sy0, max_sy, page_h = widget.scroll_metrics()
            assert sy0 == 0.0
            assert max_sy > 100.0
            assert page_h > 100.0

            widget.set_scroll_y(80.0)
            assert widget.state.viewport.scroll_y_px == pytest.approx(80.0)
            assert len(scroll_events) >= 1
            assert scroll_events[-1][0] == pytest.approx(80.0)
        finally:
            widget.dispose()
            widget.close()
            qt_app.processEvents()


def test_two_stem_expanded_stacked_omits_blank_sublanes_and_clears_stale_selection() -> None:
    """P2-1: 2-stem EXPANDED_STACKED emits only 2 sublanes; set_manifest clears stale selection."""
    frames = SR * 4
    track = SourceTrackRef(
        track_id="trk-2stem",
        audio_sha256=_digest("9"),
        original_filename="two_stem.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
    )
    clip_vox = StemClip(
        clip_id="c-vox",
        track_id="trk-2stem",
        stem_kind=StemKind.VOCALS,
        source_out_frame=frames,
    )
    clip_inst = StemClip(
        clip_id="c-inst",
        track_id="trk-2stem",
        stem_kind=StemKind.INSTRUMENTAL,
        source_out_frame=frames,
    )
    m_two = MashupProjectManifest(
        project_id="p-2stem",
        title="Two Stem",
        sample_rate_hz=SR,
        tracks=(track,),
        clips=(clip_vox, clip_inst),
    )
    state = TimelineState(manifest=m_two)
    controller = TimelineController(state)
    controller.set_track_lane_mode("trk-2stem", LaneDisplayMode.EXPANDED_STACKED)
    layout = state.compute_layout()
    sublane_kinds = [lane.stem_kind for lane in layout.lanes if lane.stem_kind is not None]
    assert sublane_kinds == [StemKind.VOCALS, StemKind.INSTRUMENTAL]

    # Select c-vox, then switch manifest to a project without c-vox -> selected_clip_id cleared!
    state.selected_clip_id = "c-vox"
    empty_manifest = MashupProjectManifest(
        project_id="p-empty",
        title="Empty",
        sample_rate_hz=SR,
    )
    controller.set_manifest(empty_manifest)
    assert state.selected_clip_id is None


def test_beat_ruler_pickup_intro_labels_first_downbeat_as_bar_1(
    offscreen_renderer: OffscreenTimelineRenderer,
) -> None:
    """GPU beat ruler normalizes downbeat bar numbers against bar1_index on pickup-intro tracks."""
    bpm = 120.0
    beat_frames = round(SR * (60.0 / bpm))  # 24_000 frames = 0.5 s

    # 2 pickup beats (bar_index=0, is_downbeat=False) + 4 full bars (bar_index=1..4)
    pickup_beats = [
        BeatMarker(sample_frame=0, time_seconds=0.0, bar_index=0, beat_in_bar=3, is_downbeat=False),
        BeatMarker(
            sample_frame=beat_frames,
            time_seconds=beat_frames / float(SR),
            bar_index=0,
            beat_in_bar=4,
            is_downbeat=False,
        ),
    ]
    for bar_idx in range(1, 5):
        for beat_in_bar in range(1, 5):
            idx = 2 + (bar_idx - 1) * 4 + (beat_in_bar - 1)
            frame_i = idx * beat_frames
            pickup_beats.append(
                BeatMarker(
                    sample_frame=frame_i,
                    time_seconds=frame_i / float(SR),
                    bar_index=bar_idx,
                    beat_in_bar=beat_in_bar,
                    is_downbeat=(beat_in_bar == 1),
                )
            )
    total_frames = 20 * beat_frames

    def _extract_bar_labels(beat_grid: BeatGrid) -> list[str]:
        track = SourceTrackRef(
            track_id="trk-ruler",
            audio_sha256=_digest("7"),
            original_filename="pickup_ruler.wav",
            duration_frames=total_frames,
            sample_rate_hz=SR,
            beat_grid=beat_grid,
        )
        clip = StemClip(
            clip_id="clip-ruler",
            track_id="trk-ruler",
            stem_kind=StemKind.FULL_MIX,
            source_out_frame=total_frames,
            timeline_offset_frames=0,
        )
        state = TimelineState(
            manifest=MashupProjectManifest(
                project_id="proj-ruler",
                title="Ruler Bars",
                sample_rate_hz=SR,
                master_bpm=bpm,
                tracks=(track,),
                clips=(clip,),
            ),
            viewport=TimelineViewport(
                sample_rate_hz=SR,
                viewport_width_px=800.0,
                viewport_height_px=300.0,
                frames_per_pixel=float(total_frames) / 600.0,
            ),
            # Park playhead off-screen right so Bar 1 at 1.0 s is never occluded by playhead
            playhead_frame=total_frames + SR,
        )
        layout = state.compute_layout()
        br = layout.beat_ruler_rect
        _, ruler_glyphs, _ = offscreen_renderer.engine._build_text_instances(
            state, state.viewport, layout, logical_w=800.0, logical_h=300.0
        )
        uv_to_digit = {
            tuple(round(v, 5) for v in _glyph_uv_rect(str(d))): str(d) for d in range(10)
        }
        br_chars: list[tuple[float, str]] = []
        for g in ruler_glyphs:
            cx, cy = float(g[0]), float(g[1])
            if br.y <= cy <= br.bottom and br.x <= cx <= br.right:
                uv_key = tuple(round(float(v), 5) for v in g[4:8])
                if uv_key in uv_to_digit:
                    br_chars.append((cx, uv_to_digit[uv_key]))
        br_chars.sort(key=lambda item: item[0])
        labels: list[str] = []
        cur = ""
        prev_x = -1e9
        for cx, ch in br_chars:
            if cur and (cx - prev_x) > 10.0:
                labels.append(cur)
                cur = ch
            else:
                cur += ch
            prev_x = cx
        if cur:
            labels.append(cur)
        return labels

    pickup_grid = BeatGrid(
        sample_rate_hz=SR,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=tuple(pickup_beats),
        first_downbeat_frame=2 * beat_frames,
    )
    assert _extract_bar_labels(pickup_grid) == ["1", "2", "3", "4"]

    # Non-pickup baseline (first downbeat has bar_index=0) must also label ["1", "2", "3", "4"]
    normal_beats = tuple(
        BeatMarker(
            sample_frame=i * beat_frames,
            time_seconds=(i * beat_frames) / float(SR),
            bar_index=i // 4,
            beat_in_bar=(i % 4) + 1,
            is_downbeat=(i % 4 == 0),
        )
        for i in range(16)
    )
    normal_grid = BeatGrid(
        sample_rate_hz=SR,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=normal_beats,
        first_downbeat_frame=0,
    )
    assert _extract_bar_labels(normal_grid) == ["1", "2", "3", "4"]


# ---------------------------------------------------------------------------
# 4. Goal 2 Slice C Forensic Remediation Regression Tests
#    (C1-C4, H3, H14, M1-M4, L5-L6)
# ---------------------------------------------------------------------------


def test_c1_c2_m1_warped_trim_source_origin_anchor_hygiene_and_short_clip_bounds() -> None:
    """C1, C2, M1: Warped trims keep source_origin, avoid anchor bloat, and bound short clips."""
    frames = SR * 4  # 192_000
    track = SourceTrackRef(
        track_id="trk-trim",
        audio_sha256=_digest("a"),
        original_filename="warped_trim.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
    )
    # C1: First anchor has source_origin=1000 > 0, target_frame=0 (valid contract!)
    clip_c1 = StemClip(
        clip_id="c-origin",
        track_id="trk-trim",
        stem_kind=StemKind.VOCALS,
        source_in_frame=0,
        source_out_frame=48_000,
        timeline_offset_frames=0,
        time_map=(
            WarpAnchor(1_000, 0, pinned=True),
            WarpAnchor(48_000, 47_000, pinned=True),
        ),
    )
    # C2: Warped clip starting at source_in=24_000, source_out=96_000 for multi-tick trims
    clip_c2 = StemClip(
        clip_id="c-drag",
        track_id="trk-trim",
        stem_kind=StemKind.OTHER,
        source_in_frame=24_000,
        source_out_frame=96_000,
        timeline_offset_frames=24_000,
        time_map=(
            WarpAnchor(0, 0, pinned=True),
            WarpAnchor(36_000, 42_000, pinned=True),
            WarpAnchor(72_000, 72_000, pinned=False),
        ),
    )
    # M1: Short clip (< 256 frames)
    clip_short = StemClip(
        clip_id="c-short",
        track_id="trk-trim",
        stem_kind=StemKind.DRUMS,
        source_in_frame=1_000,
        source_out_frame=1_100,  # len = 100 < 256
        timeline_offset_frames=1_000,
    )
    manifest = MashupProjectManifest(
        project_id="proj-trim",
        title="Trim Regressions",
        sample_rate_hz=SR,
        tracks=(track,),
        clips=(clip_c1, clip_c2, clip_short),
    )
    state = TimelineState(manifest=manifest)
    ctrl = TimelineController(state)

    # C1: trim_clip_out on clip with (1000, 0) must NOT crash with duplicate target_frame=0
    out_c1, _ = ctrl.trim_clip_out("c-origin", 30_000, fine_nudge=True, record_undo=False)
    assert out_c1.source_out_frame == 31_000
    assert out_c1.time_map[0] == WarpAnchor(1_000, 0, pinned=True)
    assert ClipTimeMap.from_clip(out_c1).source_origin == 1_000

    # C2: 30 sequential outward trim_clip_out calls and 20 leftward trim_clip_in calls must NOT
    #     pollute time_map with junk WarpAnchors!
    base_c2 = state.clip_by_id("c-drag")
    assert base_c2 is not None
    for step in range(1, 31):
        res_out, _ = ctrl.trim_clip_out(
            "c-drag",
            24_000 + 72_000 + step * 1_000,
            fine_nudge=True,
            record_undo=False,
            base_clip=base_c2,
        )
        assert len(res_out.time_map) <= 3

    # Also without base_clip (sequential API calls) collinear unpinned tail pruning prevents bloat
    for step in range(1, 15):
        res_seq, _ = ctrl.trim_clip_out(
            "c-drag",
            24_000 + 102_000 + step * 1_000,
            fine_nudge=True,
            record_undo=False,
        )
        assert len(res_seq.time_map) <= 3

    base_left = state.clip_by_id("c-drag")
    assert base_left is not None
    for step in range(1, 15):
        res_in, _ = ctrl.trim_clip_in(
            "c-drag",
            24_000 - step * 1_000,
            fine_nudge=True,
            record_undo=False,
            base_clip=base_left,
        )
        assert len(res_in.time_map) <= 4

    # M1: Trimming a 100-frame clip (< 256) inward must NOT expand its length!
    sh_in, _ = ctrl.trim_clip_in("c-short", 1_050, fine_nudge=True, record_undo=False)
    assert sh_in.source_out_frame - sh_in.source_in_frame == 100
    assert sh_in.source_in_frame == 1_000
    sh_out, _ = ctrl.trim_clip_out("c-short", 1_050, fine_nudge=True, record_undo=False)
    assert sh_out.source_out_frame - sh_out.source_in_frame == 100
    assert sh_out.source_out_frame == 1_100

    # M1: Warped trim_clip_in extending leftward past timeline frame 0 keeps source/timeline lock
    clip_near0 = StemClip(
        clip_id="c-near0",
        track_id="trk-trim",
        stem_kind=StemKind.BASS,
        source_in_frame=20_000,
        source_out_frame=60_000,
        timeline_offset_frames=5_000,
        time_map=(
            WarpAnchor(0, 0, pinned=True),
            WarpAnchor(40_000, 40_000, pinned=True),
        ),
    )
    st_n0 = TimelineState(
        manifest=MashupProjectManifest(
            project_id="proj-near0",
            title="Near Zero",
            sample_rate_hz=SR,
            tracks=(track,),
            clips=(clip_near0,),
        )
    )
    ctrl_n0 = TimelineController(st_n0)
    trimmed_n0, _ = ctrl_n0.trim_clip_in("c-near0", -10_000, fine_nudge=True, record_undo=False)
    assert trimmed_n0.timeline_offset_frames == 0
    # Exactly 5,000 frames of pre-roll available before frame 0 => source_in_frame == 15_000!
    assert trimmed_n0.source_in_frame == 15_000


def test_c3_fractional_hidpi_odd_size_and_mismatched_texture_scissor_safe(
    tmp_path: Path,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
) -> None:
    """C3: Fractional 1.5x HiDPI odd logical sizes & 1px smaller swapchain textures never crash."""
    import wgpu as wgpu_mod

    _adapter, device = wgpu_device
    frames = SR * 2
    audio = _make_sine(1_000.0, frames)
    msmp_path = _build_mipmap_file(tmp_path, "hidpi_frac", audio, digest_char="4")
    state = _make_single_clip_state(frames, width=801, height=301, fpp=180.0, digest_char="4")

    with (
        OffscreenTimelineRenderer(device=device, width=801, height=301) as renderer,
        MemoryMappedMipmap.open(msmp_path) as mm,
    ):
        # 1. Fractional 1.5x HiDPI on odd logical size 801x301
        rgba = renderer.render_rgba(state, {"clip_a": mm}, width=801, height=301, pixel_ratio=1.5)
        assert rgba.shape == (round(301 * 1.5), round(801 * 1.5), 4)

        # 2. Explicit 1px-smaller physical texture (1201x451 while round(801*1.5)=1202, 452)
        tex = device.create_texture(
            size=(1201, 451, 1),
            format=wgpu_mod.TextureFormat.rgba8unorm,
            usage=wgpu_mod.TextureUsage.RENDER_ATTACHMENT | wgpu_mod.TextureUsage.COPY_SRC,
        )
        try:
            renderer.engine.render_to_texture_view(
                tex.create_view(),
                state,
                {"clip_a": mm},
                logical_width=801.0,
                logical_height=301.0,
                pixel_ratio=1.5,
            )
            device.queue.submit([])
        finally:
            tex.destroy()


def test_c4_h3_m3_m4_l5_l6_widget_drag_transactions_double_click_escape_and_adapter(
    qt_app: QtWidgets.QApplication,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C4, H3, M3, M4, L5, L6: Drag resilience, double-click hygiene, Escape, M3 adapter, L5/L6."""
    import mashup_studio.timeline_wgpu as timeline_wgpu_mod

    adapter, device = wgpu_device
    frames = SR * 8
    grid = _make_beat_grid(frames, bpm=120.0)
    phrases = _make_phrases_from_grid(
        grid,
        ((PhraseLabel.INTRO, 0, 2), (PhraseLabel.CHORUS, 2, 4)),
    )
    track = SourceTrackRef(
        track_id="t1",
        audio_sha256=_digest("5"),
        original_filename="drag.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
        beat_grid=grid,
        phrases=phrases,
    )
    clip = StemClip(
        clip_id="c1",
        track_id="t1",
        stem_kind=StemKind.VOCALS,
        source_out_frame=frames,
        timeline_offset_frames=SR,
    )
    manifest = MashupProjectManifest(
        project_id="p-int",
        title="Interactions",
        sample_rate_hz=SR,
        tracks=(track,),
        clips=(clip,),
    )
    state = TimelineState(
        manifest=manifest,
        viewport=TimelineViewport(
            sample_rate_hz=SR,
            start_frame=0.0,
            frames_per_pixel=600.0,
            viewport_width_px=640.0,
            viewport_height_px=300.0,
            timeline_left_px=132.0,
        ),
    )

    # M3: WaveformTimelineWidget(device=device, adapter=None) must NOT call create_wgpu_device()!
    create_calls = 0

    def _forbid_create_device() -> tuple[wgpu.GPUAdapter, wgpu.GPUDevice]:
        nonlocal create_calls
        create_calls += 1
        raise AssertionError("create_wgpu_device must not be called when device is supplied")

    monkeypatch.setattr(timeline_wgpu_mod, "create_wgpu_device", _forbid_create_device)
    widget_m3 = WaveformTimelineWidget(state, device=device, adapter=None)
    assert create_calls == 0
    widget_m3.dispose()

    widget = WaveformTimelineWidget(state, device=device, adapter=adapter)
    widget.resize(640, 300)
    try:
        lane = widget.state.compute_layout().lanes[0]
        clip_pt = QtCore.QPointF(lane.x + 120.0, lane.y + 40.0)
        move_pt = QtCore.QPointF(lane.x + 160.0, lane.y + 40.0)

        # C4: Mid-drag middle-click and focusOutEvent never leak an open undo transaction
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                clip_pt,
                clip_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert bool(widget.controller.undo_stack.in_transaction) is True
        # Secondary middle-click mid-drag must be ignored (transaction remains clean)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                clip_pt,
                clip_pt,
                QtCore.Qt.MouseButton.MiddleButton,
                QtCore.Qt.MouseButton.LeftButton | QtCore.Qt.MouseButton.MiddleButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        mid_mode = widget.state.interaction_mode
        assert mid_mode == TimelineInteractionMode.DRAGGING_CLIP
        # FocusOut cleans up active drag & commits/closes transaction cleanly
        widget.focusOutEvent(QtGui.QFocusEvent(QtCore.QEvent.Type.FocusOut))
        assert not widget.controller.undo_stack.in_transaction
        end_mode = widget.state.interaction_mode
        assert end_mode == TimelineInteractionMode.IDLE

        # Subsequent drag succeeds without ContractValidationError
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                clip_pt,
                clip_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                move_pt,
                move_pt,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.AltModifier,
            )
        )
        widget.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                move_pt,
                move_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.AltModifier,
            )
        )
        assert widget.controller.undo_stack.in_transaction is False

        # H3: Double-click on clip (preceded by click 2's mousePressEvent) cancels Move transaction
        #     and records clean "Pin warp anchor" undo entry; subsequent twitch does NOT move clip!
        c_before_dbl = widget.state.clip_by_id("c1")
        assert c_before_dbl is not None
        off_before_dbl = c_before_dbl.timeline_offset_frames
        dbl_pt = QtCore.QPointF(lane.x + 180.0, lane.y + 40.0)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                dbl_pt,
                dbl_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert bool(widget.controller.undo_stack.in_transaction) is True
        widget.mouseDoubleClickEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonDblClick,
                dbl_pt,
                dbl_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )

        def _mode() -> TimelineInteractionMode:
            return widget.state.interaction_mode

        assert not widget.controller.undo_stack.in_transaction
        assert _mode() is TimelineInteractionMode.IDLE
        assert (widget.controller.undo_stack.undo_description or "").startswith("Pin warp anchor")
        # 5 px twitch after double-click must NOT move the clip
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(dbl_pt.x() + 5.0, dbl_pt.y()),
                QtCore.QPointF(dbl_pt.x() + 5.0, dbl_pt.y()),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        c_after_twitch = widget.state.clip_by_id("c1")
        assert c_after_twitch is not None
        assert c_after_twitch.timeline_offset_frames == off_before_dbl

        # H3: Double-click on phrase block resets SCRUBBING_PLAYHEAD so twitch won't scrub away
        pr = widget.state.compute_layout().phrase_ruler_rect
        ch_phrase = phrases[1]
        ph_x = widget.state.viewport.frame_to_x(
            float(ch_phrase.start_frame + off_before_dbl + SR // 4)
        )
        assert pr.x < ph_x < pr.right
        ph_pt = QtCore.QPointF(ph_x, pr.y + 8.0)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                ph_pt,
                ph_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.SCRUBBING_PLAYHEAD
        widget.mouseDoubleClickEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonDblClick,
                ph_pt,
                ph_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.IDLE
        expected_ph = ch_phrase.start_frame + off_before_dbl
        assert widget.state.playhead_frame == expected_ph
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(ph_pt.x() + 40.0, ph_pt.y()),
                QtCore.QPointF(ph_pt.x() + 40.0, ph_pt.y()),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert widget.state.playhead_frame == expected_ph

        # M4: Escape cancels PANNING / SCRUBBING_PLAYHEAD and resets cursor to ArrowCursor
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                clip_pt,
                clip_pt,
                QtCore.Qt.MouseButton.MiddleButton,
                QtCore.Qt.MouseButton.MiddleButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.PANNING
        widget.setCursor(QtCore.Qt.CursorShape.SizeHorCursor)
        widget.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Escape,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.IDLE
        assert widget.cursor().shape() == QtCore.Qt.CursorShape.ArrowCursor

        # L6: duplicate_selected_clip and remove_selected_clip emit scroll_metrics_changed
        scroll_emits: list[tuple[float, float, float]] = []
        widget.scroll_metrics_changed.connect(
            lambda sy, msy, ph: scroll_emits.append((sy, msy, ph))
        )
        widget.controller.set_selected_clip("c1")
        dup = widget.duplicate_selected_clip()
        assert dup is not None
        assert len(scroll_emits) >= 1
        emits_before_rm = len(scroll_emits)
        assert widget.remove_selected_clip() is not None
        assert len(scroll_emits) > emits_before_rm

        # L5: Negative beatgrid slip pushing phrases end <= 0 must NOT phantom-hit at frame 0
        slip_past_intro = -(phrases[0].end_frame + SR * 2)
        widget.controller.set_beatgrid_slip("t1", slip_past_intro, record_undo=False)
        widget.controller.move_clip("c1", 0, fine_nudge=True, record_undo=False)
        layout_neg = widget.state.compute_layout()
        hit_chorus = layout_neg.hit_test_phrase_block(
            layout_neg.phrase_ruler_rect.x + 0.5,
            layout_neg.phrase_ruler_rect.y + 8.0,
            widget.state.viewport,
            widget.state.track_by_id("t1"),
            ref_shift_frames=slip_past_intro,
        )
        assert hit_chorus is not None
        assert hit_chorus.phrase_index == 1  # Intro (phrase 0) skipped cleanly!
        slip_past_all = -(phrases[-1].end_frame + SR * 2)
        hit_zero = layout_neg.hit_test_phrase_block(
            layout_neg.phrase_ruler_rect.x + 0.5,
            layout_neg.phrase_ruler_rect.y + 8.0,
            widget.state.viewport,
            widget.state.track_by_id("t1"),
            ref_shift_frames=slip_past_all,
        )
        assert hit_zero is None
    finally:
        widget.dispose()
        qt_app.processEvents()


def test_h14_m2_cue_markers_tempo_automation_header_clamp_and_scrolled_loop_bar(
    offscreen_renderer: OffscreenTimelineRenderer,
) -> None:
    """H14 & M2: Cues honor tempo_automation, never bleed into header, and render scrolled loops."""
    from mashup_studio.contracts import CueKind, CueMarker, TempoAutomationPoint
    from mashup_studio.timeline_state import (
        master_beat_to_timeline_frame,
        timeline_frames_to_master_beats,
    )

    tempo_auto = (
        TempoAutomationPoint(position_beats=0.0, bpm=120.0),
        TempoAutomationPoint(position_beats=4.0, bpm=180.0),
    )
    # First 4 beats at 120 BPM = 2.0 s = 96_000 frames; next 4 beats at 180 BPM = 1.3333 s = 64_000
    f_beat8 = master_beat_to_timeline_frame(
        8.0, sample_rate_hz=SR, master_bpm=120.0, tempo_automation=tempo_auto
    )
    assert f_beat8 == pytest.approx(160_000.0, abs=2.0)
    b_rt = timeline_frames_to_master_beats(
        f_beat8, sample_rate_hz=SR, master_bpm=120.0, tempo_automation=tempo_auto
    )
    assert b_rt == pytest.approx(8.0, abs=1e-4)

    frames = SR * 8
    track = SourceTrackRef(
        track_id="t-cue",
        audio_sha256=_digest("6"),
        original_filename="cues.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
    )
    clip = StemClip(
        clip_id="c-cue", track_id="t-cue", stem_kind=StemKind.FULL_MIX, source_out_frame=frames
    )
    # Cue 1 is a loop cue starting at beat 0 (frame 0) with length 8 beats (ends at 160_000)
    # Cue 2 is a hot cue at beat 8 (frame 160_000 under tempo_automation, vs 192_000 linearly)
    cues = (
        CueMarker(
            cue_id="cue-loop",
            label="L1",
            position_beats=0.0,
            kind=CueKind.LOOP,
            loop_length_beats=8.0,
            color_hex="#ff3b6b",
        ),
        CueMarker(
            cue_id="cue-drop",
            label="D",
            position_beats=8.0,
            kind=CueKind.HOT_CUE,
            color_hex="#00e5ff",
        ),
    )
    manifest = MashupProjectManifest(
        project_id="p-cue",
        title="Tempo Cues",
        sample_rate_hz=SR,
        master_bpm=120.0,
        tracks=(track,),
        clips=(clip,),
        tempo_automation=tempo_auto,
        cue_markers=cues,
    )

    # Scroll start_frame to 20_000 so cue-loop starts off-screen left while ending inside viewport!
    fpp = 400.0
    header_w = 132.0
    state = TimelineState(
        manifest=manifest,
        viewport=TimelineViewport(
            sample_rate_hz=SR,
            start_frame=20_000.0,
            frames_per_pixel=fpp,
            viewport_width_px=640.0,
            viewport_height_px=220.0,
            timeline_left_px=header_w,
        ),
        playhead_frame=frames,  # Park playhead off-screen right
    )
    rgba = offscreen_renderer.render_rgba(state, {}, width=640, height=220)
    layout = state.compute_layout()
    br = layout.beat_ruler_rect

    # M2: Scrolled-in loop bar [start=20_000..end=160_000] MUST still be visible inside beat ruler!
    loop_mid_x = round(state.viewport.frame_to_x(80_000.0))
    loop_strip = rgba[
        round(br.bottom - 5) : round(br.bottom + 1), loop_mid_x - 2 : loop_mid_x + 3, :3
    ]
    assert int(loop_strip[:, :, 0].max()) > 120  # Pink-red loop bar present

    # H14: Hot cue at beat 8 must render at frame 160_000 (NOT linear 192_000!)
    x_auto = round(state.viewport.frame_to_x(160_000.0))
    x_lin = round(state.viewport.frame_to_x(192_000.0))
    col_auto = rgba[round(br.y + 1) : round(br.bottom - 1), x_auto - 1 : x_auto + 3, :3]
    col_lin = rgba[round(br.y + 1) : round(br.bottom - 1), x_lin - 1 : x_lin + 3, :3]
    assert int(col_auto[:, :, 2].max()) > 160  # Bright cyan cue at tempo-integrated frame
    assert int(col_lin[:, :, 2].max()) < 120  # Nothing at stale linear frame

    # M2: Cue at br.x - 1.5 px must NOT bleed into left header gutter [0..header_w)!
    state_edge = TimelineState(
        manifest=manifest,
        viewport=TimelineViewport(
            sample_rate_hz=SR,
            start_frame=160_000.0 + 1.5 * fpp,
            frames_per_pixel=fpp,
            viewport_width_px=640.0,
            viewport_height_px=220.0,
            timeline_left_px=header_w,
        ),
        playhead_frame=frames,
    )
    rgba_edge = offscreen_renderer.render_rgba(state_edge, {}, width=640, height=220)
    # Check left header column immediately left of br.x for zero cyan cue bleed!
    gutter = rgba_edge[round(br.y) : round(br.bottom), round(header_w) - 10 : round(header_w), :3]
    assert int(gutter[:, :, 2].max()) < 75


def test_pass2_h3_active_drag_guards_keys_set_manifest_and_mouse_move(
    qt_app: QtWidgets.QApplication,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
) -> None:
    """Pass-2 H3: Keys, set_manifest, and mouseMoveEvent safely guard active drags."""
    from dataclasses import replace

    _adapter, device = wgpu_device
    frames = SR * 8
    grid = _make_beat_grid(frames, bpm=120.0, sr=SR)
    t1 = SourceTrackRef(
        track_id="t-h3",
        audio_sha256=_digest("7"),
        original_filename="h3.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
        beat_grid=grid,
    )
    c1 = StemClip(
        clip_id="c-h3",
        track_id="t-h3",
        stem_kind=StemKind.FULL_MIX,
        source_out_frame=frames,
        timeline_offset_frames=SR,
        time_map=(
            WarpAnchor(0, 0, pinned=True),
            WarpAnchor(frames // 2, frames // 2, pinned=True),
            WarpAnchor(frames, frames, pinned=True),
        ),
    )
    manifest = MashupProjectManifest(
        project_id="p-h3",
        title="Drag Guard H3",
        sample_rate_hz=SR,
        master_bpm=120.0,
        tracks=(t1,),
        clips=(c1,),
    )
    state = TimelineState(
        manifest=manifest,
        viewport=TimelineViewport(
            sample_rate_hz=SR,
            start_frame=0.0,
            frames_per_pixel=800.0,
            viewport_width_px=640.0,
            viewport_height_px=260.0,
            timeline_left_px=132.0,
            max_timeline_frames=frames * 2,
        ),
    )
    widget = WaveformTimelineWidget(state, device=device, adapter=_adapter)
    widget.resize(640, 260)
    widget.show()
    qt_app.processEvents()
    try:

        def _mode() -> TimelineInteractionMode:
            return widget.state.interaction_mode

        def _in_txn() -> bool:
            return widget.controller.undo_stack.in_transaction

        layout = widget.state.compute_layout()
        vp = widget.state.viewport
        lane = layout.lanes[0]
        clip_x = vp.frame_to_x(float(c1.timeline_offset_frames + frames // 4))
        clip_y = lane.y + lane.height * 0.5
        press_pt = QtCore.QPointF(clip_x, clip_y)
        move_pt = QtCore.QPointF(clip_x + 40.0, clip_y)

        # 1. Start DRAGGING_CLIP and move clip
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                press_pt,
                press_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.DRAGGING_CLIP
        assert _in_txn() is True
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                move_pt,
                move_pt,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.AltModifier,
            )
        )
        moved_clip = widget.state.clip_by_id("c-h3")
        assert moved_clip is not None
        assert moved_clip.timeline_offset_frames != c1.timeline_offset_frames

        # Delete / Backspace / Ctrl+Y / Ctrl+Shift+Z must be ignored during active drag!
        for key, mods in (
            (QtCore.Qt.Key.Key_Delete, QtCore.Qt.KeyboardModifier.NoModifier),
            (QtCore.Qt.Key.Key_Backspace, QtCore.Qt.KeyboardModifier.NoModifier),
            (QtCore.Qt.Key.Key_Y, QtCore.Qt.KeyboardModifier.ControlModifier),
            (
                QtCore.Qt.Key.Key_Z,
                QtCore.Qt.KeyboardModifier.ControlModifier
                | QtCore.Qt.KeyboardModifier.ShiftModifier,
            ),
        ):
            widget.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, mods))
            assert widget.state.clip_by_id("c-h3") is not None
            assert _mode() is TimelineInteractionMode.DRAGGING_CLIP
            assert _in_txn() is True

        # Ctrl+Z during active drag cleanly cancels drag & reverts clip without breaking undo!
        widget.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Z,
                QtCore.Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.IDLE
        assert widget._active_drag_button is None
        assert _in_txn() is False
        reverted = widget.state.clip_by_id("c-h3")
        assert reverted is not None
        assert reverted.timeline_offset_frames == c1.timeline_offset_frames

        # Subsequent mouseMoveEvent must NOT mutate clip, and a new drag commits cleanly to undo
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(clip_x + 60.0, clip_y),
                QtCore.QPointF(clip_x + 60.0, clip_y),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.AltModifier,
            )
        )
        still_reverted = widget.state.clip_by_id("c-h3")
        assert still_reverted is not None
        assert still_reverted.timeline_offset_frames == c1.timeline_offset_frames

        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                press_pt,
                press_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                move_pt,
                move_pt,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.AltModifier,
            )
        )
        widget.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                move_pt,
                move_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert widget.controller.undo_stack.can_undo is True
        assert widget.undo() is True

        # 2. set_manifest removing dragged clip cancels active drag cleanly!
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                press_pt,
                press_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.DRAGGING_CLIP
        empty_m = replace(manifest, clips=())
        widget.set_manifest(empty_m, reset_undo=False, record_undo=False)
        assert _mode() is TimelineInteractionMode.IDLE
        assert widget._active_drag_button is None
        assert widget.controller.undo_stack.in_transaction is False
        assert widget.manifest.clips == ()

        # 3. Defensive mouseMoveEvent checks when dragged clip/track/anchor disappears mid-drag
        widget.set_manifest(manifest, reset_undo=True, record_undo=False)
        for mode_case in (
            TimelineInteractionMode.DRAGGING_CLIP,
            TimelineInteractionMode.DRAGGING_CLIP_IN,
            TimelineInteractionMode.SLIPPING_BEATGRID,
            TimelineInteractionMode.DRAGGING_WARP_ANCHOR,
        ):
            widget.state.interaction_mode = mode_case
            widget._active_drag_button = QtCore.Qt.MouseButton.LeftButton
            if mode_case in (
                TimelineInteractionMode.DRAGGING_CLIP,
                TimelineInteractionMode.DRAGGING_CLIP_IN,
            ):
                widget._drag_clip_id = "missing-clip"
            elif mode_case is TimelineInteractionMode.SLIPPING_BEATGRID:
                widget._drag_slip_track_id = "missing-track"
            else:
                widget._drag_warp_target = ("c-h3", 99)
            widget.mouseMoveEvent(
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseMove,
                    move_pt,
                    move_pt,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
            )
            assert _mode() is TimelineInteractionMode.IDLE
            assert widget._active_drag_button is None
    finally:
        widget.dispose()
        qt_app.processEvents()


def test_pass2_m2_trim_clip_in_source_origin_equals_clip_span() -> None:
    """Pass-2 M2: trim_clip_in never crashes when source_origin == clip_span (min_in >= out)."""
    frames = SR * 2
    t1 = SourceTrackRef(
        track_id="t-m2",
        audio_sha256=_digest("8"),
        original_filename="m2.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
    )
    c1 = StemClip(
        clip_id="c-m2",
        track_id="t-m2",
        stem_kind=StemKind.FULL_MIX,
        source_in_frame=0,
        source_out_frame=frames,
        timeline_offset_frames=0,
        time_map=(WarpAnchor(source_frame=frames, target_frame=0, pinned=True),),
    )
    manifest = MashupProjectManifest(
        project_id="p-m2",
        title="Trim In M2",
        sample_rate_hz=SR,
        tracks=(t1,),
        clips=(c1,),
    )
    state = TimelineState(
        manifest=manifest,
        viewport=TimelineViewport(sample_rate_hz=SR, max_timeline_frames=frames * 2),
    )
    ctrl = TimelineController(state)
    updated0, _guide0 = ctrl.trim_clip_in("c-m2", 0, fine_nudge=True)
    assert updated0 == c1
    updated1, _guide1 = ctrl.trim_clip_in("c-m2", SR // 2, fine_nudge=True)
    assert updated1 == c1


def test_pass2_l1_controller_set_manifest_and_apply_snapshot_scroll_y_clamp() -> None:
    """Pass-2 L1: set_manifest resets/clamps scroll_y_px and _apply_snapshot re-clamps on undo."""
    frames = SR * 4
    tracks_many = tuple(
        SourceTrackRef(
            track_id=f"t-l1-{i}",
            audio_sha256=_digest(str(i % 10)),
            original_filename=f"t{i}.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
        )
        for i in range(8)
    )
    clips_many = tuple(
        StemClip(f"c-l1-{i}", f"t-l1-{i}", StemKind.FULL_MIX, frames) for i in range(8)
    )
    m_many = MashupProjectManifest(
        project_id="p-l1-many",
        title="Many Tracks",
        sample_rate_hz=SR,
        tracks=tracks_many,
        clips=clips_many,
    )
    m_one = MashupProjectManifest(
        project_id="p-l1-one",
        title="One Track",
        sample_rate_hz=SR,
        tracks=(tracks_many[0],),
        clips=(clips_many[0],),
    )
    state = TimelineState(
        manifest=m_many,
        viewport=TimelineViewport(
            sample_rate_hz=SR,
            viewport_width_px=640.0,
            viewport_height_px=220.0,
            max_timeline_frames=frames * 2,
        ),
    )
    ctrl = TimelineController(state)
    assert ctrl.state.compute_layout().max_scroll_y_px > 200.0
    ctrl.set_scroll_y(250.0)
    assert ctrl.viewport.scroll_y_px == pytest.approx(250.0)

    # 1. set_manifest(reset_undo=True) resets scroll_y_px to 0.0 even when new project scrolls
    ctrl.set_manifest(m_many, reset_undo=True)
    assert ctrl.viewport.scroll_y_px == pytest.approx(0.0)

    # 2. set_manifest(reset_undo=False) shrinking tracks clamps scroll_y_px to new max (0.0)
    ctrl.set_scroll_y(250.0)
    assert ctrl.viewport.scroll_y_px == pytest.approx(250.0)
    ctrl.set_manifest(m_one, reset_undo=False, record_undo=True)
    assert ctrl.state.compute_layout().max_scroll_y_px == pytest.approx(0.0)
    assert ctrl.viewport.scroll_y_px == pytest.approx(0.0)

    # 3. _apply_snapshot (via undo) clamps scroll_y_px when lane height shrinks back
    ctrl.set_manifest(m_one, reset_undo=True)
    ctrl.set_manifest(m_many, reset_undo=False, record_undo=True)
    ctrl.set_scroll_y(240.0)
    assert ctrl.viewport.scroll_y_px == pytest.approx(240.0)
    assert ctrl.undo() is True
    assert ctrl.viewport.scroll_y_px <= ctrl.state.compute_layout().max_scroll_y_px + 1e-6
    assert ctrl.viewport.scroll_y_px == pytest.approx(0.0)


def test_pass2_l2_offscreen_left_cue_does_not_hide_bar_numbers(
    offscreen_renderer: OffscreenTimelineRenderer,
) -> None:
    """Pass-2 L2: Off-screen left cue markers must NOT create phantom spans hiding bar numbers."""
    from mashup_studio.contracts import CueKind, CueMarker

    frames = SR * 16
    grid = _make_beat_grid(frames, bpm=120.0, sr=SR)
    t1 = SourceTrackRef(
        track_id="t-l2",
        audio_sha256=_digest("9"),
        original_filename="l2.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
        beat_grid=grid,
    )
    c1 = StemClip("c-l2", "t-l2", StemKind.FULL_MIX, frames)
    m_no_cue = MashupProjectManifest(
        project_id="p-l2-base",
        title="No Cue",
        sample_rate_hz=SR,
        master_bpm=120.0,
        tracks=(t1,),
        clips=(c1,),
    )
    # Cue at beat 0 (frame 0) is well off-screen left when start_frame = bar 5 (8.0 s = SR * 8)
    m_offscreen_cue = MashupProjectManifest(
        project_id="p-l2-cue",
        title="Offscreen Cue",
        sample_rate_hz=SR,
        master_bpm=120.0,
        tracks=(t1,),
        clips=(c1,),
        cue_markers=(
            CueMarker(
                cue_id="cue-left",
                label="INTRO",
                position_beats=0.0,
                kind=CueKind.HOT_CUE,
                color_hex="#00e5ff",
            ),
        ),
    )
    vp = TimelineViewport(
        sample_rate_hz=SR,
        start_frame=float(SR * 8),  # Bar 5 starts exactly at br.x
        frames_per_pixel=400.0,
        viewport_width_px=640.0,
        viewport_height_px=220.0,
        timeline_left_px=132.0,
    )
    st_base = TimelineState(manifest=m_no_cue, viewport=vp, playhead_frame=frames)
    st_cue = TimelineState(manifest=m_offscreen_cue, viewport=vp, playhead_frame=frames)
    rgba_base = offscreen_renderer.render_rgba(st_base, {}, width=640, height=220)
    rgba_cue = offscreen_renderer.render_rgba(st_cue, {}, width=640, height=220)

    br = st_base.compute_layout().beat_ruler_rect
    y0, y1 = round(br.y), round(br.bottom)
    x0, x1 = round(br.x), round(br.x + 48.0)
    # Leftmost bar number region must match the no-cue baseline identically!
    assert np.array_equal(rgba_cue[y0:y1, x0:x1], rgba_base[y0:y1, x0:x1])
    # And verify bar 5 text actually rendered brightly inside [br.x + 2 .. br.x + 20]
    bar5_patch = rgba_cue[y0:y1, round(br.x + 2) : round(br.x + 20), :3]
    assert int(bar5_patch.max()) > 130


def test_pass3_high1_set_manifest_and_transactions_during_active_drag(
    qt_app: QtWidgets.QApplication,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
) -> None:
    """Pass-3 HIGH-1: set_manifest & commit_edit_transaction handle active mutating drags."""
    from dataclasses import replace

    adapter, device = wgpu_device
    frames = SR * 8
    t1 = SourceTrackRef(
        track_id="t-p3",
        audio_sha256=_digest("a"),
        original_filename="p3_drag.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
    )
    c1 = StemClip(
        clip_id="c-p3",
        track_id="t-p3",
        stem_kind=StemKind.FULL_MIX,
        source_in_frame=0,
        source_out_frame=frames,
        timeline_offset_frames=0,
    )
    manifest = MashupProjectManifest(
        project_id="p-p3-h1",
        title="Pass3 H1",
        sample_rate_hz=SR,
        master_bpm=120.0,
        tracks=(t1,),
        clips=(c1,),
    )
    state = TimelineState(
        manifest=manifest,
        viewport=TimelineViewport(
            sample_rate_hz=SR,
            start_frame=0.0,
            frames_per_pixel=1_200.0,
            viewport_width_px=640.0,
            viewport_height_px=240.0,
            timeline_left_px=132.0,
            max_timeline_frames=frames * 2,
        ),
    )
    widget = WaveformTimelineWidget(state, device=device, adapter=adapter)
    widget.resize(640, 240)
    widget.show()
    qt_app.processEvents()
    try:

        def _mode() -> TimelineInteractionMode:
            return widget.state.interaction_mode

        def _in_txn() -> bool:
            return widget.controller.undo_stack.in_transaction

        def _owns_txn() -> bool:
            return widget._drag_owns_transaction

        def _trim_clip() -> StemClip | None:
            return widget._drag_trim_initial_clip

        def _drag_btn() -> QtCore.Qt.MouseButton | None:
            return widget._active_drag_button

        layout = widget.state.compute_layout()
        vp = widget.state.viewport
        lane = layout.lanes[0]
        right_edge_x = vp.frame_to_x(float(c1.source_out_frame)) - 2.0
        mid_y = lane.y + lane.height * 0.5
        edge_pt = QtCore.QPointF(right_edge_x, mid_y)
        trim_move_pt = QtCore.QPointF(right_edge_x - 30.0, mid_y)

        # (a) External set_manifest shrinking a track mid-trim-drag never crashes on stale clip
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                edge_pt,
                edge_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.DRAGGING_CLIP_OUT
        assert _owns_txn() is True
        assert _trim_clip() == c1
        assert _in_txn() is True
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                trim_move_pt,
                trim_move_pt,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.AltModifier,
            )
        )
        # Shrink track & clip (keeping same clip_id!) while DRAGGING_CLIP_OUT is active
        short_frames = SR * 2
        shrunk_manifest = MashupProjectManifest(
            project_id="p-p3-h1",
            title="Pass3 H1 Shrunk",
            sample_rate_hz=SR,
            master_bpm=120.0,
            tracks=(replace(t1, duration_frames=short_frames),),
            clips=(replace(c1, source_out_frame=short_frames),),
        )
        widget.set_manifest(shrunk_manifest, reset_undo=False, record_undo=False)
        assert _mode() is TimelineInteractionMode.IDLE
        assert _drag_btn() is None
        assert _trim_clip() is None
        assert _owns_txn() is False
        assert _in_txn() is False
        assert widget.manifest == shrunk_manifest
        # Subsequent mouseMoveEvent must NOT crash or mutate via stale _drag_trim_initial_clip
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(right_edge_x - 60.0, mid_y),
                QtCore.QPointF(right_edge_x - 60.0, mid_y),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.AltModifier,
            )
        )
        assert widget.manifest == shrunk_manifest

        # (b) External commit_edit_transaction + begin/set_manifest/commit preserves undo & drag
        widget.set_manifest(manifest, reset_undo=True, record_undo=False)
        drag_finished_count = 0

        def _on_drag_done() -> None:
            nonlocal drag_finished_count
            drag_finished_count += 1

        widget.drag_finished.connect(_on_drag_done)
        clip_pt = QtCore.QPointF(vp.frame_to_x(float(frames // 2)), mid_y)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                clip_pt,
                clip_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.DRAGGING_CLIP
        assert _owns_txn() is True
        assert _in_txn() is True
        # External caller commits open transaction (finishes active drag cleanly!)
        widget.commit_edit_transaction()
        assert _mode() is TimelineInteractionMode.IDLE
        assert _drag_btn() is None
        assert _owns_txn() is False
        assert _in_txn() is False
        assert drag_finished_count == 1
        # External caller wraps set_manifest in its own begin/commit transaction
        bpm_manifest = replace(manifest, master_bpm=132.0)
        widget.begin_edit_transaction("External BPM edit")
        assert _owns_txn() is False
        widget.set_manifest(bpm_manifest, reset_undo=False, record_undo=False)
        assert widget.commit_edit_transaction() is True
        assert widget.controller.undo_stack.can_undo is True
        assert widget.controller.undo_stack.undo_description == "External BPM edit"
        assert widget.manifest == bpm_manifest
        assert widget.undo() is True
        assert widget.manifest == manifest

        # Even if an active non-owning drag mode exists inside an external transaction,
        # set_manifest(reset_undo=False) clears the drag WITHOUT aborting the caller's transaction!
        widget.begin_edit_transaction("Caller wrapped edit")
        widget.state.interaction_mode = TimelineInteractionMode.DRAGGING_CLIP
        widget._active_drag_button = QtCore.Qt.MouseButton.LeftButton
        widget._drag_clip_id = "c-p3"
        widget.set_manifest(bpm_manifest, reset_undo=False, record_undo=False)
        assert _mode() is TimelineInteractionMode.IDLE
        assert _drag_btn() is None
        assert _in_txn() is True
        assert widget.commit_edit_transaction() is True
        assert widget.controller.undo_stack.can_undo is True
        assert widget.controller.undo_stack.undo_description == "Caller wrapped edit"

        # (c) set_manifest(..., reset_undo=True) mid-drag emits NO spurious manifest_changed(OLD)
        widget.set_manifest(manifest, reset_undo=True, record_undo=False)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                clip_pt,
                clip_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(clip_pt.x() + 50.0, mid_y),
                QtCore.QPointF(clip_pt.x() + 50.0, mid_y),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.AltModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.DRAGGING_CLIP
        assert widget.manifest != manifest

        emitted: list[MashupProjectManifest] = []
        widget.manifest_changed.connect(emitted.append)
        fresh_manifest = MashupProjectManifest(
            project_id="p-p3-fresh",
            title="Fresh Project",
            sample_rate_hz=SR,
            master_bpm=128.0,
        )
        widget.set_manifest(fresh_manifest, reset_undo=True, record_undo=False)
        assert emitted == [fresh_manifest]
        assert _mode() is TimelineInteractionMode.IDLE
        assert _drag_btn() is None
        assert _owns_txn() is False
        assert _in_txn() is False
        assert widget.controller.undo_stack.can_undo is False
    finally:
        widget.dispose()
        qt_app.processEvents()


def test_pass3_low1_remove_clip_clamps_scroll_y_when_removing_extra_stem_sublane() -> None:
    """Pass-3 LOW-1: remove_clip clamps scroll_y_px when extra/compact sub-lanes shrink."""
    frames = SR * 4
    t1 = SourceTrackRef(
        track_id="t-low1",
        audio_sha256=_digest("b"),
        original_filename="extra_stems.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
    )
    clips = (
        StemClip("c-drums", "t-low1", StemKind.DRUMS, frames),
        StemClip("c-bass", "t-low1", StemKind.BASS, frames),
        StemClip("c-other", "t-low1", StemKind.OTHER, frames),
        StemClip("c-vocals", "t-low1", StemKind.VOCALS, frames),
        StemClip("c-lead", "t-low1", StemKind.LEAD_VOCALS, frames),
        StemClip("c-backing", "t-low1", StemKind.BACKING_VOCALS, frames),
        StemClip("c-guitar", "t-low1", StemKind.GUITAR, frames),
        StemClip("c-keys", "t-low1", StemKind.KEYS, frames),
    )
    manifest = MashupProjectManifest(
        project_id="p-low1",
        title="Extra Stems Scroll Clamp",
        sample_rate_hz=SR,
        tracks=(t1,),
        clips=clips,
    )
    state = TimelineState(
        manifest=manifest,
        viewport=TimelineViewport(
            sample_rate_hz=SR,
            viewport_width_px=640.0,
            viewport_height_px=220.0,
            max_timeline_frames=frames * 2,
        ),
        lane_modes={"t-low1": LaneDisplayMode.EXPANDED_STACKED},
    )
    ctrl = TimelineController(state)
    max_before = ctrl.state.compute_layout().max_scroll_y_px
    assert max_before > 100.0
    ctrl.set_scroll_y(max_before)
    assert ctrl.viewport.scroll_y_px == pytest.approx(max_before)

    # Removing an extra stem sub-lane reduces max_scroll_y_px and immediately clamps scroll_y_px!
    ctrl.remove_clip("c-keys")
    max_after = ctrl.state.compute_layout().max_scroll_y_px
    assert max_after < max_before
    assert ctrl.viewport.scroll_y_px <= max_after + 1e-6
    assert ctrl.viewport.scroll_y_px == pytest.approx(max_after)

    # Removing another extra sub-lane keeps scroll_y clamped cleanly
    ctrl.remove_clip("c-guitar")
    max_after_2 = ctrl.state.compute_layout().max_scroll_y_px
    assert max_after_2 < max_after
    assert ctrl.viewport.scroll_y_px <= max_after_2 + 1e-6
    assert ctrl.viewport.scroll_y_px == pytest.approx(max_after_2)


def test_pass4_begin_edit_transaction_failure_preserves_drag_transaction_ownership(
    qt_app: QtWidgets.QApplication,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
) -> None:
    """Pass-4 #1: Failed begin_edit_transaction mid-drag must not clear _drag_owns_transaction."""
    adapter, device = wgpu_device
    frames = SR * 4
    t1 = SourceTrackRef(
        track_id="t-p4",
        audio_sha256=_digest("b"),
        original_filename="p4.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
    )
    c1 = StemClip("c-p4", "t-p4", StemKind.FULL_MIX, frames)
    manifest = MashupProjectManifest(
        project_id="p-p4",
        title="Pass4 Txn",
        sample_rate_hz=SR,
        tracks=(t1,),
        clips=(c1,),
    )
    state = TimelineState(
        manifest=manifest,
        viewport=TimelineViewport(
            sample_rate_hz=SR,
            viewport_width_px=640.0,
            viewport_height_px=240.0,
            max_timeline_frames=frames * 2,
        ),
    )
    widget = WaveformTimelineWidget(state, device=device, adapter=adapter)
    widget.resize(640, 240)
    widget.show()
    qt_app.processEvents()
    try:

        def _mode() -> TimelineInteractionMode:
            return widget.state.interaction_mode

        def _owns_txn() -> bool:
            return widget._drag_owns_transaction

        def _in_txn() -> bool:
            return widget.controller.undo_stack.in_transaction

        layout = widget.state.compute_layout()
        lane = layout.lanes[0]
        pt = QtCore.QPointF(widget.state.viewport.frame_to_x(float(frames // 2)), lane.y + 12.0)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pt,
                pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.DRAGGING_CLIP
        assert _owns_txn() is True
        assert _in_txn() is True

        with pytest.raises(ContractValidationError, match="already active"):
            widget.begin_edit_transaction("Conflicting nested txn")

        # Ownership must remain True so releasing the drag closes the undo transaction cleanly!
        assert _owns_txn() is True
        widget.mouseReleaseEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pt,
                pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert _mode() is TimelineInteractionMode.IDLE
        assert _owns_txn() is False
        assert _in_txn() is False
    finally:
        widget.dispose()
        widget.close()
        widget.deleteLater()
        qt_app.processEvents()


def test_goal2_slice_c_multiclip_mix_buttons_viewport_clip_sticky_text_and_hover_clear(
    qt_app: QtWidgets.QApplication,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
) -> None:
    """Goal 2 Slice C (#4, #5, #7, #14): Multi-clip M/S, viewport clipping, text clamp & hover."""
    from mashup_studio.timeline_wgpu import (
        _MIX_BTN_IDLE_FILL_RGBA,
        _MIX_BTN_MUTE_FILL_RGBA,
        _MIX_BTN_SOLO_FILL_RGBA,
    )

    adapter, device = wgpu_device
    frames = SR * 8
    phrases = (
        PhraseSegment(PhraseLabel.INTRO, 0.0, 4.0, 0, SR * 4, 1, 3, 0.95),
        PhraseSegment(PhraseLabel.VERSE, 4.0, 8.0, SR * 4, SR * 8, 3, 5, 0.95),
    )
    t1 = SourceTrackRef(
        track_id="t-multi",
        audio_sha256=_digest("c"),
        original_filename="super_long_track_title_for_sticky_overlap_check.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
        phrases=phrases,
    )
    t2 = SourceTrackRef(
        track_id="t-second",
        audio_sha256=_digest("d"),
        original_filename="second_track.wav",
        duration_frames=frames,
        sample_rate_hz=SR,
    )
    # 3 stems on t1 (1 muted, 1 soloed -> M should be OFF because not all muted, S ON because any)
    c_drums = StemClip("c-drums", "t-multi", StemKind.DRUMS, frames, muted=True, solo=False)
    c_bass = StemClip("c-bass", "t-multi", StemKind.BASS, frames, muted=False, solo=True)
    c_vox = StemClip("c-vox", "t-multi", StemKind.VOCALS, frames, muted=False, solo=False)
    c_t2 = StemClip("c-t2", "t-second", StemKind.FULL_MIX, frames)
    manifest = MashupProjectManifest(
        project_id="p-slice-c",
        title="Slice C Timeline",
        sample_rate_hz=SR,
        tracks=(t1, t2),
        clips=(c_drums, c_bass, c_vox, c_t2),
    )
    state = TimelineState(
        manifest=manifest,
        viewport=TimelineViewport(
            sample_rate_hz=SR,
            viewport_width_px=640.0,
            viewport_height_px=180.0,
            max_timeline_frames=frames * 2,
        ),
        lane_modes={"t-multi": LaneDisplayMode.COLLAPSED, "t-second": LaneDisplayMode.COLLAPSED},
    )
    widget = WaveformTimelineWidget(state, device=device, adapter=adapter)
    widget.resize(640, 180)
    widget.show()
    qt_app.processEvents()
    try:
        # ---- #4: Multi-clip LaneMixButtonHit.clip_ids + all(muted)/any(solo) render + signal ----
        layout = widget.state.compute_layout()
        lane1 = layout.lanes[0]
        mix_rects = layout.lane_mix_button_rects(lane1)
        assert mix_rects is not None
        m_rect, s_rect = mix_rects

        hit_m = layout.hit_test_lane_mix_button(
            m_rect.x + 4.0, m_rect.y + 4.0, viewport_height_px=180.0
        )
        assert hit_m is not None
        assert hit_m.action == "mute"
        assert hit_m.clip_id == "c-drums"
        assert hit_m.clip_ids == ("c-drums", "c-bass", "c-vox")

        # Verify GPU rect fill colors: M is IDLE (not all muted), S is SOLO ON (any solo)
        bg_rects, _, _ = widget._engine._build_rect_instances(
            widget.state, widget.state.viewport, layout, logical_w=640.0, logical_h=180.0
        )
        m_fill = next(
            r[4:8]
            for r in bg_rects
            if math.isclose(r[0], m_rect.x, abs_tol=0.1)
            and math.isclose(r[1], m_rect.y, abs_tol=0.1)
        )
        s_fill = next(
            r[4:8]
            for r in bg_rects
            if math.isclose(r[0], s_rect.x, abs_tol=0.1)
            and math.isclose(r[1], s_rect.y, abs_tol=0.1)
        )
        assert m_fill == pytest.approx(_MIX_BTN_IDLE_FILL_RGBA, abs=1e-4)
        assert s_fill == pytest.approx(_MIX_BTN_SOLO_FILL_RGBA, abs=1e-4)

        # When ALL clips in lane1 are muted, [M] lights up with _MIX_BTN_MUTE_FILL_RGBA
        all_muted_manifest = MashupProjectManifest(
            project_id="p-slice-c",
            title="Slice C Timeline",
            sample_rate_hz=SR,
            tracks=(t1, t2),
            clips=(
                StemClip("c-drums", "t-multi", StemKind.DRUMS, frames, muted=True),
                StemClip("c-bass", "t-multi", StemKind.BASS, frames, muted=True),
                StemClip("c-vox", "t-multi", StemKind.VOCALS, frames, muted=True),
                c_t2,
            ),
        )
        widget.set_manifest(all_muted_manifest, reset_undo=True)
        layout_m = widget.state.compute_layout()
        bg_m, _, _ = widget._engine._build_rect_instances(
            widget.state, widget.state.viewport, layout_m, logical_w=640.0, logical_h=180.0
        )
        m_fill_all = next(
            r[4:8]
            for r in bg_m
            if math.isclose(r[0], m_rect.x, abs_tol=0.1)
            and math.isclose(r[1], m_rect.y, abs_tol=0.1)
        )
        assert m_fill_all == pytest.approx(_MIX_BTN_MUTE_FILL_RGBA, abs=1e-4)

        # Clicking [M] emits both backwards-compat single signal and multi-clip tuple signal
        legacy_hits: list[tuple[str, str]] = []
        batch_hits: list[tuple[object, str]] = []
        widget.lane_mix_toggle_requested.connect(lambda cid, act: legacy_hits.append((cid, act)))
        widget.lane_clips_mix_toggle_requested.connect(
            lambda cids, act: batch_hits.append((cids, act))
        )
        m_pt = QtCore.QPointF(m_rect.x + 5.0, m_rect.y + 5.0)
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                m_pt,
                m_pt,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert legacy_hits == [("c-drums", "mute")]
        assert batch_hits == [(("c-drums", "c-bass", "c-vox"), "mute")]

        # ---- #5: Viewport-clipped [M]/[S] buttons cannot be clicked or hovered ----
        # Scroll lane1 upward so its [M]/[S] button sits partially under the bottom of the rulers
        rulers_bottom = layout_m.config.rulers_total_height_px
        scroll_for_top_clip = (m_rect.y - rulers_bottom) + 5.0
        widget.controller.scroll_y_by_pixels(scroll_for_top_clip)
        clipped_layout = widget.state.compute_layout()
        lane1_clipped = clipped_layout.lanes[0]
        clipped_rects = clipped_layout.lane_mix_button_rects(lane1_clipped)
        assert clipped_rects is not None
        cm_rect, _cs_rect = clipped_rects
        assert cm_rect.y < rulers_bottom < cm_rect.bottom
        # Bottom-half of the scrolled-off [M] pill is below rulers_bottom, but must NOT hit!
        probe_y = rulers_bottom + 2.0
        vp_h = widget.state.viewport.viewport_height_px
        assert (
            clipped_layout.hit_test_lane_mix_button(
                cm_rect.x + 5.0, probe_y, viewport_height_px=vp_h
            )
            is None
        )
        # Hovering there must not set hovered_lane_mix_button
        widget.mouseMoveEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(cm_rect.x + 5.0, probe_y),
                QtCore.QPointF(cm_rect.x + 5.0, probe_y),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert widget.state.hovered_lane_mix_button is None
        # Clicking there falls through to collapse/expand toggle instead of mix toggle!
        batch_hits.clear()
        prev_mode = widget.state.lane_modes["t-multi"]
        widget.mousePressEvent(
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QPointF(cm_rect.x + 5.0, probe_y),
                QtCore.QPointF(cm_rect.x + 5.0, probe_y),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
        )
        assert batch_hits == []
        assert widget.state.lane_modes["t-multi"] is not prev_mode

        # Also check bottom viewport clipping (m_rect.bottom > viewport_height_px)
        widget.set_track_lane_mode("t-multi", LaneDisplayMode.COLLAPSED)
        widget.controller.set_scroll_y(0.0)
        unscrolled = widget.state.compute_layout()
        lane2 = unscrolled.lanes[1]
        lane2_rects = unscrolled.lane_mix_button_rects(lane2)
        assert lane2_rects is not None
        l2_m, _ = lane2_rects
        assert l2_m.bottom > widget.state.viewport.viewport_height_px
        assert (
            unscrolled.hit_test_lane_mix_button(
                l2_m.x + 5.0,
                l2_m.y + 2.0,
                viewport_height_px=widget.state.viewport.viewport_height_px,
            )
            is None
        )

        # ---- #7: Sticky header text never overlaps visible [M]/[S] when scrolled ----
        # Use viewport height 160 so max_scroll_y_px allows scrolling sc_m.y to rulers_bottom + 10
        # where line1_y (= vis_y + 10) directly shares the vertical band of visible [M]/[S]!
        widget.resize(640, 160)
        qt_app.processEvents()
        widget.controller.set_scroll_y(0.0)
        base_layout = widget.state.compute_layout()
        base_m = base_layout.lane_mix_button_rects(base_layout.lanes[0])
        assert base_m is not None
        desired_scroll = max(0.0, (base_m[0].y - rulers_bottom) - 10.0)
        widget.controller.set_scroll_y(desired_scroll)
        sc_layout = widget.state.compute_layout()
        sc_lane = sc_layout.lanes[0]
        sc_rects = sc_layout.lane_mix_button_rects(sc_lane)
        assert sc_rects is not None
        sc_m, sc_s = sc_rects
        assert sc_m.y >= rulers_bottom
        assert sc_m.bottom <= 160.0
        # Confirm line1_y genuinely intersects [sc_m.y - 2, sc_m.bottom + 2]
        assert (rulers_bottom + 10.0) <= (sc_m.bottom + 2.0)
        assert (rulers_bottom + 17.0) >= (sc_m.y - 2.0)
        header_glyphs, _, _ = widget._engine._build_text_instances(
            widget.state, widget.state.viewport, sc_layout, logical_w=640.0, logical_h=160.0
        )
        clamped_title_glyphs = 0
        for g in header_glyphs:
            gx, gy, gw, gh = g[0], g[1], g[2], g[3]
            if (gy + gh) >= (sc_m.y - 2.0) and gy <= (sc_m.bottom + 2.0):
                in_m_btn = sc_m.x <= gx and (gx + gw) <= sc_m.right
                in_s_btn = sc_s.x <= gx and (gx + gw) <= sc_s.right
                if not (in_m_btn or in_s_btn):
                    clamped_title_glyphs += 1
                    assert (gx + gw) <= sc_m.x - 3.5
        assert clamped_title_glyphs > 0

        # ---- #14: TimelineController clears stale hover on remove_clip, undo, set_manifest ----
        ctrl = widget.controller

        def _hover_snapshot() -> tuple[
            str | None,
            tuple[str, str] | None,
            tuple[str, str] | None,
            int | None,
        ]:
            st = ctrl.state
            return (
                st.hovered_clip_id,
                st.hovered_clip_edge,
                st.hovered_lane_mix_button,
                st.hovered_phrase_index,
            )

        ctrl.set_hovered_clip("c-drums")
        ctrl.set_hovered_clip_edge(("c-drums", "in"))
        ctrl.set_hovered_lane_mix_button(("c-drums", "mute"))
        ctrl.set_hovered_phrase_index(1)
        ctrl.remove_clip("c-drums", record_undo=True)
        assert _hover_snapshot() == (None, None, None, 1)  # Phrase 1 still valid

        # Undo via _apply_snapshot clears stale hover targets for missing clips/phrases
        ctrl.set_hovered_clip("nonexistent-clip")
        ctrl.set_hovered_clip_edge(("nonexistent-clip", "out"))
        ctrl.set_hovered_lane_mix_button(("nonexistent-clip", "solo"))
        ctrl.set_hovered_phrase_index(99)
        assert ctrl.undo() is True
        assert _hover_snapshot() == (None, None, None, None)

        # set_manifest with reset_undo=True clears all transient hover state
        ctrl.set_hovered_clip("c-drums")
        ctrl.set_hovered_clip_edge(("c-drums", "in"))
        ctrl.set_hovered_lane_mix_button(("c-drums", "mute"))
        ctrl.set_hovered_phrase_index(0)
        ctrl.set_manifest(all_muted_manifest, reset_undo=True)
        assert _hover_snapshot() == (None, None, None, None)
    finally:
        widget.dispose()
        widget.close()
        widget.deleteLater()
        qt_app.processEvents()
