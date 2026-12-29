"""Custom WGSL WebGPU waveform/beatgrid renderer and embedded PySide6 ``QRenderWidget``.

Implements Phase 5 Step 2 under Licensing Track B (``PySide6`` LGPLv3, ``wgpu`` BSD-2-Clause,
``rendercanvas`` BSD-2-Clause):

- :class:`TimelineGpuEngine`: shared single-pass, two-pipeline inline WGSL renderer
  (instanced studio UI/ruler/beatgrid/warp-anchor/playhead geometry + multi-resolution RGB
  mipmap waveform shader with EQ-linked RGB isolator dimming, outer peak + brighter inner RMS
  core, O(log N) binary-searched elastic warp mapping, float64-origin-subtracted precision
  past ``2^24`` frames, and zero per-frame GPU buffer/bind-group leaks).
- :class:`OffscreenTimelineRenderer`: executes the exact same WGSL pipelines onto a cached
  ``RGBA8Unorm`` ``wgpu.GPUTexture`` with 256-byte row-aligned CPU readback.
- :class:`WaveformTimelineWidget`: native ``PySide6`` widget subclassing
  ``rendercanvas.qt.QRenderWidget`` (embeddable directly in ``QSplitter`` / ``QMainWindow``)
  forwarding mouse, wheel, and keyboard gestures into :class:`TimelineController` and emitting
  typed Qt signals for Step 3 mixer/transport/manifest wiring.
"""

from __future__ import annotations

import contextlib
import math
import struct
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

import numpy as np
import wgpu
from PySide6 import QtCore, QtGui, QtWidgets

# PySide6 MUST be imported before rendercanvas.qt so rendercanvas binds to PySide6.
from rendercanvas.qt import QRenderWidget

from mashup_studio.contracts import (
    MIPMAP_SUMMARY_CHANNELS,
    AudioProcessingError,
    ContractValidationError,
    IsolatorSettings,
    MashupProjectManifest,
    MipmapDType,
    StemClip,
    StemKind,
)
from mashup_studio.timeline_state import (
    PHRASE_COLORS_RGBA,
    STEM_BADGE_COLORS_RGBA,
    ActiveSnapGuide,
    ClipTimeMap,
    LaneDisplayMode,
    LaneLayerItem,
    LaneRect,
    MagneticSnapConfig,
    TimelineController,
    TimelineInteractionMode,
    TimelineLayout,
    TimelineState,
    TimelineViewport,
    compute_timeline_layout,
    mapped_beat_timeline_frames,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

    from mashup_studio.mipmap import MemoryMappedMipmap, MipmapSlice


# ---------------------------------------------------------------------------
# Constants, Studio Palette, & Buffer Alignment Limits
# ---------------------------------------------------------------------------

type MipmapBindingKey = str | tuple[str, StemKind]
type MipmapLookup = (
    Mapping[MipmapBindingKey, MemoryMappedMipmap]
    | Mapping[str, MemoryMappedMipmap]
    | Mapping[tuple[str, StemKind], MemoryMappedMipmap]
)

_MIN_BUFFER_BYTES: Final[int] = 256
_RECT_INSTANCE_FLOATS: Final[int] = 16  # 4 * vec4<f32> = 64 bytes
_RECT_INSTANCE_BYTES: Final[int] = _RECT_INSTANCE_FLOATS * 4
_RECT_FRAME_UNIFORM_BYTES: Final[int] = 16  # 1 * vec4<f32>
_WAVEFORM_UNIFORM_DATA_BYTES: Final[int] = 112  # 5 * vec4<f32> + 2 * vec4<u32>
_WAVEFORM_UNIFORM_STRUCT: Final[struct.Struct] = struct.Struct("<20f8I")
_MAX_FRAGMENT_REDUCE_ITERS: Final[int] = 64
_WHEEL_ZOOM_BASE: Final[float] = 0.85

# Dark studio palette (sRGB values in [0.0, 1.0])
_BG_CLEAR_RGBA: Final[tuple[float, float, float, float]] = (0.062, 0.068, 0.082, 1.0)
_RULER_BG_RGBA: Final[tuple[float, float, float, float]] = (0.085, 0.094, 0.114, 1.0)
_BEAT_RULER_BG_RGBA: Final[tuple[float, float, float, float]] = (0.072, 0.080, 0.098, 1.0)
_HEADER_BG_RGBA: Final[tuple[float, float, float, float]] = (0.098, 0.108, 0.132, 1.0)
_HEADER_TRACK_BAR_RGBA: Final[tuple[float, float, float, float]] = (0.118, 0.130, 0.160, 1.0)
_HEADER_BORDER_RGBA: Final[tuple[float, float, float, float]] = (0.180, 0.198, 0.238, 1.0)
_LANE_BG_RGBA: Final[tuple[float, float, float, float]] = (0.078, 0.086, 0.104, 1.0)
_LANE_SUB_BG_RGBA: Final[tuple[float, float, float, float]] = (0.072, 0.080, 0.096, 1.0)
_LANE_BORDER_RGBA: Final[tuple[float, float, float, float]] = (0.145, 0.160, 0.192, 1.0)
_LANE_AXIS_RGBA: Final[tuple[float, float, float, float]] = (0.175, 0.192, 0.230, 0.55)
_CLIP_FILL_RGBA: Final[tuple[float, float, float, float]] = (0.102, 0.114, 0.138, 0.90)
_CLIP_BORDER_RGBA: Final[tuple[float, float, float, float]] = (0.280, 0.318, 0.390, 0.85)
_CLIP_SELECTED_BORDER_RGBA: Final[tuple[float, float, float, float]] = (0.980, 0.780, 0.240, 1.0)
_BEAT_LINE_RGBA: Final[tuple[float, float, float, float]] = (0.360, 0.400, 0.480, 0.34)
_DOWNBEAT_LINE_RGBA: Final[tuple[float, float, float, float]] = (0.780, 0.830, 0.930, 0.78)
_WARP_STEM_RGBA: Final[tuple[float, float, float, float]] = (0.960, 0.680, 0.180, 0.88)
_WARP_PIN_RGBA: Final[tuple[float, float, float, float]] = (0.980, 0.720, 0.180, 1.0)
_WARP_PIN_BORDER_RGBA: Final[tuple[float, float, float, float]] = (0.080, 0.080, 0.090, 1.0)
_WARP_PIN_ACTIVE_RGBA: Final[tuple[float, float, float, float]] = (1.000, 0.940, 0.340, 1.0)
_WARP_PIN_ACTIVE_BORDER_RGBA: Final[tuple[float, float, float, float]] = (1.000, 1.000, 1.000, 1.0)
_SNAP_GUIDE_RGBA: Final[tuple[float, float, float, float]] = (0.180, 0.960, 0.780, 0.96)
_PLAYHEAD_RGBA: Final[tuple[float, float, float, float]] = (0.980, 0.280, 0.320, 1.0)
_PLAYHEAD_CAP_RGBA: Final[tuple[float, float, float, float]] = (1.000, 0.340, 0.380, 1.0)

_SHAPE_ROUNDED_RECT: Final[float] = 0.0
_SHAPE_VERTICAL_LINE: Final[float] = 1.0
_SHAPE_DIAMOND_PIN: Final[float] = 2.0
_SHAPE_PLAYHEAD_CAP: Final[float] = 3.0


# ---------------------------------------------------------------------------
# Inline WGSL Shaders
# ---------------------------------------------------------------------------

_RECT_WGSL: Final[str] = """
struct RectFrameUniforms {
    viewport: vec4<f32>, // (logical_w, logical_h, pixel_ratio, is_srgb_target)
};

struct RectInstance {
    rect_px: vec4<f32>,     // (x, y, w, h) logical px
    fill_rgba: vec4<f32>,   // (r, g, b, a)
    border_rgba: vec4<f32>, // (r, g, b, a)
    params: vec4<f32>,      // (border_px, corner_radius_px, shape_kind, dash_period_px)
};

@group(0) @binding(0) var<uniform> frame_u: RectFrameUniforms;
@group(0) @binding(1) var<storage, read> rects: array<RectInstance>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) size_px: vec2<f32>,
    @location(2) fill_rgba: vec4<f32>,
    @location(3) border_rgba: vec4<f32>,
    @location(4) params: vec4<f32>,
};

fn srgb_channel_to_linear(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_channel_to_linear(rgb.r),
        srgb_channel_to_linear(rgb.g),
        srgb_channel_to_linear(rgb.b),
    );
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let uv = quad[vid];
    let inst = rects[iid];
    let log_w = max(frame_u.viewport.x, 1.0);
    let log_h = max(frame_u.viewport.y, 1.0);
    let dpr = max(frame_u.viewport.z, 1.0);
    let min_px = 1.0 / dpr;

    var w = inst.rect_px.z;
    var h = inst.rect_px.w;
    if (inst.params.z > 0.5 && inst.params.z < 1.5) {
        w = max(w, min_px);
    }

    let px = inst.rect_px.xy + uv * vec2<f32>(w, h);
    let ndc_x = (px.x / log_w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / log_h) * 2.0;

    var out: VsOut;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = uv;
    out.size_px = vec2<f32>(max(w, min_px), max(h, min_px));
    out.fill_rgba = inst.fill_rgba;
    out.border_rgba = inst.border_rgba;
    out.params = inst.params;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dpr = max(frame_u.viewport.z, 1.0);
    let aa = 1.0 / dpr;
    let kind = in.params.z;

    var col = in.fill_rgba;

    if (kind < 0.5) {
        // Rounded studio panel / phrase block / clip box
        let half_sz = 0.5 * in.size_px;
        let radius = clamp(in.params.y, 0.0, min(half_sz.x, half_sz.y));
        let p = (in.uv - vec2<f32>(0.5)) * in.size_px;
        let q = abs(p) - (half_sz - vec2<f32>(radius));
        let sdf = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
        let outer_cov = 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, sdf);
        if (outer_cov <= 0.002) {
            discard;
        }
        let border_px = max(in.params.x, 0.0);
        if (border_px > 0.001 && in.border_rgba.a > 0.001) {
            let inner_cov = 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, sdf + border_px);
            col = mix(in.border_rgba, in.fill_rgba, inner_cov);
        }
        col.a = col.a * outer_cov;
    } else if (kind < 1.5) {
        // Crisp DPI-aware vertical line (beatgrid, downbeat, snap guide, playhead)
        let dash = in.params.w;
        if (dash > 0.5) {
            let phase = fract((in.uv.y * in.size_px.y) / dash);
            if (phase > 0.65) {
                discard;
            }
        }
    } else if (kind < 2.5) {
        // Diamond WarpAnchor pin marker
        let p = (in.uv - vec2<f32>(0.5)) * in.size_px;
        let r = 0.5 * min(in.size_px.x, in.size_px.y);
        let sdf = (abs(p.x) + abs(p.y)) - r;
        let outer_cov = 1.0 - smoothstep(-aa, aa, sdf);
        if (outer_cov <= 0.002) {
            discard;
        }
        let border_px = max(in.params.x, aa);
        let inner_cov = 1.0 - smoothstep(-aa, aa, sdf + border_px);
        col = mix(in.border_rgba, in.fill_rgba, inner_cov);
        col.a = col.a * outer_cov;
    } else {
        // Downward playhead cap chevron
        let local_x = in.uv.x * in.size_px.x;
        let half_w = 0.5 * in.size_px.x * (1.0 - in.uv.y);
        let d = abs(local_x - 0.5 * in.size_px.x) - half_w;
        let cov = 1.0 - smoothstep(-aa, aa, d);
        if (cov <= 0.002) {
            discard;
        }
        col.a = col.a * cov;
    }

    if (col.a <= 0.002) {
        discard;
    }
    var rgb = clamp(col.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (frame_u.viewport.w > 0.5) {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb, col.a);
}
"""

_WAVEFORM_WGSL: Final[str] = """
struct WaveformUniforms {
    viewport_px: vec4<f32>,  // (logical_w, logical_h, pixel_ratio, is_srgb_target)
    lane_rect: vec4<f32>,    // (lane_x, lane_y, lane_w, lane_h)
    vis_x_fpp: vec4<f32>,    // (vis_x0, vis_x1, frames_per_pixel, identity_t_to_s_offset)
    slice_scale: vec4<f32>,  // (frames_per_bucket, active_t_min_rel, active_t_max_rel, amp_scale)
    eq_rgba: vec4<f32>,      // (r_scale, g_scale, b_scale, layer_alpha)
    indices: vec4<u32>,      // (bucket_offset, bucket_count, warp_offset, warp_count)
    flags: vec4<u32>,        // (is_overlaid, is_muted, max_reduce_iters, reserved)
};

@group(0) @binding(0) var<uniform> u: WaveformUniforms;
@group(0) @binding(1) var<storage, read> buckets: array<f32>;
@group(0) @binding(2) var<storage, read> warp_knots: array<vec2<f32>>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) px_pos: vec2<f32>,
};

fn srgb_channel_to_linear(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_channel_to_linear(rgb.r),
        srgb_channel_to_linear(rgb.g),
        srgb_channel_to_linear(rgb.b),
    );
}

// O(log N) binary search over clipped float32 relative warp knots (x = s_rel, y = t_rel)
fn map_target_to_source(t_rel: f32) -> f32 {
    let w_count = u.indices.w;
    if (w_count < 2u) {
        return t_rel + u.vis_x_fpp.w;
    }
    let w_off = u.indices.z;
    let first_k = warp_knots[w_off];
    let last_k = warp_knots[w_off + w_count - 1u];

    var seg: u32 = 0u;
    if (t_rel <= first_k.y) {
        seg = 0u;
    } else if (t_rel >= last_k.y) {
        seg = w_count - 2u;
    } else {
        var lo: u32 = 0u;
        var hi: u32 = w_count - 2u;
        for (var step: u32 = 0u; step < 16u; step = step + 1u) {
            if (lo >= hi) {
                break;
            }
            let mid = (lo + hi + 1u) >> 1u;
            if (warp_knots[w_off + mid].y <= t_rel) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        seg = lo;
    }

    let a = warp_knots[w_off + seg];
    let b = warp_knots[w_off + seg + 1u];
    let dt = max(b.y - a.y, 1e-6);
    return a.x + (t_rel - a.y) * ((b.x - a.x) / dt);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let uv = quad[vid];
    let log_w = max(u.viewport_px.x, 1.0);
    let log_h = max(u.viewport_px.y, 1.0);

    let x0 = u.vis_x_fpp.x;
    let x1 = u.vis_x_fpp.y;
    let y0 = u.lane_rect.y;
    let y1 = u.lane_rect.y + u.lane_rect.w;

    let px_x = mix(x0, x1, uv.x);
    let px_y = mix(y0, y1, uv.y);

    var out: VsOut;
    out.pos = vec4<f32>(
        (px_x / log_w) * 2.0 - 1.0,
        1.0 - (px_y / log_h) * 2.0,
        0.0,
        1.0,
    );
    out.px_pos = vec2<f32>(px_x, px_y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let b_count = u.indices.y;
    if (b_count == 0u) {
        discard;
    }

    let lane_x = u.lane_rect.x;
    let lane_y = u.lane_rect.y;
    let lane_h = max(u.lane_rect.w, 1.0);
    let dpr = max(u.viewport_px.z, 1.0);
    let fpp = max(u.vis_x_fpp.z, 1e-6);

    let t_min = u.slice_scale.y;
    let t_max = u.slice_scale.z;
    let t_center = (in.px_pos.x - lane_x) * fpp;
    if (t_center < t_min || t_center > t_max) {
        discard;
    }

    let half_px = 0.5 / dpr;
    let t0 = max(t_min, (in.px_pos.x - half_px - lane_x) * fpp);
    let t1 = min(t_max, (in.px_pos.x + half_px * 0.998 - lane_x) * fpp);
    let s0 = map_target_to_source(t0);
    let s1 = map_target_to_source(t1);

    let fpb = max(u.slice_scale.x, 1.0);
    let bf0 = floor(min(s0, s1) / fpb);
    let bf1 = floor(max(s0, s1) / fpb);
    let max_b_f = f32(b_count - 1u);
    if (bf1 < 0.0 || bf0 > max_b_f) {
        discard;
    }

    let b0 = u32(clamp(bf0, 0.0, max_b_f));
    let b1 = u32(clamp(bf1, 0.0, max_b_f));
    let b_off = u.indices.x;

    let span = (b1 - b0) + 1u;
    let max_iters = max(u.flags.z, 1u);
    let stride = max(1u, (span + max_iters - 1u) / max_iters);

    var acc_min: f32 = 1e9;
    var acc_max: f32 = -1e9;
    var acc_rms_sq: f32 = 0.0;
    var acc_rgb = vec3<f32>(0.0, 0.0, 0.0);
    var acc_w: f32 = 0.0;
    var samples: u32 = 0u;

    var cur_b: u32 = b0;
    for (var iter: u32 = 0u; iter < 64u; iter = iter + 1u) {
        if (iter >= max_iters || cur_b > b1) {
            break;
        }
        let base = (b_off + cur_b) * 6u;
        let b_min = buckets[base + 0u];
        let b_max = buckets[base + 1u];
        let b_rms = max(buckets[base + 2u], 0.0);
        let b_rgb = max(
            vec3<f32>(buckets[base + 3u], buckets[base + 4u], buckets[base + 5u]),
            vec3<f32>(0.0),
        );

        acc_min = min(acc_min, b_min);
        acc_max = max(acc_max, b_max);
        acc_rms_sq = acc_rms_sq + b_rms * b_rms;
        let w = max(b_rms, 1e-4);
        acc_rgb = acc_rgb + b_rgb * w;
        acc_w = acc_w + w;
        samples = samples + 1u;

        if (cur_b == b1) {
            break;
        }
        let next_b = cur_b + stride;
        if (next_b > b1 && (iter + 1u) < max_iters) {
            cur_b = b1;
        } else {
            cur_b = next_b;
        }
    }

    if (samples == 0u) {
        discard;
    }

    let rms_val = sqrt(max(acc_rms_sq / f32(samples), 0.0));
    let raw_rgb = acc_rgb / max(acc_w, 1e-6);

    // EQ-linked RGB dimming (strictly multiplicative: zero white bleed on full-kill!)
    let eq_rgb = raw_rgb * u.eq_rgba.rgb;
    let max_eq = max(eq_rgb.r, max(eq_rgb.g, eq_rgb.b));
    if (max_eq <= 1e-5) {
        discard;
    }

    let amp = max(u.slice_scale.w, 0.0);
    let peak_lo = clamp(acc_min * amp, -1.0, 1.0);
    let peak_hi = clamp(acc_max * amp, -1.0, 1.0);
    if (max(abs(peak_lo), abs(peak_hi)) <= 1e-5) {
        discard;
    }

    // Clamp inner RMS core strictly inside [peak_lo, peak_hi] for unipolar/DC safety
    let rms_amp = clamp(rms_val * amp, 0.0, 1.0);
    let rms_lo = clamp(-rms_amp, peak_lo, peak_hi);
    let rms_hi = clamp(rms_amp, peak_lo, peak_hi);

    // Map lane Y into [-1, +1] with 5% top/bottom vertical safety margin
    let v_local = (in.px_pos.y - lane_y) / lane_h;
    let y_norm = (1.0 - 2.0 * v_local) / 0.90;
    if (abs(y_norm) > 1.04) {
        discard;
    }

    let px_step_y = 2.0 / (max(lane_h * dpr, 1.0) * 0.90);
    let half_min = 0.5 * px_step_y;
    let mid_p = 0.5 * (peak_lo + peak_hi);
    let p_lo = min(peak_lo, mid_p - half_min);
    let p_hi = max(peak_hi, mid_p + half_min);

    let d_peak = max(p_lo - y_norm, y_norm - p_hi);
    let peak_cov = 1.0 - smoothstep(-0.5 * px_step_y, 0.5 * px_step_y, d_peak);
    if (peak_cov <= 0.002) {
        discard;
    }

    var rms_cov: f32 = 0.0;
    if ((rms_hi - rms_lo) > 1e-5) {
        let d_rms = max(rms_lo - y_norm, y_norm - rms_hi);
        rms_cov = 1.0 - smoothstep(-0.5 * px_step_y, 0.5 * px_step_y, d_rms);
    }

    // Preserve outer-vs-RMS contrast even under +12 dB EQ boost (outer <= 0.70, RMS -> 1.0)
    let norm_eq = select(eq_rgb, eq_rgb / max(max_eq, 1.0), max_eq > 1.0);
    let boost_t = clamp((max_eq - 1.0) / 0.5, 0.0, 1.0);
    let outer_mult = 0.56 + 0.14 * boost_t;
    let rms_mult = 0.94 + 0.06 * boost_t;

    let outer_rgb = clamp(norm_eq * outer_mult, vec3<f32>(0.0), vec3<f32>(1.0));
    let inner_rgb = clamp(norm_eq * rms_mult, vec3<f32>(0.0), vec3<f32>(1.0));
    var out_rgb = mix(outer_rgb, inner_rgb, rms_cov);

    if (u.viewport_px.w > 0.5) {
        out_rgb = srgb_to_linear(out_rgb);
    }
    let out_alpha = clamp(u.eq_rgba.a * peak_cov, 0.0, 1.0);
    return vec4<f32>(out_rgb, out_alpha);
}
"""


# ---------------------------------------------------------------------------
# WebGPU Device Creation & Mipmap Lookup Helpers
# ---------------------------------------------------------------------------


def create_wgpu_device(
    *,
    power_preference: str = "high-performance",
) -> tuple[wgpu.GPUAdapter, wgpu.GPUDevice]:
    """Acquire a real ``wgpu`` adapter and device (hardware first, software Vulkan fallback)."""
    adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
    if adapter is None:
        adapter = wgpu.gpu.request_adapter_sync(force_fallback_adapter=True)
    if adapter is None:
        raise AudioProcessingError("No WebGPU adapter (hardware or fallback) is available.")
    device = adapter.request_device_sync()
    return (adapter, device)


def resolve_clip_mipmap(
    clip: StemClip,
    mipmaps: MipmapLookup,
) -> MemoryMappedMipmap | None:
    """Resolve a clip's mipmap by explicit ``clip_id`` override or ``(track_id, stem_kind)``."""
    table = cast("Mapping[MipmapBindingKey, MemoryMappedMipmap]", mipmaps)
    direct = table.get(clip.clip_id)
    if direct is not None:
        return direct
    return table.get((clip.track_id, clip.stem_kind))


def _next_capacity(required: int, current: int) -> int:
    cap = max(_MIN_BUFFER_BYTES, current)
    while cap < required:
        cap *= 2
    return cap


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return float(math.pow((c + 0.055) / 1.055, 2.4))


def _clear_color_for_format(color_format: str) -> tuple[float, float, float, float]:
    r, g, b, a = _BG_CLEAR_RGBA
    if color_format.lower().endswith("-srgb"):
        return (
            _srgb_channel_to_linear(r),
            _srgb_channel_to_linear(g),
            _srgb_channel_to_linear(b),
            a,
        )
    return (r, g, b, a)


def save_rgba_png(rgba: NDArray[np.uint8], path: Path) -> Path:
    """Encode an ``(H, W, 4)`` ``uint8`` RGBA image to PNG using Python stdlib ``zlib``."""
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ContractValidationError(f"Expected (H, W, 4) uint8 RGBA array, got {arr.shape}.")
    height, width, _ = arr.shape
    if height <= 0 or width <= 0:
        raise ContractValidationError(f"PNG dimensions must be > 0, got {width}x{height}.")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    # Prepend filter type 0 (None) to every scanline
    scanlines = bytearray()
    row_bytes = width * 4
    raw = arr.tobytes()
    for y in range(height):
        scanlines.append(0)
        start = y * row_bytes
        scanlines.extend(raw[start : start + row_bytes])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(scanlines), level=6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)
    return path


# ---------------------------------------------------------------------------
# Internal Cached Bucket Upload Descriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _CachedClipSlice:
    """Cached GPU slice placement for one visible clip layer (reused across playhead/EQ frames)."""

    clip_id: str
    lane_x: float
    lane_y: float
    lane_w: float
    lane_h: float
    vis_x0: float
    vis_x1: float
    frames_per_pixel: float
    identity_t_to_s_offset: float
    frames_per_bucket: float
    active_t_min_rel: float
    active_t_max_rel: float
    bucket_offset: int
    bucket_count: int
    warp_offset: int
    warp_count: int
    is_overlaid: bool


# ---------------------------------------------------------------------------
# 1. Shared Single-Pass Two-Pipeline WebGPU Engine (`TimelineGpuEngine`)
# ---------------------------------------------------------------------------


class TimelineGpuEngine:
    """Shared WGSL timeline renderer used by both offscreen and ``QRenderWidget`` targets.

    - Zero per-frame GPU pipeline, texture, or bind-group churn.
    - Separates expensive mipmap/bucket ``STORAGE`` uploads from cheap uniform/overlay
      updates so 60+ FPS playhead motion and live EQ knob drags never re-slice ``.msmp``
      files or re-upload waveform storage buffers.
    """

    def __init__(
        self,
        device: wgpu.GPUDevice,
        *,
        color_format: str = "rgba8unorm",
    ) -> None:
        self._device = device
        self._color_format = str(color_format)
        self._is_srgb_target = self._color_format.lower().endswith("-srgb")
        self._disposed = False

        # Dynamic uniform offset alignment (always >= 256 B)
        min_align = int(device.limits.get("min-uniform-buffer-offset-alignment", 256))
        self._uniform_stride = max(256, min_align)

        # Telemetry counters for performance/dirty-path verification
        self._bucket_upload_count: int = 0
        self._frame_render_count: int = 0

        # Cached bucket upload signature & slice metadata (for fast playhead/EQ path)
        self._last_bucket_key: tuple[object, ...] | None = None
        self._cached_slices: list[_CachedClipSlice] = []
        self._cached_clip_keys: list[str] = []

        # Allocate initial minimum-sized persistent GPU buffers (>= 256 B, never 0-sized)
        self._rect_frame_uniform_buf = device.create_buffer(
            size=_MIN_BUFFER_BYTES,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            label="timeline_rect_frame_uniforms",
        )
        self._rect_storage_cap = 16_384
        self._rect_storage_buf = device.create_buffer(
            size=self._rect_storage_cap,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
            label="timeline_rect_instances",
        )

        self._wf_uniform_cap = self._uniform_stride * 16
        self._wf_uniform_buf = device.create_buffer(
            size=self._wf_uniform_cap,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            label="timeline_waveform_uniforms",
        )
        self._bucket_storage_cap = 65_536
        self._bucket_storage_buf = device.create_buffer(
            size=self._bucket_storage_cap,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
            label="timeline_waveform_buckets",
        )
        self._warp_storage_cap = 4_096
        self._warp_storage_buf = device.create_buffer(
            size=self._warp_storage_cap,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
            label="timeline_warp_knots",
        )

        # Compile inline WGSL modules and build immutable pipelines & layouts
        self._rect_shader = device.create_shader_module(
            code=_RECT_WGSL,
            label="timeline_rect_wgsl",
        )
        self._wf_shader = device.create_shader_module(
            code=_WAVEFORM_WGSL,
            label="timeline_waveform_wgsl",
        )

        self._rect_bgl = device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
                    "buffer": {"type": wgpu.BufferBindingType.uniform},
                },
                {
                    "binding": 1,
                    "visibility": wgpu.ShaderStage.VERTEX,
                    "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                },
            ],
            label="timeline_rect_bgl",
        )
        self._wf_bgl = device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT,
                    "buffer": {
                        "type": wgpu.BufferBindingType.uniform,
                        "has_dynamic_offset": True,
                        "min_binding_size": _WAVEFORM_UNIFORM_DATA_BYTES,
                    },
                },
                {
                    "binding": 1,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                },
                {
                    "binding": 2,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                },
            ],
            label="timeline_waveform_bgl",
        )

        blend_state: dict[str, object] = {
            "color": {
                "src_factor": wgpu.BlendFactor.src_alpha,
                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                "operation": wgpu.BlendOperation.add,
            },
            "alpha": {
                "src_factor": wgpu.BlendFactor.one,
                "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                "operation": wgpu.BlendOperation.add,
            },
        }

        self._rect_pipeline = device.create_render_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[self._rect_bgl]),
            vertex={"module": self._rect_shader, "entry_point": "vs_main", "buffers": []},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            fragment={
                "module": self._rect_shader,
                "entry_point": "fs_main",
                "targets": [{"format": self._color_format, "blend": blend_state}],
            },
            label="timeline_rect_pipeline",
        )

        self._wf_pipeline = device.create_render_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[self._wf_bgl]),
            vertex={"module": self._wf_shader, "entry_point": "vs_main", "buffers": []},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            fragment={
                "module": self._wf_shader,
                "entry_point": "fs_main",
                "targets": [{"format": self._color_format, "blend": blend_state}],
            },
            label="timeline_waveform_pipeline",
        )

        self._rect_bg = self._create_rect_bind_group()
        self._wf_bg = self._create_wf_bind_group()

    @property
    def device(self) -> wgpu.GPUDevice:
        return self._device

    @property
    def color_format(self) -> str:
        return self._color_format

    @property
    def uniform_stride(self) -> int:
        return self._uniform_stride

    @property
    def bucket_upload_count(self) -> int:
        """Number of times waveform mipmap bucket ``STORAGE`` data was uploaded."""
        return self._bucket_upload_count

    @property
    def frame_render_count(self) -> int:
        """Total number of GPU frames encoded and submitted."""
        return self._frame_render_count

    @property
    def is_disposed(self) -> bool:
        return self._disposed

    def _create_rect_bind_group(self) -> wgpu.GPUBindGroup:
        return self._device.create_bind_group(
            layout=self._rect_bgl,
            entries=[
                {
                    "binding": 0,
                    "resource": {
                        "buffer": self._rect_frame_uniform_buf,
                        "offset": 0,
                        "size": _RECT_FRAME_UNIFORM_BYTES,
                    },
                },
                {
                    "binding": 1,
                    "resource": {
                        "buffer": self._rect_storage_buf,
                        "offset": 0,
                        "size": self._rect_storage_cap,
                    },
                },
            ],
            label="timeline_rect_bg",
        )

    def _create_wf_bind_group(self) -> wgpu.GPUBindGroup:
        return self._device.create_bind_group(
            layout=self._wf_bgl,
            entries=[
                {
                    "binding": 0,
                    "resource": {
                        "buffer": self._wf_uniform_buf,
                        "offset": 0,
                        "size": _WAVEFORM_UNIFORM_DATA_BYTES,
                    },
                },
                {
                    "binding": 1,
                    "resource": {
                        "buffer": self._bucket_storage_buf,
                        "offset": 0,
                        "size": self._bucket_storage_cap,
                    },
                },
                {
                    "binding": 2,
                    "resource": {
                        "buffer": self._warp_storage_buf,
                        "offset": 0,
                        "size": self._warp_storage_cap,
                    },
                },
            ],
            label="timeline_wf_bg",
        )

    def _ensure_rect_storage(self, needed_bytes: int) -> None:
        if needed_bytes <= self._rect_storage_cap:
            return
        new_cap = _next_capacity(needed_bytes, self._rect_storage_cap)
        self._rect_storage_buf.destroy()
        self._rect_storage_buf = self._device.create_buffer(
            size=new_cap,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
            label="timeline_rect_instances",
        )
        self._rect_storage_cap = new_cap
        self._rect_bg = self._create_rect_bind_group()

    def _ensure_wf_buffers(
        self,
        *,
        uniform_bytes: int,
        bucket_bytes: int,
        warp_bytes: int,
    ) -> None:
        rebind = False
        if uniform_bytes > self._wf_uniform_cap:
            new_cap = _next_capacity(uniform_bytes, self._wf_uniform_cap)
            self._wf_uniform_buf.destroy()
            self._wf_uniform_buf = self._device.create_buffer(
                size=new_cap,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                label="timeline_waveform_uniforms",
            )
            self._wf_uniform_cap = new_cap
            rebind = True
        if bucket_bytes > self._bucket_storage_cap:
            new_cap = _next_capacity(bucket_bytes, self._bucket_storage_cap)
            self._bucket_storage_buf.destroy()
            self._bucket_storage_buf = self._device.create_buffer(
                size=new_cap,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                label="timeline_waveform_buckets",
            )
            self._bucket_storage_cap = new_cap
            rebind = True
        if warp_bytes > self._warp_storage_cap:
            new_cap = _next_capacity(warp_bytes, self._warp_storage_cap)
            self._warp_storage_buf.destroy()
            self._warp_storage_buf = self._device.create_buffer(
                size=new_cap,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                label="timeline_warp_knots",
            )
            self._warp_storage_cap = new_cap
            rebind = True
        if rebind:
            self._wf_bg = self._create_wf_bind_group()

    def invalidate_bucket_cache(self) -> None:
        """Force mipmap bucket re-slicing and GPU upload on the next rendered frame."""
        self._last_bucket_key = None

    def _compute_bucket_signature(
        self,
        vp: TimelineViewport,
        layout: TimelineLayout,
        mipmaps: MipmapLookup,
        *,
        pixel_ratio: float,
    ) -> tuple[object, ...]:
        """Compute structural signature covering everything that affects mipmap slices & warps.

        Excludes playhead, hover/selection, snap guide, beatgrid slip, vertical scroll, and
        EQ isolator / gain / mute / solo so those fast-path updates reuse uploaded GPU buckets.
        """
        clip_sigs: list[tuple[object, ...]] = []
        for lane in layout.lanes:
            if lane.is_track_header:
                continue
            for layer in lane.layers:
                clip = layer.clip
                mm = resolve_clip_mipmap(clip, mipmaps)
                mm_id = (
                    (
                        mm.header.source_digest,
                        mm.payload_sha256,
                        mm.header.total_frames,
                        mm.dtype,
                        mm.path,
                    )
                    if mm is not None and not mm.is_closed
                    else None
                )
                clip_sigs.append(
                    (
                        clip.clip_id,
                        clip.source_in_frame,
                        clip.source_out_frame,
                        clip.timeline_offset_frames,
                        clip.time_map,
                        lane.x,
                        lane.width,
                        lane.is_overlaid,
                        mm_id,
                    )
                )
        return (
            vp.start_frame,
            vp.frames_per_pixel,
            vp.viewport_width_px,
            vp.timeline_left_px,
            round(pixel_ratio, 4),
            tuple(clip_sigs),
        )

    def _upload_buckets_and_warps(
        self,
        vp: TimelineViewport,
        layout: TimelineLayout,
        mipmaps: MipmapLookup,
        *,
        pixel_ratio: float,
    ) -> None:
        fpp = vp.frames_per_pixel
        dpr = max(0.5, float(pixel_ratio))

        pending_slices: list[tuple[MipmapSlice, int]] = []
        total_buckets = 0
        warp_pairs: list[tuple[float, float]] = []
        slices: list[_CachedClipSlice] = []
        clip_keys: list[str] = []

        for lane in layout.lanes:
            if lane.is_track_header:
                continue
            for layer in lane.layers:
                clip = layer.clip
                mm = resolve_clip_mipmap(clip, mipmaps)
                if mm is None or mm.is_closed:
                    continue

                tmap = layer.time_map
                clip_x0 = vp.frame_to_x(float(tmap.active_timeline_start_frame))
                clip_x1 = vp.frame_to_x(float(tmap.active_timeline_end_frame))
                vis_x0 = max(lane.x, clip_x0)
                vis_x1 = min(lane.right, clip_x1)
                if vis_x1 <= vis_x0:
                    continue

                # Float64 target-frame origin at x = lane.x (zero f32 precision loss > 2^24!)
                t_origin_f64 = vp.start_frame - float(clip.timeline_offset_frames)
                t_vis_lo = (vis_x0 - 1.0 - lane.x) * fpp + t_origin_f64
                t_vis_hi = (vis_x1 + 1.0 - lane.x) * fpp + t_origin_f64

                active_t0 = float(tmap.knot_target_frames[0])
                active_t1 = float(tmap.total_output_frames)
                t_q_lo = max(active_t0, t_vis_lo)
                t_q_hi = min(active_t1, t_vis_hi)
                if t_q_hi <= t_q_lo:
                    continue

                s_rel_lo = tmap.clip_target_to_source(t_q_lo)
                s_rel_hi = tmap.clip_target_to_source(t_q_hi)
                src_start = max(
                    clip.source_in_frame,
                    math.floor(s_rel_lo) + clip.source_in_frame,
                )
                src_end = min(
                    clip.source_out_frame,
                    math.ceil(s_rel_hi) + clip.source_in_frame + 1,
                )
                if src_end <= src_start:
                    continue

                # Account for local stretch/compression rate and HiDPI physical pixels in LOD
                src_span = max(1.0, s_rel_hi - s_rel_lo)
                px_span_phys = max(1.0, (vis_x1 - vis_x0) * dpr)
                effective_fpp = max(1.0, src_span / px_span_phys)

                mm_slice = mm.query_frame_range(
                    src_start,
                    src_end,
                    frames_per_pixel=effective_fpp,
                    copy=False,
                )
                if mm_slice.is_empty:
                    continue

                # Float64 source-frame origin for bucket index 0 of this slice
                s_origin_f64 = float(mm_slice.first_bucket_frame - clip.source_in_frame)
                identity_offset = t_origin_f64 - s_origin_f64

                warp_offset = len(warp_pairs)
                if tmap.is_identity:
                    warp_count = 0
                else:
                    clipped_knots = tmap.visible_knots_for_target_span(t_vis_lo, t_vis_hi)
                    if len(clipped_knots) >= 2:
                        for ks, kt in clipped_knots:
                            warp_pairs.append((float(ks - s_origin_f64), float(kt - t_origin_f64)))
                        warp_count = len(clipped_knots)
                    else:
                        warp_count = 0

                pending_slices.append((mm_slice, total_buckets * MIPMAP_SUMMARY_CHANNELS * 4))
                slices.append(
                    _CachedClipSlice(
                        clip_id=clip.clip_id,
                        lane_x=lane.x,
                        lane_y=lane.y,
                        lane_w=lane.width,
                        lane_h=lane.height,
                        vis_x0=vis_x0,
                        vis_x1=vis_x1,
                        frames_per_pixel=fpp,
                        identity_t_to_s_offset=float(identity_offset),
                        frames_per_bucket=float(mm_slice.level.frames_per_bucket),
                        active_t_min_rel=float(active_t0 - t_origin_f64),
                        active_t_max_rel=float(active_t1 - t_origin_f64),
                        bucket_offset=total_buckets,
                        bucket_count=mm_slice.bucket_count,
                        warp_offset=warp_offset,
                        warp_count=warp_count,
                        is_overlaid=lane.is_overlaid,
                    )
                )
                clip_keys.append(clip.clip_id)
                total_buckets += mm_slice.bucket_count

        total_bucket_bytes = total_buckets * MIPMAP_SUMMARY_CHANNELS * 4
        warp_arr = (
            np.asarray(warp_pairs, dtype=np.float32)
            if warp_pairs
            else np.zeros((1, 2), dtype=np.float32)
        )
        warp_bytes = np.ascontiguousarray(warp_arr, dtype=np.float32).tobytes()

        needed_uniform_bytes = max(self._uniform_stride, len(slices) * self._uniform_stride)
        needed_bucket_bytes = max(_MIN_BUFFER_BYTES, total_bucket_bytes)
        needed_warp_bytes = max(_MIN_BUFFER_BYTES, len(warp_bytes))
        self._ensure_wf_buffers(
            uniform_bytes=needed_uniform_bytes,
            bucket_bytes=needed_bucket_bytes,
            warp_bytes=needed_warp_bytes,
        )

        # True zero-copy upload for FLOAT32 slices (releasing mmap export ref immediately)
        for mm_s, byte_off in pending_slices:
            if mm_s.dtype is MipmapDType.FLOAT32:
                with mm_s.as_bytes_view() as mv:
                    self._device.queue.write_buffer(self._bucket_storage_buf, byte_off, mv)
            else:
                upcast = np.ascontiguousarray(mm_s.buckets, dtype=np.float32)
                self._device.queue.write_buffer(self._bucket_storage_buf, byte_off, upcast)

        self._device.queue.write_buffer(self._warp_storage_buf, 0, warp_bytes)

        self._cached_slices = slices
        self._cached_clip_keys = clip_keys
        self._bucket_upload_count += 1

    def _build_rect_instances(
        self,
        state: TimelineState,
        vp: TimelineViewport,
        layout: TimelineLayout,
        *,
        logical_w: float,
        logical_h: float,
    ) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]], list[tuple[float, ...]]]:
        bg_rects: list[tuple[float, ...]] = []
        lane_fg_rects: list[tuple[float, ...]] = []
        ruler_fg_rects: list[tuple[float, ...]] = []

        def _push(
            target: list[tuple[float, ...]],
            rect: tuple[float, float, float, float],
            fill: tuple[float, float, float, float],
            border: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
            *,
            border_px: float = 0.0,
            radius_px: float = 0.0,
            kind: float = _SHAPE_ROUNDED_RECT,
            dash_px: float = 0.0,
        ) -> None:
            if rect[2] <= 0.0 or rect[3] <= 0.0:
                return
            target.append((*rect, *fill, *border, border_px, radius_px, kind, dash_px))

        # 1. Top-left header corner + Phrase ruler + Beat ruler backdrops
        cfg = layout.config
        if layout.phrase_ruler_rect.x > 0.0:
            _push(
                bg_rects,
                (0.0, 0.0, layout.phrase_ruler_rect.x, cfg.rulers_total_height_px),
                _HEADER_BG_RGBA,
                _HEADER_BORDER_RGBA,
                border_px=1.0,
            )
        pr = layout.phrase_ruler_rect
        _push(
            bg_rects,
            (pr.x, pr.y, pr.width, pr.height),
            _RULER_BG_RGBA,
            _LANE_BORDER_RGBA,
            border_px=1.0,
        )
        br = layout.beat_ruler_rect
        _push(
            bg_rects,
            (br.x, br.y, br.width, br.height),
            _BEAT_RULER_BG_RGBA,
            _LANE_BORDER_RGBA,
            border_px=1.0,
        )

        # 2. Color-coded Phrase Ruler blocks from reference track
        ref_track = state.reference_track()
        ref_shift = 0
        if ref_track is not None:
            ref_clip_off = state.reference_clip_offset_frames(ref_track.track_id)
            ref_slip = (
                ref_track.beat_grid.slip_offset_frames if ref_track.beat_grid is not None else 0
            )
            ref_shift = ref_clip_off + ref_slip
            for phrase in ref_track.phrases:
                x0 = vp.frame_to_x(float(phrase.start_frame + ref_shift))
                x1 = vp.frame_to_x(float(phrase.end_frame + ref_shift))
                cx0 = max(pr.x, x0)
                cx1 = min(pr.right, x1)
                if cx1 - cx0 < 1.0:
                    continue
                p_col = PHRASE_COLORS_RGBA.get(phrase.label, (0.35, 0.45, 0.65, 0.90))
                _push(
                    bg_rects,
                    (cx0 + 1.0, pr.y + 3.0, max(1.0, (cx1 - cx0) - 2.0), max(2.0, pr.height - 6.0)),
                    p_col,
                    (1.0, 1.0, 1.0, 0.25),
                    border_px=1.0,
                    radius_px=4.0,
                )

        # 3. Lane backdrops, left track headers/collapse indicators, clip backgrounds & borders
        rulers_bottom = cfg.rulers_total_height_px
        tracks_by_id = {t.track_id: t for t in state.manifest.tracks}
        primary_clip_by_track: dict[str, StemClip] = {}
        for clip in state.manifest.clips:
            if clip.track_id not in primary_clip_by_track or clip.stem_kind is StemKind.FULL_MIX:
                primary_clip_by_track[clip.track_id] = clip

        for lane in layout.lanes:
            if lane.bottom <= rulers_bottom or lane.y >= logical_h:
                continue
            vis_y = max(rulers_bottom, lane.y)
            vis_h = min(logical_h, lane.bottom) - vis_y
            if vis_h <= 0.0:
                continue

            # Left header gutter
            if lane.header_width > 0.0:
                h_fill = _HEADER_TRACK_BAR_RGBA if lane.is_track_header else _HEADER_BG_RGBA
                _push(
                    bg_rects,
                    (lane.header_x, vis_y, lane.header_width, vis_h),
                    h_fill,
                    _HEADER_BORDER_RGBA,
                    border_px=1.0,
                )
                # Vertical stem-color accent pill on left edge
                badge_col = (
                    STEM_BADGE_COLORS_RGBA.get(lane.stem_kind, (0.55, 0.62, 0.74, 1.0))
                    if lane.stem_kind is not None
                    else (0.42, 0.72, 0.92, 1.0)
                )
                _push(
                    bg_rects,
                    (lane.header_x + 4.0, vis_y + 4.0, 5.0, max(2.0, vis_h - 8.0)),
                    badge_col,
                    radius_px=2.0,
                )
                # Mode indicator bar (1=collapsed, 2=expanded stacked, 3=overlaid)
                mode_bars = (
                    1
                    if lane.display_mode is LaneDisplayMode.COLLAPSED
                    else (2 if lane.display_mode is LaneDisplayMode.EXPANDED_STACKED else 3)
                )
                if (
                    lane.is_track_header
                    or lane.display_mode is not LaneDisplayMode.EXPANDED_STACKED
                ):
                    for b_i in range(mode_bars):
                        _push(
                            bg_rects,
                            (
                                lane.header_x + lane.header_width - 26.0 + b_i * 7.0,
                                vis_y + min(8.0, vis_h * 0.35),
                                4.0,
                                max(4.0, min(10.0, vis_h * 0.45)),
                            ),
                            (0.66, 0.76, 0.92, 0.90),
                            radius_px=1.0,
                        )

            # Lane waveform background
            l_fill = (
                _HEADER_TRACK_BAR_RGBA
                if lane.is_track_header
                else (
                    _LANE_SUB_BG_RGBA
                    if lane.display_mode is LaneDisplayMode.EXPANDED_STACKED
                    else _LANE_BG_RGBA
                )
            )
            _push(
                bg_rects,
                (lane.x, vis_y, lane.width, vis_h),
                l_fill,
                _LANE_BORDER_RGBA,
                border_px=1.0,
            )

            if lane.is_track_header:
                continue

            # Subtle lane center zero-axis line
            center_y = lane.y + 0.5 * lane.height
            if rulers_bottom < center_y < logical_h:
                _push(bg_rects, (lane.x, center_y, lane.width, 1.0), _LANE_AXIS_RGBA)

            # Clip backdrop boxes & foreground selection borders + WarpAnchor markers
            for layer in lane.layers:
                clip = layer.clip
                tmap = layer.time_map
                cx0 = max(lane.x, vp.frame_to_x(float(tmap.active_timeline_start_frame)))
                cx1 = min(lane.right, vp.frame_to_x(float(tmap.active_timeline_end_frame)))
                if cx1 - cx0 >= 1.0:
                    if not lane.is_overlaid or layer.layer_index == 0:
                        _push(
                            bg_rects,
                            (cx0, vis_y + 2.0, cx1 - cx0, max(2.0, vis_h - 4.0)),
                            _CLIP_FILL_RGBA,
                            radius_px=4.0,
                        )
                    is_selected = clip.clip_id == state.selected_clip_id
                    border_col = _CLIP_SELECTED_BORDER_RGBA if is_selected else _CLIP_BORDER_RGBA
                    _push(
                        lane_fg_rects,
                        (cx0, vis_y + 2.0, cx1 - cx0, max(2.0, vis_h - 4.0)),
                        (0.0, 0.0, 0.0, 0.0),
                        border_col,
                        border_px=2.0 if is_selected else 1.0,
                        radius_px=4.0,
                    )

                # WarpAnchor stems & diamond pin markers
                marker_y = lane.y + min(14.0, lane.height * 0.25)
                for a_idx, anchor in enumerate(clip.time_map):
                    tl_frame = float(clip.timeline_offset_frames + anchor.target_frame)
                    ax = vp.frame_to_x(tl_frame)
                    if ax < lane.x or ax > lane.right:
                        continue
                    is_active = state.selected_warp_anchor == (
                        clip.clip_id,
                        a_idx,
                    ) or state.hovered_warp_anchor == (clip.clip_id, a_idx)
                    _push(
                        lane_fg_rects,
                        (ax - 0.5, vis_y + 2.0, 1.5 if is_active else 1.0, max(2.0, vis_h - 4.0)),
                        _WARP_PIN_ACTIVE_RGBA if is_active else _WARP_STEM_RGBA,
                        kind=_SHAPE_VERTICAL_LINE,
                    )
                    if rulers_bottom <= marker_y <= logical_h:
                        pin_sz = 13.0 if is_active else 10.0
                        _push(
                            lane_fg_rects,
                            (ax - 0.5 * pin_sz, marker_y - 0.5 * pin_sz, pin_sz, pin_sz),
                            _WARP_PIN_ACTIVE_RGBA if is_active else _WARP_PIN_RGBA,
                            _WARP_PIN_ACTIVE_BORDER_RGBA if is_active else _WARP_PIN_BORDER_RGBA,
                            border_px=1.5,
                            kind=_SHAPE_DIAMOND_PIN,
                        )

            # Per-track beatgrid lines mapped through slip + warp anchors
            track = tracks_by_id.get(lane.track_id)
            if track is not None and track.beat_grid is not None:
                grid_clip = (
                    lane.layers[0].clip if lane.layers else primary_clip_by_track.get(lane.track_id)
                )
                for tl_frame, beat in mapped_beat_timeline_frames(track.beat_grid, grid_clip):
                    bx = vp.frame_to_x(tl_frame)
                    if bx < lane.x or bx > lane.right:
                        continue
                    if beat.is_downbeat:
                        _push(
                            lane_fg_rects,
                            (bx - 0.75, vis_y, 1.5, vis_h),
                            _DOWNBEAT_LINE_RGBA,
                            kind=_SHAPE_VERTICAL_LINE,
                        )
                    else:
                        _push(
                            lane_fg_rects,
                            (bx - 0.5, vis_y, 1.0, vis_h),
                            _BEAT_LINE_RGBA,
                            kind=_SHAPE_VERTICAL_LINE,
                        )

        # 4. Beat ruler ticks from reference track
        if ref_track is not None and ref_track.beat_grid is not None:
            ref_primary = primary_clip_by_track.get(ref_track.track_id)
            for tl_frame, beat in mapped_beat_timeline_frames(ref_track.beat_grid, ref_primary):
                bx = vp.frame_to_x(tl_frame)
                if bx < br.x or bx > br.right:
                    continue
                tick_h = br.height * (0.85 if beat.is_downbeat else 0.45)
                _push(
                    ruler_fg_rects,
                    (bx - 0.5, br.bottom - tick_h, 1.5 if beat.is_downbeat else 1.0, tick_h),
                    _DOWNBEAT_LINE_RGBA if beat.is_downbeat else _BEAT_LINE_RGBA,
                    kind=_SHAPE_VERTICAL_LINE,
                )

        # 5. Active magnetic phrase-snap vertical guide line (dashed emerald/cyan)
        guide = state.active_snap_guide
        if guide is not None and guide.is_snapped:
            gx = vp.frame_to_x(float(guide.frame))
            if pr.x <= gx <= pr.right:
                _push(
                    ruler_fg_rects,
                    (gx - 1.0, 0.0, 2.0, logical_h),
                    _SNAP_GUIDE_RGBA,
                    kind=_SHAPE_VERTICAL_LINE,
                    dash_px=10.0,
                )

        # 6. Playhead vertical cursor + downward top cap
        px = vp.frame_to_x(float(state.playhead_frame))
        if pr.x <= px <= pr.right:
            _push(
                ruler_fg_rects,
                (px - 1.0, 0.0, 2.0, logical_h),
                _PLAYHEAD_RGBA,
                kind=_SHAPE_VERTICAL_LINE,
            )
            _push(
                ruler_fg_rects,
                (px - 6.0, 0.0, 12.0, 11.0),
                _PLAYHEAD_CAP_RGBA,
                kind=_SHAPE_PLAYHEAD_CAP,
            )

        return (bg_rects, lane_fg_rects, ruler_fg_rects)

    def render_to_texture_view(
        self,
        texture_view: wgpu.GPUTextureView,
        state: TimelineState,
        mipmaps: MipmapLookup,
        *,
        logical_width: float,
        logical_height: float,
        pixel_ratio: float = 1.0,
        force_bucket_upload: bool = False,
    ) -> None:
        """Encode and submit one full timeline frame without mutating ``state``."""
        if self._disposed:
            raise AudioProcessingError("TimelineGpuEngine has been disposed.")
        log_w = max(1.0, float(logical_width))
        log_h = max(1.0, float(logical_height))
        dpr = max(0.5, float(pixel_ratio))

        # Strictly read-only on `state`: compute local viewport & layout for target dimensions
        vp = state.viewport
        render_vp = (
            vp
            if (
                math.isclose(vp.viewport_width_px, log_w, abs_tol=1e-3)
                and math.isclose(vp.viewport_height_px, log_h, abs_tol=1e-3)
            )
            else vp.with_size(
                log_w,
                log_h,
                timeline_left_px=state.layout_config.header_width_px,
            )
        )
        layout = compute_timeline_layout(
            state.manifest,
            render_vp,
            state.lane_modes,
            state.layout_config,
        )

        # Check fast-path signature: only re-slice/upload buckets when structural/viewport changed!
        sig = self._compute_bucket_signature(render_vp, layout, mipmaps, pixel_ratio=dpr)
        if force_bucket_upload or sig != self._last_bucket_key:
            self._upload_buckets_and_warps(render_vp, layout, mipmaps, pixel_ratio=dpr)
            self._last_bucket_key = sig

        # Resolve current per-layer lane Y & EQ multipliers for cached waveform slices (fast path!)
        layer_lookup: dict[str, tuple[LaneRect, LaneLayerItem]] = {}
        for lane in layout.lanes:
            if lane.is_track_header:
                continue
            for layer in lane.layers:
                layer_lookup[layer.clip.clip_id] = (lane, layer)

        # Pack per-clip dynamic uniforms (stride >= 256 B)
        draw_indices: list[int] = []
        n_slices = len(self._cached_slices)
        if n_slices > 0:
            uniform_buf_bytes = bytearray(n_slices * self._uniform_stride)
            rulers_bottom = layout.config.rulers_total_height_px
            for slot_idx, cslice in enumerate(self._cached_slices):
                entry = layer_lookup.get(cslice.clip_id)
                if entry is None:
                    continue
                lane, layer = entry
                if lane.bottom <= rulers_bottom or lane.y >= log_h:
                    continue
                eq = layer.eq
                _WAVEFORM_UNIFORM_STRUCT.pack_into(
                    uniform_buf_bytes,
                    slot_idx * self._uniform_stride,
                    log_w,
                    log_h,
                    dpr,
                    1.0 if self._is_srgb_target else 0.0,
                    lane.x,
                    lane.y,
                    lane.width,
                    lane.height,
                    cslice.vis_x0,
                    cslice.vis_x1,
                    cslice.frames_per_pixel,
                    cslice.identity_t_to_s_offset,
                    cslice.frames_per_bucket,
                    cslice.active_t_min_rel,
                    cslice.active_t_max_rel,
                    eq.gain_scale,
                    eq.r_scale,
                    eq.g_scale,
                    eq.b_scale,
                    eq.alpha,
                    cslice.bucket_offset,
                    cslice.bucket_count,
                    cslice.warp_offset,
                    cslice.warp_count,
                    1 if cslice.is_overlaid else 0,
                    1 if eq.is_muted else 0,
                    _MAX_FRAGMENT_REDUCE_ITERS,
                    0,
                )
                draw_indices.append(slot_idx)
            self._device.queue.write_buffer(self._wf_uniform_buf, 0, uniform_buf_bytes)

        # Build & upload background + lane-overlay + ruler-overlay instanced UI geometry
        bg_rects, lane_fg_rects, ruler_fg_rects = self._build_rect_instances(
            state,
            render_vp,
            layout,
            logical_w=log_w,
            logical_h=log_h,
        )
        n_bg = len(bg_rects)
        n_lane_fg = len(lane_fg_rects)
        n_ruler_fg = len(ruler_fg_rects)
        all_rects = bg_rects + lane_fg_rects + ruler_fg_rects

        frame_u_bytes = struct.pack(
            "<4f",
            log_w,
            log_h,
            dpr,
            1.0 if self._is_srgb_target else 0.0,
        )
        self._device.queue.write_buffer(self._rect_frame_uniform_buf, 0, frame_u_bytes)

        if all_rects:
            rect_arr = np.asarray(all_rects, dtype=np.float32)
            rect_bytes = np.ascontiguousarray(rect_arr, dtype=np.float32).tobytes()
            self._ensure_rect_storage(len(rect_bytes))
            self._device.queue.write_buffer(self._rect_storage_buf, 0, rect_bytes)

        phys_w = max(1, round(log_w * dpr))
        phys_h = max(1, round(log_h * dpr))
        raw_sc_x = max(0, math.floor(layout.phrase_ruler_rect.x * dpr))
        raw_sc_y = max(0, math.floor(layout.config.rulers_total_height_px * dpr))
        has_timeline_x = raw_sc_x < phys_w
        has_lane_area = has_timeline_x and (raw_sc_y < phys_h)

        # Single WebGPU render pass: Backgrounds -> Waveforms -> Lane Overlays -> Ruler/Playhead
        encoder = self._device.create_command_encoder(label="timeline_frame_encoder")
        rpass = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": texture_view,
                    "resolve_target": None,
                    "clear_value": _clear_color_for_format(self._color_format),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ]
        )

        # 1. Studio lane backdrops, headers, clip fills, color-coded phrase ruler
        if n_bg > 0:
            rpass.set_pipeline(self._rect_pipeline)
            rpass.set_bind_group(0, self._rect_bg)
            rpass.draw(6, n_bg, 0, 0)

        # 2. Multi-resolution RGB mipmap waveforms + lane overlays scissored strictly inside lanes
        if has_lane_area:
            lane_sc_w = phys_w - raw_sc_x
            lane_sc_h = phys_h - raw_sc_y
            rpass.set_scissor_rect(raw_sc_x, raw_sc_y, lane_sc_w, lane_sc_h)
            if draw_indices:
                rpass.set_pipeline(self._wf_pipeline)
                for slot_idx in draw_indices:
                    rpass.set_bind_group(0, self._wf_bg, [slot_idx * self._uniform_stride])
                    rpass.draw(6, 1, 0, 0)
            if n_lane_fg > 0:
                rpass.set_pipeline(self._rect_pipeline)
                rpass.set_bind_group(0, self._rect_bg)
                rpass.draw(6, n_lane_fg, 0, n_bg)

        # 3. Beat ruler ticks, magnetic snap guide, playhead cursor/cap (never bleed into header!)
        if n_ruler_fg > 0 and has_timeline_x:
            rpass.set_scissor_rect(raw_sc_x, 0, phys_w - raw_sc_x, phys_h)
            rpass.set_pipeline(self._rect_pipeline)
            rpass.set_bind_group(0, self._rect_bg)
            rpass.draw(6, n_ruler_fg, 0, n_bg + n_lane_fg)

        rpass.end()
        self._device.queue.submit([encoder.finish()])
        self._frame_render_count += 1

    def destroy(self) -> None:
        """Idempotently release all GPU buffers owned by this engine."""
        if self._disposed:
            return
        self._disposed = True
        for buf in (
            self._rect_frame_uniform_buf,
            self._rect_storage_buf,
            self._wf_uniform_buf,
            self._bucket_storage_buf,
            self._warp_storage_buf,
        ):
            buf.destroy()
        self._cached_slices.clear()
        self._cached_clip_keys.clear()
        self._last_bucket_key = None


# ---------------------------------------------------------------------------
# 2. Shared Offscreen RGBA8Unorm Renderer (`OffscreenTimelineRenderer`)
# ---------------------------------------------------------------------------


class OffscreenTimelineRenderer:
    """Executes the exact shared WGSL pipelines onto an offscreen ``RGBA8Unorm`` texture."""

    def __init__(
        self,
        *,
        device: wgpu.GPUDevice | None = None,
        width: int = 1280,
        height: int = 640,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ContractValidationError(
                f"Offscreen dimensions must be > 0, got {width}x{height}."
            )
        if device is None:
            self._adapter, self._device = create_wgpu_device()
            self._owns_device = True
        else:
            self._adapter = None
            self._device = device
            self._owns_device = False

        self._engine = TimelineGpuEngine(
            self._device,
            color_format=wgpu.TextureFormat.rgba8unorm,
        )
        self._tex_width = 0
        self._tex_height = 0
        self._texture: wgpu.GPUTexture | None = None
        self._disposed = False
        self._ensure_texture(int(width), int(height))

    @property
    def device(self) -> wgpu.GPUDevice:
        return self._device

    @property
    def engine(self) -> TimelineGpuEngine:
        return self._engine

    @property
    def is_disposed(self) -> bool:
        return self._disposed

    def _ensure_texture(self, width: int, height: int) -> wgpu.GPUTexture:
        if self._texture is not None and self._tex_width == width and self._tex_height == height:
            return self._texture
        if self._texture is not None:
            self._texture.destroy()
        self._texture = self._device.create_texture(
            size=(width, height, 1),
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
            label="timeline_offscreen_rgba8",
        )
        self._tex_width = width
        self._tex_height = height
        return self._texture

    def render_rgba(
        self,
        state: TimelineState,
        mipmaps: MipmapLookup,
        *,
        width: int | None = None,
        height: int | None = None,
        pixel_ratio: float = 1.0,
        force_bucket_upload: bool = False,
    ) -> NDArray[np.uint8]:
        """Render ``state`` to an ``RGBA8Unorm`` texture and return ``(H, W, 4)`` ``uint8``."""
        if self._disposed:
            raise AudioProcessingError("OffscreenTimelineRenderer has been disposed.")
        dpr = max(0.5, float(pixel_ratio))
        log_w = float(width) if width is not None else state.viewport.viewport_width_px
        log_h = float(height) if height is not None else state.viewport.viewport_height_px
        phys_w = max(1, round(log_w * dpr))
        phys_h = max(1, round(log_h * dpr))

        tex = self._ensure_texture(phys_w, phys_h)
        self._engine.render_to_texture_view(
            tex.create_view(),
            state,
            mipmaps,
            logical_width=log_w,
            logical_height=log_h,
            pixel_ratio=dpr,
            force_bucket_upload=force_bucket_upload,
        )

        bytes_per_row = _align_up(phys_w * 4, 256)
        raw = self._device.queue.read_texture(
            {"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
            {"offset": 0, "bytes_per_row": bytes_per_row, "rows_per_image": phys_h},
            (phys_w, phys_h, 1),
        )
        if isinstance(raw, memoryview):
            with raw:
                padded = np.frombuffer(raw, dtype=np.uint8).reshape(phys_h, bytes_per_row)
                rgba = np.array(padded[:, : phys_w * 4].reshape(phys_h, phys_w, 4), copy=True)
        else:
            padded = np.frombuffer(raw, dtype=np.uint8).reshape(phys_h, bytes_per_row)
            rgba = np.array(padded[:, : phys_w * 4].reshape(phys_h, phys_w, 4), copy=True)
        return rgba

    def render_to_png(
        self,
        state: TimelineState,
        mipmaps: MipmapLookup,
        path: Path,
        *,
        width: int | None = None,
        height: int | None = None,
        pixel_ratio: float = 1.0,
    ) -> Path:
        """Render the timeline offscreen and write a PNG file to ``path``."""
        rgba = self.render_rgba(
            state,
            mipmaps,
            width=width,
            height=height,
            pixel_ratio=pixel_ratio,
        )
        return save_rgba_png(rgba, path)

    def destroy(self) -> None:
        """Idempotently release offscreen texture, engine resources, and owned GPU device."""
        if self._disposed:
            return
        self._disposed = True
        if self._texture is not None:
            self._texture.destroy()
            self._texture = None
        self._engine.destroy()
        if self._owns_device:
            with contextlib.suppress(Exception):
                self._device.destroy()

    def __enter__(self) -> OffscreenTimelineRenderer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.destroy()


# ---------------------------------------------------------------------------
# 3. Embedded Native PySide6 Widget (`WaveformTimelineWidget(QRenderWidget)`)
# ---------------------------------------------------------------------------


class WaveformTimelineWidget(QRenderWidget):  # type: ignore[misc]
    """Native PySide6 ``QRenderWidget`` rendering the WebGPU RGB mashup timeline.

    Embeds directly into Step 3's ``QSplitter`` / ``QMainWindow`` layouts with:
    - ``update_mode="ondemand"`` so idle CPU/GPU cost is zero and 60+ FPS playhead
      updates never starve the Qt event loop.
    - Full mouse/wheel/keyboard interaction forwarding (cursor-anchored zoom, pan,
      phrase-snapped clip drag + Alt fine groove nudge, Shift+drag beatgrid slip,
      warp anchor pin/drag/delete, track lane expand/collapse/overlay toggle,
      ruler playhead scrub, Ctrl+Z/Y undo/redo, Escape drag cancel).
    - Typed Qt signals for Step 3 transport, real-time mixer, and manifest syncing.
    """

    manifest_changed = QtCore.Signal(object)
    clip_moved = QtCore.Signal(str, int)
    clip_selected = QtCore.Signal(object)
    isolator_changed = QtCore.Signal(str, object)
    beatgrid_slipped = QtCore.Signal(str, int)
    warp_anchors_changed = QtCore.Signal(str, object)
    lane_mode_changed = QtCore.Signal(str, str)
    playhead_scrubbed = QtCore.Signal(int)
    viewport_changed = QtCore.Signal(float, float)
    snap_guide_changed = QtCore.Signal(object)
    undo_state_changed = QtCore.Signal(bool, bool)

    def __init__(
        self,
        state: TimelineState,
        *,
        parent: QtWidgets.QWidget | None = None,
        device: wgpu.GPUDevice | None = None,
        adapter: wgpu.GPUAdapter | None = None,
    ) -> None:
        super().__init__(parent, update_mode="ondemand")
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        self._controller = TimelineController(state)
        self._mipmaps: dict[MipmapBindingKey, MemoryMappedMipmap] = {}
        self._disposed = False

        # Pointer gesture state
        self._drag_origin_px: tuple[float, float] = (0.0, 0.0)
        self._active_drag_button: QtCore.Qt.MouseButton | None = None
        self._drag_clip_id: str | None = None
        self._drag_clip_initial_offset: int = 0
        self._drag_slip_track_id: str | None = None
        self._drag_slip_initial_offset: int = 0
        self._drag_warp_target: tuple[str, int] | None = None
        self._space_held: bool = False

        # Acquire real WebGPU device + bind to QRenderWidget's WgpuContext
        self._owns_device = device is None
        if device is None or adapter is None:
            resolved_adapter, resolved_device = create_wgpu_device()
            self._adapter = resolved_adapter if adapter is None else adapter
            self._device = resolved_device if device is None else device
        else:
            self._adapter = adapter
            self._device = device

        self._context = self.get_wgpu_context()
        self._surface_format = str(self._context.get_preferred_format(self._adapter))
        self._context.configure(device=self._device, format=self._surface_format)
        self._engine = TimelineGpuEngine(self._device, color_format=self._surface_format)

        self.request_draw(self._draw_frame)

    # -- Qt Sizing Hints for QSplitter / QMainWindow Embedding --

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(960, 420)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(320, 180)

    # -- Properties & Step 3 Integration API --

    @property
    def controller(self) -> TimelineController:
        return self._controller

    @property
    def state(self) -> TimelineState:
        return self._controller.state

    @property
    def manifest(self) -> MashupProjectManifest:
        return self._controller.manifest

    @property
    def gpu_engine(self) -> TimelineGpuEngine:
        return self._engine

    @property
    def is_disposed(self) -> bool:
        return self._disposed

    def _schedule_draw(self) -> None:
        if not self._disposed:
            self.request_draw()

    def _emit_undo_state(self) -> None:
        self.undo_state_changed.emit(
            self._controller.undo_stack.can_undo,
            self._controller.undo_stack.can_redo,
        )

    def _emit_lane_mode_diffs(self, before_modes: Mapping[str, LaneDisplayMode]) -> None:
        for track_id, new_mode in self._controller.state.lane_modes.items():
            if before_modes.get(track_id) is not new_mode:
                self.lane_mode_changed.emit(track_id, new_mode.value)

    def bind_mipmap(
        self,
        target: MipmapBindingKey,
        mipmap: MemoryMappedMipmap,
    ) -> None:
        """Bind a caller-owned mipmap to ``clip_id`` or ``(track_id, stem_kind)``."""
        self._mipmaps[target] = mipmap
        self._engine.invalidate_bucket_cache()
        self._schedule_draw()

    def bind_track_stem_mipmap(
        self,
        track_id: str,
        stem_kind: StemKind,
        mipmap: MemoryMappedMipmap,
    ) -> None:
        """Bind a caller-owned ``MemoryMappedMipmap`` to ``(track_id, stem_kind)``."""
        self.bind_mipmap((track_id, stem_kind), mipmap)

    def unbind_mipmap(self, target: MipmapBindingKey) -> None:
        """Detach a mipmap binding without closing the caller-owned ``MemoryMappedMipmap``."""
        if target in self._mipmaps:
            del self._mipmaps[target]
            self._engine.invalidate_bucket_cache()
            self._schedule_draw()

    def clear_mipmaps(self) -> None:
        """Detach all mipmap bindings without closing caller-owned ``MemoryMappedMipmap``s."""
        if self._mipmaps:
            self._mipmaps.clear()
            self._engine.invalidate_bucket_cache()
            self._schedule_draw()

    def set_manifest(
        self,
        manifest: MashupProjectManifest,
        *,
        reset_undo: bool = False,
        record_undo: bool = False,
    ) -> None:
        """Synchronize the widget with a new immutable ``MashupProjectManifest``."""
        before_modes = dict(self._controller.state.lane_modes)
        self._controller.set_manifest(
            manifest,
            reset_undo=reset_undo,
            record_undo=record_undo,
        )
        self.manifest_changed.emit(self._controller.manifest)
        self._emit_lane_mode_diffs(before_modes)
        self._emit_undo_state()
        self._schedule_draw()

    def set_playhead_frame(self, frame: int) -> None:
        """Update live playhead position without re-uploading mipmap buckets or blocking Qt."""
        prev = self._controller.state.playhead_frame
        new_frame = self._controller.set_playhead_frame(frame)
        if new_frame != prev:
            self._schedule_draw()

    def set_clip_isolator(
        self,
        clip_id: str,
        isolator: IsolatorSettings,
        *,
        record_undo: bool = True,
    ) -> StemClip:
        """Apply live EQ-linked RGB shader dimming on the fast uniform path."""
        prev_manifest = self._controller.manifest
        updated = self._controller.set_clip_isolator(
            clip_id,
            isolator,
            record_undo=record_undo,
        )
        if self._controller.manifest != prev_manifest:
            self.isolator_changed.emit(clip_id, updated.isolator)
            self.manifest_changed.emit(self._controller.manifest)
            if record_undo:
                self._emit_undo_state()
            self._schedule_draw()
        return updated

    def set_clip_mix_state(
        self,
        clip_id: str,
        *,
        gain_db: float | None = None,
        muted: bool | None = None,
        solo: bool | None = None,
        record_undo: bool = True,
    ) -> StemClip:
        """Update clip gain, mute, or solo on the fast uniform path."""
        prev_manifest = self._controller.manifest
        updated = self._controller.set_clip_mix_state(
            clip_id,
            gain_db=gain_db,
            muted=muted,
            solo=solo,
            record_undo=record_undo,
        )
        if self._controller.manifest != prev_manifest:
            self.manifest_changed.emit(self._controller.manifest)
            if record_undo:
                self._emit_undo_state()
            self._schedule_draw()
        return updated

    def set_track_lane_mode(
        self,
        track_id: str,
        mode: LaneDisplayMode,
        *,
        record_undo: bool = True,
    ) -> LaneDisplayMode:
        """Set a track's display mode (``COLLAPSED``, ``EXPANDED_STACKED``, or ``OVERLAID``)."""
        prev_mode = self._controller.state.lane_modes.get(track_id, LaneDisplayMode.COLLAPSED)
        resolved = self._controller.set_track_lane_mode(
            track_id,
            mode,
            record_undo=record_undo,
        )
        if resolved is not prev_mode:
            self.lane_mode_changed.emit(track_id, resolved.value)
            if record_undo:
                self._emit_undo_state()
            self._schedule_draw()
        return resolved

    def cycle_track_lane_mode(self, track_id: str) -> LaneDisplayMode:
        """Cycle a track's lane display mode and schedule a redraw."""
        resolved = self._controller.cycle_track_lane_mode(track_id)
        self.lane_mode_changed.emit(track_id, resolved.value)
        self._emit_undo_state()
        self._schedule_draw()
        return resolved

    def set_snap_config(self, config: MagneticSnapConfig) -> None:
        self._controller.set_snap_config(config)
        self._schedule_draw()

    def begin_edit_transaction(self, description: str) -> None:
        """Start a coalesced undo transaction (e.g. Step 3 EQ knob drag)."""
        self._controller.begin_transaction(description)

    def commit_edit_transaction(self) -> bool:
        """Commit an active coalesced edit transaction."""
        committed = self._controller.commit_transaction()
        if committed:
            self._emit_undo_state()
        return committed

    def cancel_edit_transaction(self) -> bool:
        """Cancel an active coalesced edit transaction and restore prior state."""
        before_modes = dict(self._controller.state.lane_modes)
        cancelled = self._controller.cancel_transaction()
        if cancelled:
            self.manifest_changed.emit(self._controller.manifest)
            self._emit_lane_mode_diffs(before_modes)
            self._emit_undo_state()
            self._schedule_draw()
        return cancelled

    def zoom_in(self, *, anchor_x_px: float | None = None) -> TimelineViewport:
        vp = self._controller.viewport
        x = (
            (vp.timeline_left_px + 0.5 * vp.waveform_width_px)
            if anchor_x_px is None
            else anchor_x_px
        )
        updated = self._controller.zoom_at_pixel(x, 0.75)
        self.viewport_changed.emit(updated.start_frame, updated.frames_per_pixel)
        self._schedule_draw()
        return updated

    def zoom_out(self, *, anchor_x_px: float | None = None) -> TimelineViewport:
        vp = self._controller.viewport
        x = (
            (vp.timeline_left_px + 0.5 * vp.waveform_width_px)
            if anchor_x_px is None
            else anchor_x_px
        )
        updated = self._controller.zoom_at_pixel(x, 1.0 / 0.75)
        self.viewport_changed.emit(updated.start_frame, updated.frames_per_pixel)
        self._schedule_draw()
        return updated

    def zoom_to_fit(self) -> TimelineViewport:
        updated = self._controller.zoom_to_fit()
        self.viewport_changed.emit(updated.start_frame, updated.frames_per_pixel)
        self._schedule_draw()
        return updated

    def undo(self) -> bool:
        before_modes = dict(self._controller.state.lane_modes)
        if not self._controller.undo():
            return False
        self.manifest_changed.emit(self._controller.manifest)
        self._emit_lane_mode_diffs(before_modes)
        self.snap_guide_changed.emit(None)
        self._emit_undo_state()
        self._schedule_draw()
        return True

    def redo(self) -> bool:
        before_modes = dict(self._controller.state.lane_modes)
        if not self._controller.redo():
            return False
        self.manifest_changed.emit(self._controller.manifest)
        self._emit_lane_mode_diffs(before_modes)
        self.snap_guide_changed.emit(None)
        self._emit_undo_state()
        self._schedule_draw()
        return True

    def render_offscreen_rgba(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        pixel_ratio: float = 1.0,
    ) -> NDArray[np.uint8]:
        """Render the widget's exact live state offscreen via ``OffscreenTimelineRenderer``."""
        log_w, log_h = self.get_logical_size()
        w = int(width) if width is not None else max(1, round(log_w))
        h = int(height) if height is not None else max(1, round(log_h))
        with OffscreenTimelineRenderer(device=self._device, width=w, height=h) as offscreen:
            return offscreen.render_rgba(
                self._controller.state,
                self._mipmaps,
                width=w,
                height=h,
                pixel_ratio=pixel_ratio,
            )

    # -- WebGPU Draw Callback & Lifecycle --

    def _draw_frame(self) -> None:
        if self._disposed:
            return
        phys_w, phys_h = self.get_physical_size()
        if phys_w <= 0 or phys_h <= 0:
            return
        log_w, log_h = self.get_logical_size()
        if log_w <= 0.0 or log_h <= 0.0:
            return
        dpr = max(0.5, float(self.get_pixel_ratio()))
        tex = self._context.get_current_texture()
        self._engine.render_to_texture_view(
            tex.create_view(),
            self._controller.state,
            self._mipmaps,
            logical_width=log_w,
            logical_height=log_h,
            pixel_ratio=dpr,
        )

    def dispose(self) -> None:
        """Idempotently release GPU resources; never closes caller-owned mipmaps."""
        if self._disposed:
            return
        self._disposed = True
        self._mipmaps.clear()
        self._engine.destroy()
        with contextlib.suppress(Exception):
            self._context.unconfigure()
        if self._owns_device:
            with contextlib.suppress(Exception):
                self._device.destroy()

    # -- Qt Event Overrides (Mouse, Wheel, Keyboard, Resize, Close) --

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._disposed:
            return
        log_w, log_h = self.get_logical_size()
        if log_w > 0.0 and log_h > 0.0:
            self._controller.set_viewport_size(log_w, log_h)
            self.request_draw()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.dispose()
        super().closeEvent(event)

    def _event_pos(self, event: QtGui.QMouseEvent) -> tuple[float, float]:
        pos = event.position()
        return (float(pos.x()), float(pos.y()))

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self._disposed:
            return
        pos = event.position()
        x_px = float(pos.x())
        delta = event.angleDelta()
        dy = float(delta.y())
        dx = float(delta.x())
        mods = event.modifiers()

        if mods & QtCore.Qt.KeyboardModifier.ShiftModifier:
            pan_px = dy if abs(dy) >= abs(dx) else dx
            vp = self._controller.pan_by_pixels(pan_px * 0.5)
            self.viewport_changed.emit(vp.start_frame, vp.frames_per_pixel)
        elif mods & QtCore.Qt.KeyboardModifier.AltModifier:
            self._controller.scroll_y_by_pixels(-dy * 0.35)
        elif abs(dy) > 0.0:
            steps = dy / 120.0
            factor = math.pow(_WHEEL_ZOOM_BASE, steps)
            vp = self._controller.zoom_at_pixel(x_px, factor)
            self.viewport_changed.emit(vp.start_frame, vp.frames_per_pixel)
        elif abs(dx) > 0.0:
            vp = self._controller.pan_by_pixels(dx * 0.5)
            self.viewport_changed.emit(vp.start_frame, vp.frames_per_pixel)

        self.request_draw()
        event.accept()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._disposed:
            return
        self.setFocus()
        px, py = self._event_pos(event)
        btn = event.button()
        mods = event.modifiers()
        state = self._controller.state
        layout = state.compute_layout()
        vp = state.viewport

        # Middle button or Space + Left button -> pan viewport
        if btn == QtCore.Qt.MouseButton.MiddleButton or (
            btn == QtCore.Qt.MouseButton.LeftButton and self._space_held
        ):
            state.interaction_mode = TimelineInteractionMode.PANNING
            self._active_drag_button = btn
            self._drag_origin_px = (px, py)
            event.accept()
            return

        # Right-click on a WarpAnchor removes it cleanly
        if btn == QtCore.Qt.MouseButton.RightButton:
            anchor_hit = layout.hit_test_warp_anchor(px, py, vp)
            if anchor_hit is not None:
                updated = self._controller.remove_warp_anchor(
                    anchor_hit.clip_id,
                    anchor_hit.anchor_index,
                )
                self.warp_anchors_changed.emit(updated.clip_id, updated.time_map)
                self.manifest_changed.emit(self._controller.manifest)
                self._emit_undo_state()
                self.request_draw()
                event.accept()
                return
            super().mousePressEvent(event)
            return

        if btn != QtCore.Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        # 1. Track header collapse/expand/overlay toggle click
        toggle_track_id = layout.hit_test_collapse_toggle(px, py)
        if toggle_track_id is not None:
            self.cycle_track_lane_mode(toggle_track_id)
            event.accept()
            return

        # 2. Ruler scrub -> playhead jump & drag scrub
        if layout.hit_test_ruler(px, py):
            frame = max(0, round(vp.x_to_frame(px)))
            self._controller.set_playhead_frame(frame)
            state.interaction_mode = TimelineInteractionMode.SCRUBBING_PLAYHEAD
            self._active_drag_button = btn
            self.playhead_scrubbed.emit(frame)
            self._schedule_draw()
            event.accept()
            return

        # 3. Shift + drag on a track lane -> whole-grid beatgrid slip
        if mods & QtCore.Qt.KeyboardModifier.ShiftModifier:
            lane = layout.hit_test_lane(px, py)
            if lane is not None:
                track = state.track_by_id(lane.track_id)
                if track is not None and track.beat_grid is not None:
                    self._controller.begin_transaction(f"Slip beatgrid ({track.track_id})")
                    self._drag_slip_track_id = track.track_id
                    self._drag_slip_initial_offset = track.beat_grid.slip_offset_frames
                    self._drag_origin_px = (px, py)
                    self._active_drag_button = btn
                    state.interaction_mode = TimelineInteractionMode.SLIPPING_BEATGRID
                    event.accept()
                    return

        # 4. Hit existing WarpAnchor -> drag elastically
        anchor_hit = layout.hit_test_warp_anchor(px, py, vp)
        if anchor_hit is not None:
            self._controller.set_selected_clip(anchor_hit.clip_id)
            self._controller.set_selected_warp_anchor((anchor_hit.clip_id, anchor_hit.anchor_index))
            self._controller.begin_transaction(f"Move warp anchor ({anchor_hit.clip_id})")
            self._drag_warp_target = (anchor_hit.clip_id, anchor_hit.anchor_index)
            self._drag_origin_px = (px, py)
            self._active_drag_button = btn
            state.interaction_mode = TimelineInteractionMode.DRAGGING_WARP_ANCHOR
            self.clip_selected.emit(anchor_hit.clip_id)
            self._schedule_draw()
            event.accept()
            return

        # 5. Ctrl + Left-click on a clip -> pin a new WarpAnchor
        hit_clip = layout.hit_test_clip(px, py, vp)
        if hit_clip is not None and (mods & QtCore.Qt.KeyboardModifier.ControlModifier):
            self._pin_anchor_at_x(hit_clip, px)
            event.accept()
            return

        # 6. Left-drag on a clip -> phrase-snapped clip move (Alt bypasses for fine nudge)
        if hit_clip is not None:
            self._controller.set_selected_clip(hit_clip.clip_id)
            self._controller.set_selected_warp_anchor(None)
            self._controller.begin_transaction(f"Move clip ({hit_clip.clip_id})")
            self._drag_clip_id = hit_clip.clip_id
            self._drag_clip_initial_offset = hit_clip.timeline_offset_frames
            self._drag_origin_px = (px, py)
            self._active_drag_button = btn
            state.interaction_mode = TimelineInteractionMode.DRAGGING_CLIP
            self.clip_selected.emit(hit_clip.clip_id)
            self._schedule_draw()
            event.accept()
            return

        # Click empty lane space clears selection
        self._controller.set_selected_clip(None)
        self._controller.set_selected_warp_anchor(None)
        self.clip_selected.emit(None)
        self.request_draw()
        event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._disposed:
            return
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            px, py = self._event_pos(event)
            state = self._controller.state
            layout = state.compute_layout()
            hit_clip = layout.hit_test_clip(px, py, state.viewport)
            if hit_clip is not None:
                self._pin_anchor_at_x(hit_clip, px)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def _pin_anchor_at_x(self, clip: StemClip, x_px: float) -> None:
        vp = self._controller.viewport
        tl_frame = vp.x_to_frame(x_px)
        tmap = ClipTimeMap.from_clip(clip)
        clip_src = round(tmap.timeline_to_source_frame(tl_frame, clip_relative=True))
        clip_src = max(0, min(tmap.clip_source_length, clip_src))
        try:
            updated = self._controller.pin_warp_anchor(clip.clip_id, clip_src)
        except ContractValidationError:
            return
        self.warp_anchors_changed.emit(updated.clip_id, updated.time_map)
        self.manifest_changed.emit(self._controller.manifest)
        self._emit_undo_state()
        self.request_draw()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._disposed:
            return
        px, py = self._event_pos(event)
        state = self._controller.state
        vp = state.viewport
        mode = state.interaction_mode

        if mode is TimelineInteractionMode.PANNING:
            dx = px - self._drag_origin_px[0]
            self._drag_origin_px = (px, py)
            prev_vp = self._controller.viewport
            new_vp = self._controller.pan_by_pixels(dx)
            if new_vp != prev_vp:
                self.viewport_changed.emit(new_vp.start_frame, new_vp.frames_per_pixel)
                self._schedule_draw()
            event.accept()
            return

        if mode is TimelineInteractionMode.SCRUBBING_PLAYHEAD:
            frame = max(0, round(vp.x_to_frame(px)))
            if frame != state.playhead_frame:
                self._controller.set_playhead_frame(frame)
                self.playhead_scrubbed.emit(frame)
                self._schedule_draw()
            event.accept()
            return

        if mode is TimelineInteractionMode.DRAGGING_CLIP and self._drag_clip_id is not None:
            dx_px = px - self._drag_origin_px[0]
            raw_offset = max(0, round(self._drag_clip_initial_offset + dx_px * vp.frames_per_pixel))
            fine_nudge = bool(event.modifiers() & QtCore.Qt.KeyboardModifier.AltModifier)
            prev_clip = state.clip_by_id(self._drag_clip_id)
            prev_offset = prev_clip.timeline_offset_frames if prev_clip is not None else -1
            prev_manifest = self._controller.manifest
            prev_guide: ActiveSnapGuide | None = state.active_snap_guide
            updated, guide = self._controller.move_clip(
                self._drag_clip_id,
                raw_offset,
                fine_nudge=fine_nudge,
                record_undo=False,
            )
            changed = False
            if updated.timeline_offset_frames != prev_offset:
                self.clip_moved.emit(updated.clip_id, updated.timeline_offset_frames)
                changed = True
            if guide != prev_guide:
                self.snap_guide_changed.emit(guide)
                changed = True
            if self._controller.manifest != prev_manifest:
                self.manifest_changed.emit(self._controller.manifest)
                changed = True
            if changed:
                self._schedule_draw()
            event.accept()
            return

        if (
            mode is TimelineInteractionMode.SLIPPING_BEATGRID
            and self._drag_slip_track_id is not None
        ):
            dx_px = px - self._drag_origin_px[0]
            new_slip = round(self._drag_slip_initial_offset + dx_px * vp.frames_per_pixel)
            prev_track = state.track_by_id(self._drag_slip_track_id)
            prev_slip = (
                prev_track.beat_grid.slip_offset_frames
                if prev_track is not None and prev_track.beat_grid is not None
                else None
            )
            prev_manifest = self._controller.manifest
            grid = self._controller.set_beatgrid_slip(
                self._drag_slip_track_id,
                new_slip,
                record_undo=False,
            )
            if grid.slip_offset_frames != prev_slip:
                self.beatgrid_slipped.emit(self._drag_slip_track_id, grid.slip_offset_frames)
            if self._controller.manifest != prev_manifest:
                self.manifest_changed.emit(self._controller.manifest)
                self._schedule_draw()
            event.accept()
            return

        if (
            mode is TimelineInteractionMode.DRAGGING_WARP_ANCHOR
            and self._drag_warp_target is not None
        ):
            clip_id, anchor_idx = self._drag_warp_target
            clip = state.clip_by_id(clip_id)
            if clip is not None:
                prev_time_map = clip.time_map
                prev_manifest = self._controller.manifest
                tl_frame = vp.x_to_frame(px)
                new_target = round(tl_frame - float(clip.timeline_offset_frames))
                updated = self._controller.move_warp_anchor(
                    clip_id,
                    anchor_idx,
                    new_target,
                    clamp_to_neighbors=True,
                    record_undo=False,
                )
                if updated.time_map != prev_time_map:
                    self.warp_anchors_changed.emit(updated.clip_id, updated.time_map)
                if self._controller.manifest != prev_manifest:
                    self.manifest_changed.emit(self._controller.manifest)
                    self._schedule_draw()
            event.accept()
            return

        # Idle hover feedback on WarpAnchor pins
        layout = state.compute_layout()
        anchor_hit = layout.hit_test_warp_anchor(px, py, vp)
        new_hover = (
            (anchor_hit.clip_id, anchor_hit.anchor_index) if anchor_hit is not None else None
        )
        if new_hover != state.hovered_warp_anchor:
            self._controller.set_hovered_warp_anchor(new_hover)
            self._schedule_draw()
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._disposed:
            return
        if self._active_drag_button is None or event.button() != self._active_drag_button:
            super().mouseReleaseEvent(event)
            return

        state = self._controller.state
        mode = state.interaction_mode

        if mode in (
            TimelineInteractionMode.DRAGGING_CLIP,
            TimelineInteractionMode.SLIPPING_BEATGRID,
            TimelineInteractionMode.DRAGGING_WARP_ANCHOR,
        ):
            if self._controller.commit_transaction():
                self._emit_undo_state()
            if state.active_snap_guide is not None:
                self._controller.set_active_snap_guide(None)
                self.snap_guide_changed.emit(None)
            self._schedule_draw()

        state.interaction_mode = TimelineInteractionMode.IDLE
        self._active_drag_button = None
        self._drag_clip_id = None
        self._drag_slip_track_id = None
        self._drag_warp_target = None
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if self._disposed:
            return
        key = event.key()
        mods = event.modifiers()

        if key == QtCore.Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            event.accept()
            return

        if key == QtCore.Qt.Key.Key_Escape and self._controller.undo_stack.in_transaction:
            self.cancel_edit_transaction()
            self._controller.state.interaction_mode = TimelineInteractionMode.IDLE
            self._active_drag_button = None
            self._drag_clip_id = None
            self._drag_slip_track_id = None
            self._drag_warp_target = None
            self.snap_guide_changed.emit(None)
            event.accept()
            return

        if mods & QtCore.Qt.KeyboardModifier.ControlModifier:
            if key == QtCore.Qt.Key.Key_Z:
                if mods & QtCore.Qt.KeyboardModifier.ShiftModifier:
                    self.redo()
                else:
                    self.undo()
                event.accept()
                return
            if key == QtCore.Qt.Key.Key_Y:
                self.redo()
                event.accept()
                return

        if key in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
            sel_anchor = self._controller.state.selected_warp_anchor
            if sel_anchor is not None:
                clip_id, idx = sel_anchor
                try:
                    updated = self._controller.remove_warp_anchor(clip_id, idx)
                except ContractValidationError:
                    return
                self.warp_anchors_changed.emit(updated.clip_id, updated.time_map)
                self.manifest_changed.emit(self._controller.manifest)
                self._emit_undo_state()
                self.request_draw()
                event.accept()
                return

        if key in (QtCore.Qt.Key.Key_Plus, QtCore.Qt.Key.Key_Equal):
            self.zoom_in()
            event.accept()
            return
        if key == QtCore.Qt.Key.Key_Minus:
            self.zoom_out()
            event.accept()
            return

        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            event.accept()
            return
        super().keyReleaseEvent(event)


__all__ = [
    "MIPMAP_SUMMARY_CHANNELS",
    "MipmapBindingKey",
    "MipmapLookup",
    "OffscreenTimelineRenderer",
    "TimelineGpuEngine",
    "WaveformTimelineWidget",
    "create_wgpu_device",
    "resolve_clip_mipmap",
    "save_rgba_png",
]
