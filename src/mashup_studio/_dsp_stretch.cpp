// Compiled C++17 nanobind extension wrapping header-only Signalsmith Stretch (MIT).
// Licensing Track B: permissive MIT + BSD-3 (nanobind) stack.

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "signalsmith-stretch/signalsmith-stretch.h"

namespace nb = nanobind;

namespace mashup_dsp {

namespace {

using AudioInputArray = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;
using AudioOutputArray = nb::ndarray<nb::numpy, float>;

struct AudioLayout {
    const float* data;
    std::int64_t frames;
    int channels;
    bool is_1d;
};

AudioLayout inspect_audio_input(const AudioInputArray& audio) {
    const size_t ndim = audio.ndim();
    if (ndim == 1) {
        const auto frames = static_cast<std::int64_t>(audio.shape(0));
        return AudioLayout{audio.data(), frames, 1, true};
    }
    if (ndim == 2) {
        const auto frames = static_cast<std::int64_t>(audio.shape(0));
        const size_t ch = audio.shape(1);
        if (ch < 1 || ch > 1024) {
            throw std::invalid_argument(
                "audio channel count must be between 1 and 1024, got " + std::to_string(ch) + "."
            );
        }
        return AudioLayout{audio.data(), frames, static_cast<int>(ch), false};
    }
    throw std::invalid_argument(
        "audio must be a 1D (frames,) or 2D (frames, channels) float32 array, got "
        + std::to_string(ndim) + "D."
    );
}

void validate_finite_audio(const float* data, std::int64_t frames, int channels) {
    const std::int64_t total = frames * static_cast<std::int64_t>(channels);
    for (std::int64_t i = 0; i < total; ++i) {
        if (!std::isfinite(data[i])) {
            throw std::invalid_argument("audio contains NaN or Inf samples.");
        }
    }
}

constexpr double kMaxAbsSemitones = 96.0;
constexpr double kMinFactor = 1.0 / 256.0;
constexpr double kMaxFactor = 256.0;
constexpr int kMaxBlockSamples = 1 << 20;
// Largest IEEE-754 float32 strictly below 2^31 (INT32_MAX + 1), preventing UB on float->int cast.
constexpr float kMaxInt32Float = 2147483520.0f;
// Largest IEEE-754 float64 strictly below 2^63 (INT64_MAX + 1), preventing llround overflow.
constexpr double kMaxInt64Double = 9223372036854774784.0;

size_t compute_output_element_count(std::int64_t frames, int channels) {
    if (frames < 0) {
        throw std::invalid_argument("Requested output frames must be >= 0.");
    }
    const size_t max_frames =
        std::numeric_limits<size_t>::max() / (static_cast<size_t>(channels) * sizeof(float));
    if (static_cast<std::uint64_t>(frames) > max_frames) {
        throw std::invalid_argument("Requested output buffer size overflows addressable memory.");
    }
    return static_cast<size_t>(frames) * static_cast<size_t>(channels);
}

void require_finite_double(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite.");
    }
}

void require_valid_semitones(double value, const char* name) {
    require_finite_double(value, name);
    if (value < -kMaxAbsSemitones || value > kMaxAbsSemitones) {
        throw std::invalid_argument(
            std::string(name) + " must be in [-96, 96], got " + std::to_string(value) + "."
        );
    }
}

void require_valid_factor(double value, const char* name) {
    require_finite_double(value, name);
    if (value < kMinFactor || value > kMaxFactor) {
        throw std::invalid_argument(
            std::string(name) + " must be in [1/256, 256], got " + std::to_string(value) + "."
        );
    }
}

float clamp_norm_formant_base(double norm_base, int block_samples) noexcept {
    if (norm_base <= 0.0) {
        return 0.0f;
    }
    // Signalsmith's updateFormants computes freqEstimate = f * fftSamples - 0.5 and
    // decay = 1 - 1/(0.5 * freqEstimate + 1), which becomes <= 0 (producing NaN) when
    // f <= 0.5 / fftSamples. Clamping positive bases to >= 1.5 / blockSamples ensures
    // freqEstimate >= 1.0 (since fftSamples >= blockSamples) and finite positive decay.
    const double min_norm_base = 1.5 / static_cast<double>(std::max(1, block_samples));
    return static_cast<float>(std::min(0.5, std::max(norm_base, min_norm_base)));
}

void require_valid_sample_rate(double sample_rate_hz) {
    require_finite_double(sample_rate_hz, "sample_rate_hz");
    if (sample_rate_hz < 1000.0 || sample_rate_hz > 384000.0) {
        throw std::invalid_argument(
            "sample_rate_hz must be in [1000, 384000], got " + std::to_string(sample_rate_hz) + "."
        );
    }
}

AudioOutputArray wrap_output_buffer(
    std::unique_ptr<float[]> buffer,
    std::int64_t frames,
    int channels,
    bool is_1d
) {
    float* raw = buffer.release();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<float*>(p); });
    if (is_1d) {
        const size_t shape[1] = {static_cast<size_t>(frames)};
        return AudioOutputArray(raw, 1, shape, owner);
    }
    const size_t shape[2] = {static_cast<size_t>(frames), static_cast<size_t>(channels)};
    return AudioOutputArray(raw, 2, shape, owner);
}

// Zero-copy, zero-padded view over an interleaved float32 audio buffer.
struct PaddedInterleavedInput {
    const float* data;
    std::int64_t total_frames;
    int channels;
    std::int64_t origin;

    struct Channel {
        const float* data;
        std::int64_t total_frames;
        int channels;
        int channel;
        std::int64_t origin;

        float operator[](std::int64_t index) const noexcept {
            const std::int64_t frame = origin + index;
            if (frame < 0 || frame >= total_frames) {
                return 0.0f;
            }
            return data[frame * static_cast<std::int64_t>(channels) + channel];
        }
    };

    Channel operator[](int channel) const noexcept {
        return Channel{data, total_frames, channels, channel, origin};
    }
};

// Zero-copy view for writing directly into an interleaved float32 output buffer.
struct InterleavedOutput {
    float* data;
    int channels;
    std::int64_t origin;

    struct Channel {
        float* data;
        int channels;
        int channel;
        std::int64_t origin;

        float& operator[](std::int64_t index) const noexcept {
            return data[(origin + index) * static_cast<std::int64_t>(channels) + channel];
        }
    };

    Channel operator[](int channel) const noexcept {
        return Channel{data, channels, channel, origin};
    }
};

struct WarpPoint {
    std::int64_t source_frame;
    std::int64_t target_frame;
};

struct ResolvedTimeMap {
    std::vector<WarpPoint> points;  // Strictly increasing; points[0].target_frame == 0
    std::int64_t leading_silence_frames = 0;
    std::int64_t total_output_frames = 0;
    std::int64_t stretched_output_frames = 0;
    std::int64_t source_origin = 0;

    // Evaluate continuous source frame index for a target frame offset t >= 0
    // (relative to leading_silence_frames), using IEEE-754 double precision.
    double source_at_target(double t) const noexcept {
        const size_t n = points.size();
        if (n < 2) {
            return static_cast<double>(source_origin) + t;
        }
        if (t > static_cast<double>(points.back().target_frame)) {
            const WarpPoint& a = points[n - 2];
            const WarpPoint& b = points[n - 1];
            const double ds = static_cast<double>(b.source_frame - a.source_frame);
            const double dt = static_cast<double>(b.target_frame - a.target_frame);
            const double rate = std::min(ds / dt, 64.0);
            return static_cast<double>(b.source_frame)
                + (t - static_cast<double>(b.target_frame)) * rate;
        }
        size_t seg = 0;
        if (t <= static_cast<double>(points.front().target_frame)) {
            seg = 0;
        } else if (t >= static_cast<double>(points.back().target_frame)) {
            seg = n - 2;
        } else {
            auto it = std::upper_bound(
                points.begin(),
                points.end(),
                t,
                [](double val, const WarpPoint& p) {
                    return val < static_cast<double>(p.target_frame);
                }
            );
            seg = static_cast<size_t>(std::distance(points.begin(), it)) - 1;
            if (seg >= n - 1) {
                seg = n - 2;
            }
        }
        const WarpPoint& a = points[seg];
        const WarpPoint& b = points[seg + 1];
        const double ds = static_cast<double>(b.source_frame - a.source_frame);
        const double dt = static_cast<double>(b.target_frame - a.target_frame);
        return static_cast<double>(a.source_frame)
            + (t - static_cast<double>(a.target_frame)) * (ds / dt);
    }
};

ResolvedTimeMap resolve_time_map(
    std::int64_t in_frames,
    std::optional<std::int64_t> output_frames_opt,
    const std::optional<std::vector<std::pair<std::int64_t, std::int64_t>>>& raw_map_opt
) {
    if (output_frames_opt.has_value() && *output_frames_opt < 0) {
        throw std::invalid_argument(
            "output_frames must be >= 0, got " + std::to_string(*output_frames_opt) + "."
        );
    }

    ResolvedTimeMap resolved;
    const bool has_map = raw_map_opt.has_value() && !raw_map_opt->empty();

    if (!has_map) {
        const std::int64_t out_frames = output_frames_opt.value_or(in_frames);
        resolved.total_output_frames = out_frames;
        if (in_frames == 0 || out_frames == 0) {
            resolved.leading_silence_frames = out_frames;
            resolved.stretched_output_frames = 0;
            return resolved;
        }
        resolved.leading_silence_frames = 0;
        resolved.stretched_output_frames = out_frames;
        resolved.source_origin = 0;
        resolved.points = {WarpPoint{0, 0}, WarpPoint{in_frames, out_frames}};
        return resolved;
    }

    const auto& raw_map = *raw_map_opt;
    std::vector<WarpPoint> anchors;
    anchors.reserve(raw_map.size() + 2);

    std::int64_t prev_s = -1;
    std::int64_t prev_t = -1;
    for (size_t i = 0; i < raw_map.size(); ++i) {
        const std::int64_t s = raw_map[i].first;
        const std::int64_t t = raw_map[i].second;
        if (s < 0 || t < 0) {
            throw std::invalid_argument(
                "time_map[" + std::to_string(i) + "] frames must be >= 0."
            );
        }
        if (s > in_frames) {
            throw std::invalid_argument(
                "time_map[" + std::to_string(i) + "].source_frame (" + std::to_string(s)
                + ") exceeds input frames (" + std::to_string(in_frames) + ")."
            );
        }
        if (s <= prev_s) {
            throw std::invalid_argument(
                "time_map[" + std::to_string(i) + "].source_frame must be strictly increasing."
            );
        }
        if (t <= prev_t) {
            throw std::invalid_argument(
                "time_map[" + std::to_string(i) + "].target_frame must be strictly increasing."
            );
        }
        anchors.push_back(WarpPoint{s, t});
        prev_s = s;
        prev_t = t;
    }

    // If first anchor is strictly inside both source and target, anchor origin at (0, 0).
    if (anchors.front().source_frame > 0 && anchors.front().target_frame > 0) {
        anchors.insert(anchors.begin(), WarpPoint{0, 0});
    }

    // Extract leading silence if source_frame == 0 maps to target_frame > 0.
    const std::int64_t leading_silence =
        (anchors.front().source_frame == 0) ? anchors.front().target_frame : 0;

    // Extend linearly to end of input buffer if final anchor stops short of in_frames.
    if (anchors.back().source_frame < in_frames) {
        double tail_rate = 1.0;
        if (anchors.size() >= 2) {
            const WarpPoint& a = anchors[anchors.size() - 2];
            const WarpPoint& b = anchors[anchors.size() - 1];
            tail_rate = static_cast<double>(b.source_frame - a.source_frame)
                / static_cast<double>(b.target_frame - a.target_frame);
        }
        const std::int64_t rem_src = in_frames - anchors.back().source_frame;
        const double rem_tgt_d = static_cast<double>(rem_src) / tail_rate;
        if (!std::isfinite(rem_tgt_d) || rem_tgt_d > kMaxInt64Double) {
            throw std::invalid_argument(
                "Extrapolated time_map tail target_frame overflows int64."
            );
        }
        const std::int64_t rem_tgt =
            std::max<std::int64_t>(1, static_cast<std::int64_t>(std::llround(rem_tgt_d)));
        if (rem_tgt > std::numeric_limits<std::int64_t>::max() - anchors.back().target_frame) {
            throw std::invalid_argument(
                "Extrapolated time_map end target_frame overflows int64."
            );
        }
        anchors.push_back(WarpPoint{in_frames, anchors.back().target_frame + rem_tgt});
    }

    const std::int64_t inferred_total_out = anchors.back().target_frame;
    if (output_frames_opt.has_value() && *output_frames_opt != inferred_total_out) {
        throw std::invalid_argument(
            "output_frames (" + std::to_string(*output_frames_opt)
            + ") conflicts with time_map end target_frame (" + std::to_string(inferred_total_out)
            + ")."
        );
    }

    resolved.leading_silence_frames = leading_silence;
    resolved.total_output_frames = inferred_total_out;
    resolved.stretched_output_frames = inferred_total_out - leading_silence;
    resolved.source_origin = anchors.front().source_frame;

    if (resolved.stretched_output_frames > 0 && anchors.size() < 2) {
        throw std::invalid_argument(
            "time_map must define a positive span between at least two anchors."
        );
    }

    resolved.points.reserve(anchors.size());
    for (const WarpPoint& p : anchors) {
        resolved.points.push_back(WarpPoint{p.source_frame, p.target_frame - leading_silence});
    }

    return resolved;
}

// Fold a signed int64 seed into [0, 2^31 - 2] identically on LP64 (Linux/macOS) and
// LLP64 (Windows) so SignalsmithStretch's `long`-seeded PRNG produces bit-identical
// sequences across all platforms even when |seed| > INT32_MAX.
inline long normalize_stretch_seed(std::int64_t seed) noexcept {
    constexpr std::uint64_t kMinStdMod = 2147483647ULL;
    const std::uint64_t bits = static_cast<std::uint64_t>(seed);
    return static_cast<long>(bits % kMinStdMod);
}

void run_stretch_offline_nogil(
    const float* in_ptr,
    std::int64_t in_frames,
    int channels,
    double sample_rate_hz,
    const ResolvedTimeMap& tmap,
    float* out_ptr,
    double semitones,
    double tonality_limit_hz,
    bool formant_preserve,
    double formant_semitones,
    double formant_base_hz,
    bool cheap_mode,
    bool split_computation,
    std::int64_t seed
) {
    validate_finite_audio(in_ptr, in_frames, channels);

    if (tmap.stretched_output_frames <= 0) {
        return;
    }

    signalsmith::stretch::SignalsmithStretch<float> stretch(normalize_stretch_seed(seed));
    if (cheap_mode) {
        stretch.presetCheaper(channels, static_cast<float>(sample_rate_hz), split_computation);
    } else {
        stretch.presetDefault(channels, static_cast<float>(sample_rate_hz), split_computation);
    }

    const float norm_tonality = (tonality_limit_hz > 0.0)
        ? static_cast<float>(tonality_limit_hz / sample_rate_hz)
        : 0.0f;
    stretch.setTransposeSemitones(static_cast<float>(semitones), norm_tonality);

    stretch.setFormantSemitones(static_cast<float>(formant_semitones), formant_preserve);
    const float norm_formant_base = (formant_base_hz > 0.0)
        ? clamp_norm_formant_base(formant_base_hz / sample_rate_hz, stretch.blockSamples())
        : 0.0f;
    stretch.setFormantBase(norm_formant_base);

    const int input_latency = stretch.inputLatency();
    const int output_latency = stretch.outputLatency();
    const int interval = std::max(1, stretch.intervalSamples());

    // Initial playback rate over [0, output_latency] for sample-zero outputSeek alignment
    const double s0 = tmap.source_at_target(0.0);
    const double s_lat = tmap.source_at_target(static_cast<double>(output_latency));
    double init_rate = (output_latency > 0)
        ? (s_lat - s0) / static_cast<double>(output_latency)
        : 1.0;
    if (!(init_rate > 0.0) || !std::isfinite(init_rate)) {
        init_rate = 1.0;
    }
    const double clamped_init_rate = std::min(init_rate, 64.0);
    const int seek_length = stretch.outputSeekLength(static_cast<float>(clamped_init_rate));

    const std::int64_t source_origin = tmap.source_origin;
    PaddedInterleavedInput seek_view{in_ptr, in_frames, channels, source_origin};
    stretch.outputSeek(seek_view, seek_length);

    std::int64_t in_cursor = static_cast<std::int64_t>(seek_length);
    std::int64_t out_cursor = 0;

    // Align the first chunk to Signalsmith's internal STFT hop boundary (important for
    // presetCheaper where outputLatency % interval != 0) so every subsequent interval-sized
    // chunk triggers its spectral hop at outputIndex == 0 with exact double time-map framing.
    // Process all frames to stretched_output_frames using zero-padded lookahead so non-interval
    // clip lengths never drop their final synthesis hop or distort the tail window product.
    const std::int64_t chunk_out_size = static_cast<std::int64_t>(interval);
    const std::int64_t lat_rem = static_cast<std::int64_t>(output_latency % interval);
    std::int64_t next_chunk_size = (lat_rem == 0) ? chunk_out_size : (chunk_out_size - lat_rem);

    while (out_cursor < tmap.stretched_output_frames) {
        const std::int64_t block_out = std::min(
            next_chunk_size, tmap.stretched_output_frames - out_cursor
        );
        next_chunk_size = chunk_out_size;
        const std::int64_t out_next = out_cursor + block_out;

        // Analytical source index at internal synthesis time (out_next + output_latency)
        const double target_src_rel =
            tmap.source_at_target(static_cast<double>(out_next + output_latency))
            - static_cast<double>(source_origin);
        if (!std::isfinite(target_src_rel)
            || target_src_rel < -kMaxInt64Double
            || target_src_rel > kMaxInt64Double) {
            throw std::invalid_argument(
                "Time map source position overflows int64."
            );
        }
        const std::int64_t rounded_src_rel =
            static_cast<std::int64_t>(std::llround(target_src_rel));
        if (rounded_src_rel
            > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(input_latency)) {
            throw std::invalid_argument(
                "Time map source position overflows int64."
            );
        }
        const std::int64_t in_target =
            rounded_src_rel + static_cast<std::int64_t>(input_latency);

        const std::int64_t block_in_i64 = std::max<std::int64_t>(0, in_target - in_cursor);
        if (block_in_i64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument(
                "Time map segment rate exceeds maximum supported integer block size."
            );
        }
        const int block_in = static_cast<int>(block_in_i64);

        PaddedInterleavedInput block_in_view{
            in_ptr, in_frames, channels, source_origin + in_cursor
        };
        InterleavedOutput block_out_view{
            out_ptr, channels, tmap.leading_silence_frames + out_cursor
        };

        stretch.process(block_in_view, block_in, block_out_view, static_cast<int>(block_out));

        in_cursor += block_in_i64;
        out_cursor = out_next;
    }
}

AudioOutputArray stretch_offline_py(
    const AudioInputArray& audio,
    double sample_rate_hz,
    std::optional<std::int64_t> output_frames,
    std::optional<std::vector<std::pair<std::int64_t, std::int64_t>>> time_map,
    double semitones,
    double tonality_limit_hz,
    bool formant_preserve,
    double formant_semitones,
    double formant_base_hz,
    bool cheap_mode,
    bool split_computation,
    std::int64_t seed
) {
    require_valid_sample_rate(sample_rate_hz);
    require_valid_semitones(semitones, "semitones");
    require_finite_double(tonality_limit_hz, "tonality_limit_hz");
    require_valid_semitones(formant_semitones, "formant_semitones");
    require_finite_double(formant_base_hz, "formant_base_hz");

    const double nyquist = sample_rate_hz * 0.5;
    if (tonality_limit_hz < 0.0 || tonality_limit_hz > nyquist) {
        throw std::invalid_argument(
            "tonality_limit_hz must be in [0, Nyquist (" + std::to_string(nyquist) + ")], got "
            + std::to_string(tonality_limit_hz) + "."
        );
    }
    if (formant_base_hz < 0.0 || formant_base_hz > nyquist) {
        throw std::invalid_argument(
            "formant_base_hz must be in [0, Nyquist (" + std::to_string(nyquist) + ")], got "
            + std::to_string(formant_base_hz) + "."
        );
    }

    const AudioLayout layout = inspect_audio_input(audio);
    const ResolvedTimeMap tmap = resolve_time_map(layout.frames, output_frames, time_map);

    const std::int64_t total_out_frames = tmap.total_output_frames;
    const size_t total_elements =
        compute_output_element_count(total_out_frames, layout.channels);
    auto out_buf = std::make_unique<float[]>(total_elements);  // zero-initialized

    if (layout.frames > 0 && tmap.stretched_output_frames > 0) {
        nb::gil_scoped_release release;
        run_stretch_offline_nogil(
            layout.data,
            layout.frames,
            layout.channels,
            sample_rate_hz,
            tmap,
            out_buf.get(),
            semitones,
            tonality_limit_hz,
            formant_preserve,
            formant_semitones,
            formant_base_hz,
            cheap_mode,
            split_computation,
            seed
        );
    } else if (layout.frames > 0) {
        validate_finite_audio(layout.data, layout.frames, layout.channels);
    }

    return wrap_output_buffer(std::move(out_buf), total_out_frames, layout.channels, layout.is_1d);
}

// Stateful streaming wrapper exposing the full Signalsmith Stretch API for real-time
// previewing and custom block-by-block processing.
class PySignalsmithStretch {
public:
    explicit PySignalsmithStretch(std::optional<std::int64_t> seed = std::nullopt)
        : stretch_(seed.has_value()
                       ? signalsmith::stretch::SignalsmithStretch<float>(
                             normalize_stretch_seed(*seed)
                         )
                       : signalsmith::stretch::SignalsmithStretch<float>()) {}

    void preset_default(int channels, double sample_rate_hz, bool split_computation = false) {
        validate_channels(channels);
        require_valid_sample_rate(sample_rate_hz);
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        stretch_.presetDefault(channels, static_cast<float>(sample_rate_hz), split_computation);
        channels_ = channels;
        configured_ = true;
        apply_formant_base();
    }

    void preset_cheaper(int channels, double sample_rate_hz, bool split_computation = true) {
        validate_channels(channels);
        require_valid_sample_rate(sample_rate_hz);
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        stretch_.presetCheaper(channels, static_cast<float>(sample_rate_hz), split_computation);
        channels_ = channels;
        configured_ = true;
        apply_formant_base();
    }

    void configure(
        int channels,
        int block_samples,
        int interval_samples,
        bool split_computation = false
    ) {
        validate_channels(channels);
        if (block_samples < 16 || block_samples > kMaxBlockSamples) {
            throw std::invalid_argument(
                "block_samples must be in [16, " + std::to_string(kMaxBlockSamples) + "]."
            );
        }
        if (interval_samples < 1 || interval_samples > block_samples) {
            throw std::invalid_argument(
                "interval_samples must be in [1, block_samples]."
            );
        }
        const std::int64_t max_latency_est = static_cast<std::int64_t>(block_samples)
            + (split_computation ? static_cast<std::int64_t>(interval_samples) : 0);
        if (max_latency_est * static_cast<std::int64_t>(channels)
            > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument(
                "channels * (block_samples + interval_samples) exceeds int32 limit."
            );
        }
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        stretch_.configure(channels, block_samples, interval_samples, split_computation);
        channels_ = channels;
        configured_ = true;
        apply_formant_base();
    }

    void reset() {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        stretch_.reset();
    }

    int channels() const {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        return channels_;
    }

    int block_samples() const {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        return stretch_.blockSamples();
    }

    int interval_samples() const {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        return stretch_.intervalSamples();
    }

    bool split_computation() const {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        return stretch_.splitComputation();
    }

    int input_latency() const {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        return stretch_.inputLatency();
    }

    int output_latency() const {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        return stretch_.outputLatency();
    }

    int seek_length() const {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        return stretch_.seekLength();
    }

    int output_seek_length(double playback_rate) const {
        require_finite_double(playback_rate, "playback_rate");
        if (playback_rate <= 0.0) {
            throw std::invalid_argument("playback_rate must be > 0.");
        }
        const float rate_f = static_cast<float>(playback_rate);
        if (!std::isfinite(rate_f)) {
            throw std::invalid_argument(
                "playback_rate causes output_seek_length to overflow int32."
            );
        }
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        const float raw_len_f = static_cast<float>(stretch_.inputLatency())
            + rate_f * static_cast<float>(stretch_.outputLatency());
        if (!std::isfinite(raw_len_f) || raw_len_f > kMaxInt32Float) {
            throw std::invalid_argument(
                "playback_rate causes output_seek_length to overflow int32."
            );
        }
        return stretch_.outputSeekLength(rate_f);
    }

    void set_transpose_factor(double multiplier, double tonality_limit = 0.0) {
        require_valid_factor(multiplier, "multiplier");
        require_finite_double(tonality_limit, "tonality_limit");
        if (tonality_limit < 0.0 || tonality_limit > 0.5) {
            throw std::invalid_argument(
                "tonality_limit (normalized by sample rate) must be in [0, 0.5]."
            );
        }
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        stretch_.setTransposeFactor(
            static_cast<float>(multiplier), static_cast<float>(tonality_limit)
        );
    }

    void set_transpose_semitones(double semitones, double tonality_limit = 0.0) {
        require_valid_semitones(semitones, "semitones");
        require_finite_double(tonality_limit, "tonality_limit");
        if (tonality_limit < 0.0 || tonality_limit > 0.5) {
            throw std::invalid_argument(
                "tonality_limit (normalized by sample rate) must be in [0, 0.5]."
            );
        }
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        stretch_.setTransposeSemitones(
            static_cast<float>(semitones), static_cast<float>(tonality_limit)
        );
    }

    void set_formant_factor(double multiplier, bool compensate_pitch = false) {
        require_valid_factor(multiplier, "multiplier");
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        stretch_.setFormantFactor(static_cast<float>(multiplier), compensate_pitch);
    }

    void set_formant_semitones(double semitones, bool compensate_pitch = false) {
        require_valid_semitones(semitones, "semitones");
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        stretch_.setFormantSemitones(static_cast<float>(semitones), compensate_pitch);
    }

    void set_formant_base(double base_freq = 0.0) {
        require_finite_double(base_freq, "base_freq");
        if (base_freq < 0.0 || base_freq > 0.5) {
            throw std::invalid_argument(
                "base_freq (normalized by sample rate) must be in [0, 0.5]."
            );
        }
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        requested_formant_base_ = base_freq;
        apply_formant_base();
    }

    void seek(const AudioInputArray& audio, double playback_rate = 1.0) {
        require_finite_double(playback_rate, "playback_rate");
        if (playback_rate <= 0.0) {
            throw std::invalid_argument("playback_rate must be > 0.");
        }
        const AudioLayout layout = inspect_audio_input(audio);
        if (layout.frames > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("seek audio length exceeds int32 limit.");
        }
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        require_matching_channels(layout.channels);
        validate_finite_audio(layout.data, layout.frames, layout.channels);
        PaddedInterleavedInput view{layout.data, layout.frames, layout.channels, 0};
        stretch_.seek(view, static_cast<int>(layout.frames), playback_rate);
    }

    void output_seek(const AudioInputArray& audio) {
        const AudioLayout layout = inspect_audio_input(audio);
        if (layout.frames > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("output_seek audio length exceeds int32 limit.");
        }
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex_);
        require_configured();
        require_matching_channels(layout.channels);
        validate_finite_audio(layout.data, layout.frames, layout.channels);
        PaddedInterleavedInput view{layout.data, layout.frames, layout.channels, 0};
        stretch_.outputSeek(view, static_cast<int>(layout.frames));
    }

    AudioOutputArray process(const AudioInputArray& audio, std::int64_t output_frames) {
        if (output_frames < 0
            || output_frames > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("output_frames must be in [0, INT32_MAX].");
        }
        const AudioLayout layout = inspect_audio_input(audio);
        if (layout.frames > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("input audio length exceeds int32 limit.");
        }
        std::unique_ptr<float[]> out_buf;
        int out_channels = 0;

        {
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(mutex_);
            require_configured();
            require_matching_channels(layout.channels);
            out_channels = channels_;
            const size_t total_elements = compute_output_element_count(output_frames, out_channels);
            out_buf = std::make_unique<float[]>(total_elements);
            validate_finite_audio(layout.data, layout.frames, layout.channels);
            PaddedInterleavedInput in_view{layout.data, layout.frames, layout.channels, 0};
            InterleavedOutput out_view{out_buf.get(), out_channels, 0};
            stretch_.process(
                in_view,
                static_cast<int>(layout.frames),
                out_view,
                static_cast<int>(output_frames)
            );
        }

        return wrap_output_buffer(std::move(out_buf), output_frames, out_channels, layout.is_1d);
    }

    AudioOutputArray flush(
        std::int64_t output_frames,
        double playback_rate = 0.0,
        bool squeeze_mono = false
    ) {
        require_finite_double(playback_rate, "playback_rate");
        if (playback_rate < 0.0) {
            throw std::invalid_argument("playback_rate must be >= 0.");
        }
        if (output_frames < 0
            || output_frames > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("output_frames must be in [0, INT32_MAX].");
        }
        const float rate_f = static_cast<float>(playback_rate);
        if (!std::isfinite(rate_f)) {
            throw std::invalid_argument(
                "playback_rate causes flush input length to overflow int32."
            );
        }
        std::unique_ptr<float[]> out_buf;
        int out_channels = 0;

        {
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(mutex_);
            require_configured();
            const std::int64_t output_block = std::max<std::int64_t>(
                0, output_frames - static_cast<std::int64_t>(stretch_.intervalSamples())
            );
            const float needed_input_f = static_cast<float>(output_block) * rate_f;
            if (!std::isfinite(needed_input_f) || needed_input_f > kMaxInt32Float) {
                throw std::invalid_argument(
                    "playback_rate causes flush input length to overflow int32."
                );
            }
            out_channels = channels_;
            const size_t total_elements = compute_output_element_count(output_frames, out_channels);
            out_buf = std::make_unique<float[]>(total_elements);

            if (output_frames > 0) {
                InterleavedOutput out_view{out_buf.get(), out_channels, 0};
                stretch_.flush(out_view, static_cast<int>(output_frames), rate_f);
            }
        }

        const bool is_1d = squeeze_mono && out_channels == 1;
        return wrap_output_buffer(std::move(out_buf), output_frames, out_channels, is_1d);
    }

private:
    static void validate_channels(int channels) {
        if (channels < 1 || channels > 1024) {
            throw std::invalid_argument(
                "channels must be between 1 and 1024, got " + std::to_string(channels) + "."
            );
        }
    }

    void require_configured() const {
        if (!configured_) {
            throw std::runtime_error(
                "SignalsmithStretch must be configured via preset_default(), preset_cheaper(), "
                "or configure() before use."
            );
        }
    }

    void require_matching_channels(int input_channels) const {
        if (input_channels != channels_) {
            throw std::invalid_argument(
                "Expected " + std::to_string(channels_) + " channel(s), got "
                + std::to_string(input_channels) + "."
            );
        }
    }

    void apply_formant_base() {
        if (configured_) {
            stretch_.setFormantBase(
                clamp_norm_formant_base(requested_formant_base_, stretch_.blockSamples())
            );
        } else {
            stretch_.setFormantBase(static_cast<float>(requested_formant_base_));
        }
    }

    mutable std::mutex mutex_;
    signalsmith::stretch::SignalsmithStretch<float> stretch_;
    int channels_ = 0;
    bool configured_ = false;
    double requested_formant_base_ = 0.0;
};

constexpr bool is_build_optimized() {
#if defined(__OPTIMIZE__)
    return true;
#elif defined(_MSC_VER) && defined(MASHUP_STRETCH_MSVC_OPTIMIZED)
    return true;
#else
    return false;
#endif
}

constexpr long cxx_standard_version() {
#if defined(_MSVC_LANG)
    return static_cast<long>(_MSVC_LANG);
#else
    return static_cast<long>(__cplusplus);
#endif
}

}  // namespace

}  // namespace mashup_dsp

NB_MODULE(_dsp_stretch, m) {
    m.doc() =
        "Compiled C++17 nanobind bindings for header-only Signalsmith Stretch (MIT) "
        "time-stretching and formant-preserving pitch shifting.";

    const auto& ver = signalsmith::stretch::SignalsmithStretch<float>::version;
    m.attr("SIGNALSMITH_STRETCH_VERSION") =
        std::make_tuple(static_cast<int>(ver[0]), static_cast<int>(ver[1]), static_cast<int>(ver[2]));
    m.attr("BUILD_OPTIMIZED") = mashup_dsp::is_build_optimized();
    m.attr("CXX_STANDARD") = mashup_dsp::cxx_standard_version();
#ifdef MASHUP_STRETCH_OPT_FLAG
    m.attr("OPTIMIZATION_FLAG") = std::string(MASHUP_STRETCH_OPT_FLAG);
#else
    m.attr("OPTIMIZATION_FLAG") = std::string("");
#endif

    nb::class_<mashup_dsp::PySignalsmithStretch>(m, "SignalsmithStretch")
        .def(nb::init<std::optional<std::int64_t>>(), nb::arg("seed") = nb::none())
        .def(
            "preset_default",
            &mashup_dsp::PySignalsmithStretch::preset_default,
            nb::arg("channels"),
            nb::arg("sample_rate_hz"),
            nb::arg("split_computation") = false
        )
        .def(
            "preset_cheaper",
            &mashup_dsp::PySignalsmithStretch::preset_cheaper,
            nb::arg("channels"),
            nb::arg("sample_rate_hz"),
            nb::arg("split_computation") = true
        )
        .def(
            "configure",
            &mashup_dsp::PySignalsmithStretch::configure,
            nb::arg("channels"),
            nb::arg("block_samples"),
            nb::arg("interval_samples"),
            nb::arg("split_computation") = false
        )
        .def("reset", &mashup_dsp::PySignalsmithStretch::reset)
        .def_prop_ro("channels", &mashup_dsp::PySignalsmithStretch::channels)
        .def_prop_ro("block_samples", &mashup_dsp::PySignalsmithStretch::block_samples)
        .def_prop_ro("interval_samples", &mashup_dsp::PySignalsmithStretch::interval_samples)
        .def_prop_ro("split_computation", &mashup_dsp::PySignalsmithStretch::split_computation)
        .def_prop_ro("input_latency", &mashup_dsp::PySignalsmithStretch::input_latency)
        .def_prop_ro("output_latency", &mashup_dsp::PySignalsmithStretch::output_latency)
        .def_prop_ro("seek_length", &mashup_dsp::PySignalsmithStretch::seek_length)
        .def(
            "output_seek_length",
            &mashup_dsp::PySignalsmithStretch::output_seek_length,
            nb::arg("playback_rate")
        )
        .def(
            "set_transpose_factor",
            &mashup_dsp::PySignalsmithStretch::set_transpose_factor,
            nb::arg("multiplier"),
            nb::arg("tonality_limit") = 0.0
        )
        .def(
            "set_transpose_semitones",
            &mashup_dsp::PySignalsmithStretch::set_transpose_semitones,
            nb::arg("semitones"),
            nb::arg("tonality_limit") = 0.0
        )
        .def(
            "set_formant_factor",
            &mashup_dsp::PySignalsmithStretch::set_formant_factor,
            nb::arg("multiplier"),
            nb::arg("compensate_pitch") = false
        )
        .def(
            "set_formant_semitones",
            &mashup_dsp::PySignalsmithStretch::set_formant_semitones,
            nb::arg("semitones"),
            nb::arg("compensate_pitch") = false
        )
        .def(
            "set_formant_base",
            &mashup_dsp::PySignalsmithStretch::set_formant_base,
            nb::arg("base_freq") = 0.0
        )
        .def(
            "seek",
            &mashup_dsp::PySignalsmithStretch::seek,
            nb::arg("audio"),
            nb::arg("playback_rate") = 1.0
        )
        .def("output_seek", &mashup_dsp::PySignalsmithStretch::output_seek, nb::arg("audio"))
        .def(
            "process",
            &mashup_dsp::PySignalsmithStretch::process,
            nb::arg("audio"),
            nb::arg("output_frames")
        )
        .def(
            "flush",
            &mashup_dsp::PySignalsmithStretch::flush,
            nb::arg("output_frames"),
            nb::arg("playback_rate") = 0.0,
            nb::arg("squeeze_mono") = false
        );

    m.def(
        "stretch_offline",
        &mashup_dsp::stretch_offline_py,
        nb::arg("audio"),
        nb::arg("sample_rate_hz"),
        nb::arg("output_frames") = nb::none(),
        nb::arg("time_map") = nb::none(),
        nb::arg("semitones") = 0.0,
        nb::arg("tonality_limit_hz") = 8000.0,
        nb::arg("formant_preserve") = true,
        nb::arg("formant_semitones") = 0.0,
        nb::arg("formant_base_hz") = 0.0,
        nb::arg("cheap_mode") = false,
        nb::arg("split_computation") = false,
        nb::arg("seed") = 0,
        "Run sample-exact offline time-stretching and pitch-shifting via Signalsmith Stretch."
    );
}
