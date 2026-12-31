// Native C++17 nanobind + PortAudio real-time audio mixing engine for Mashup Studio.
// Licensing Track B: permissive MIT / BSD-3 (nanobind) / MIT (PortAudio) stack.
//
// Real-Time Audio Callback Invariants (strictly enforced in pa_stream_callback):
//   1. Zero Python/GIL calls (never touches PyObject or nanobind on the audio thread).
//   2. Zero heap allocations or deallocations (all rings, DSP states, and scratch buffers
//      are pre-allocated before stream start; retired snapshots/views are reclaimed strictly
//      on the control thread via quiescent callback-sequence epoch checks).
//   3. Zero mutexes/locks, zero file/network I/O, zero logging/syscalls.
//   4. Hardware FTZ/DAZ denormal flushing active on every callback invocation.
//   5. 64-byte cache-line aligned (alignas(64)) acquire/release SPSC ring buffers.

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

#include <portaudio.h>

#if !defined(MASHUP_RT_HAS_WIN_WASAPI)
#if defined(_WIN32) && defined(__has_include)
#if __has_include(<pa_win_wasapi.h>)
#include <pa_win_wasapi.h>
#define MASHUP_RT_HAS_WIN_WASAPI 1
#else
#define MASHUP_RT_HAS_WIN_WASAPI 0
#endif
#else
#define MASHUP_RT_HAS_WIN_WASAPI 0
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__SSE__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
#include <xmmintrin.h>
#define MASHUP_RT_HAS_SSE_MXCSR 1
#else
#define MASHUP_RT_HAS_SSE_MXCSR 0
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace mashup_rt {

namespace {

constexpr std::size_t kCacheLineSize = 64;
constexpr int kStereoChannels = 2;
constexpr int kMaxLanes = 32;
constexpr int kRingsPerLane = 8;
constexpr std::uint32_t kMaxCallbackFrames = 4096;
constexpr std::uint64_t kMinRingFrames = 64;
constexpr std::uint64_t kMaxRingFrames = 1ULL << 22;  // 4M frames
constexpr int kPocketUpdateStride = 16;               // 0.33 ms at 48 kHz
constexpr int kPulseAudioDeviceIndex = 10000;
constexpr int kPulseAudioHostApiTypeId = 1001;
constexpr int kPulseAudioHostPriority = 85;  // Below JACK (90), above raw ALSA (80)

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
// 4th-order Butterworth cascade Q values: 1 / (2 * cos(pi/8)), 1 / (2 * cos(3*pi/8))
constexpr double kButterworth4Q1 = 0.54119610014619698439972320536639;
constexpr double kButterworth4Q2 = 1.3065629648763765278566431734272;
// Vocal Pocket Carve bands: 250-400 Hz (fc = sqrt(250*400)) and 1-3 kHz (fc = sqrt(1000*3000))
constexpr double kPocketLowHz = 316.22776601683796;
constexpr double kPocketLowQ = 1.8;
constexpr double kPocketHighHz = 1732.0508075688772;
constexpr double kPocketHighQ = 0.87;

struct MixControlSnapshot;
struct RingSourceView;

static_assert(std::atomic<std::uint64_t>::is_always_lock_free, "uint64_t atomics must be lock-free");
static_assert(std::atomic<std::uint32_t>::is_always_lock_free, "uint32_t atomics must be lock-free");
static_assert(std::atomic<std::int64_t>::is_always_lock_free, "int64_t atomics must be lock-free");
static_assert(std::atomic<bool>::is_always_lock_free, "bool atomics must be lock-free");
static_assert(std::atomic<float>::is_always_lock_free, "float atomics must be lock-free");
static_assert(std::atomic<const void*>::is_always_lock_free, "pointer atomics must be lock-free");
static_assert(
    std::atomic<const MixControlSnapshot*>::is_always_lock_free,
    "snapshot pointer atomics must be lock-free"
);
static_assert(
    std::atomic<const RingSourceView*>::is_always_lock_free,
    "ring source pointer atomics must be lock-free"
);

constexpr bool kAllRtAtomicsLockFree =
    std::atomic<std::uint64_t>::is_always_lock_free
    && std::atomic<std::uint32_t>::is_always_lock_free
    && std::atomic<std::int64_t>::is_always_lock_free
    && std::atomic<bool>::is_always_lock_free
    && std::atomic<float>::is_always_lock_free
    && std::atomic<const void*>::is_always_lock_free
    && std::atomic<const MixControlSnapshot*>::is_always_lock_free
    && std::atomic<const RingSourceView*>::is_always_lock_free;

using AudioInputArray = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;
using AudioOutputArray = nb::ndarray<nb::numpy, float>;

bool is_power_of_two(std::uint64_t v) noexcept {
    return v > 0 && (v & (v - 1)) == 0;
}

void require_finite(double v, const char* name) {
    if (!std::isfinite(v)) {
        throw std::invalid_argument(std::string(name) + " must be finite.");
    }
}

double db_to_linear(double db, bool kill) noexcept {
    if (kill || db <= -95.9) {
        return 0.0;
    }
    return std::pow(10.0, db / 20.0);
}

void validate_finite_stereo(const float* data, std::size_t frames) {
    const std::size_t total = frames * static_cast<std::size_t>(kStereoChannels);
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(data[i])) {
            throw std::invalid_argument("Audio buffer contains NaN or Inf samples.");
        }
    }
}

AudioOutputArray wrap_stereo_output(std::unique_ptr<float[]> buffer, std::size_t frames) {
    float* raw = buffer.release();
    nb::capsule owner(raw, [](void* p) noexcept { delete[] static_cast<float*>(p); });
    const std::size_t shape[2] = {frames, static_cast<std::size_t>(kStereoChannels)};
    return AudioOutputArray(raw, 2, shape, owner);
}

// ---------------------------------------------------------------------------
// Hardware FTZ / DAZ Denormal Flushing Guard (RAII)
// ---------------------------------------------------------------------------

inline void rt_compiler_barrier() noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" ::: "memory");
#elif defined(_MSC_VER)
    _ReadWriteBarrier();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

class ScopedDenormalFlush {
public:
    ScopedDenormalFlush() noexcept {
#if MASHUP_RT_HAS_SSE_MXCSR
        constexpr unsigned int kFtzDazMask = 0x8040u;  // FTZ (bit 15) | DAZ (bit 6)
        saved_mxcsr_ = _mm_getcsr();
        _mm_setcsr(saved_mxcsr_ | kFtzDazMask);
        active_ = ((_mm_getcsr() & kFtzDazMask) == kFtzDazMask);
        rt_compiler_barrier();
#elif defined(__aarch64__)
        constexpr std::uint64_t kArmFzBit = 1ULL << 24;
        std::uint64_t fpcr = 0;
        asm volatile("mrs %0, fpcr" : "=r"(fpcr));
        saved_fpcr_ = fpcr;
        const std::uint64_t updated = fpcr | kArmFzBit;
        asm volatile("msr fpcr, %0" : : "r"(updated));
        std::uint64_t verify = 0;
        asm volatile("mrs %0, fpcr" : "=r"(verify));
        active_ = ((verify & kArmFzBit) == kArmFzBit);
        rt_compiler_barrier();
#else
        active_ = false;
#endif
    }

    ~ScopedDenormalFlush() noexcept {
        rt_compiler_barrier();
#if MASHUP_RT_HAS_SSE_MXCSR
        _mm_setcsr(saved_mxcsr_);
#elif defined(__aarch64__)
        asm volatile("msr fpcr, %0" : : "r"(saved_fpcr_));
#endif
        rt_compiler_barrier();
    }

    ScopedDenormalFlush(const ScopedDenormalFlush&) = delete;
    ScopedDenormalFlush& operator=(const ScopedDenormalFlush&) = delete;

    bool is_active() const noexcept {
        return active_;
    }

private:
#if MASHUP_RT_HAS_SSE_MXCSR
    unsigned int saved_mxcsr_{0};
#elif defined(__aarch64__)
    std::uint64_t saved_fpcr_{0};
#endif
    bool active_{false};
};

// Hardware verification probe for tests: verifies both DAZ (input subnormal -> 0) and
// FTZ (subnormal result -> 0) inside ScopedDenormalFlush, plus state restoration on exit.
std::tuple<float, float, bool, bool> probe_denormal_flush(float subnormal_value) {
    float daz_out = subnormal_value;
    float ftz_out = 0.0f;
    bool flags_active = false;
    bool restored = true;

#if MASHUP_RT_HAS_SSE_MXCSR
    const unsigned int before_mxcsr = _mm_getcsr();
#elif defined(__aarch64__)
    std::uint64_t before_fpcr = 0;
    asm volatile("mrs %0, fpcr" : "=r"(before_fpcr));
#endif
    {
        ScopedDenormalFlush guard;
        flags_active = guard.is_active();
        volatile float v_sub = subnormal_value;
        volatile float v_zero = 0.0f;
        volatile float v_daz = v_sub + v_zero;  // DAZ flushes subnormal input operand to 0.0f
        daz_out = v_daz;

        volatile float v_min_norm = std::numeric_limits<float>::min();
        volatile float v_half = 0.5f;
        volatile float v_ftz = v_min_norm * v_half;  // FTZ flushes subnormal output product to 0.0f
        ftz_out = v_ftz;
    }
#if MASHUP_RT_HAS_SSE_MXCSR
    restored = (_mm_getcsr() == before_mxcsr);
#elif defined(__aarch64__)
    std::uint64_t after_fpcr = 0;
    asm volatile("mrs %0, fpcr" : "=r"(after_fpcr));
    restored = (after_fpcr == before_fpcr);
#endif
    return std::make_tuple(ftz_out, daz_out, flags_active, restored);
}

// Double-precision hardware FTZ/DAZ probe (verifies SSE2/ARM64 flushing for double biquads).
std::tuple<double, double, bool, bool> probe_denormal_flush_double(double subnormal_value) {
    double daz_out = subnormal_value;
    double ftz_out = 0.0;
    bool flags_active = false;
    bool restored = true;

#if MASHUP_RT_HAS_SSE_MXCSR
    const unsigned int before_mxcsr = _mm_getcsr();
#elif defined(__aarch64__)
    std::uint64_t before_fpcr = 0;
    asm volatile("mrs %0, fpcr" : "=r"(before_fpcr));
#endif
    {
        ScopedDenormalFlush guard;
        flags_active = guard.is_active();
        volatile double v_sub = subnormal_value;
        volatile double v_zero = 0.0;
        volatile double v_daz = v_sub + v_zero;
        daz_out = v_daz;

        volatile double v_min_norm = std::numeric_limits<double>::min();
        volatile double v_half = 0.5;
        volatile double v_ftz = v_min_norm * v_half;
        ftz_out = v_ftz;
    }
#if MASHUP_RT_HAS_SSE_MXCSR
    restored = (_mm_getcsr() == before_mxcsr);
#elif defined(__aarch64__)
    std::uint64_t after_fpcr = 0;
    asm volatile("mrs %0, fpcr" : "=r"(after_fpcr));
    restored = (after_fpcr == before_fpcr);
#endif
    return std::make_tuple(ftz_out, daz_out, flags_active, restored);
}

// ---------------------------------------------------------------------------
// 64-Byte Cache-Line Aligned Lock-Free SPSC Ring Buffer (Stereo Float32)
// ---------------------------------------------------------------------------

struct alignas(kCacheLineSize) SpscRingBuffer {
    alignas(kCacheLineSize) std::atomic<std::uint64_t> write_index{0};
    alignas(kCacheLineSize) std::atomic<std::uint64_t> read_index{0};
    alignas(kCacheLineSize) std::uint64_t capacity{0};
    std::uint64_t mask{0};
    std::unique_ptr<float[]> data;

    SpscRingBuffer() = default;

    explicit SpscRingBuffer(std::uint64_t capacity_frames) {
        init(capacity_frames);
    }

    SpscRingBuffer(const SpscRingBuffer&) = delete;
    SpscRingBuffer& operator=(const SpscRingBuffer&) = delete;

    void init(std::uint64_t capacity_frames) {
        if (!is_power_of_two(capacity_frames) || capacity_frames < kMinRingFrames
            || capacity_frames > kMaxRingFrames) {
            throw std::invalid_argument(
                "SpscRingBuffer capacity must be a power of two in [64, 4194304], got "
                + std::to_string(capacity_frames) + "."
            );
        }
        capacity = capacity_frames;
        mask = capacity_frames - 1;
        data = std::make_unique<float[]>(static_cast<std::size_t>(capacity_frames) * kStereoChannels);
        write_index.store(0, std::memory_order_relaxed);
        read_index.store(0, std::memory_order_relaxed);
    }

    // Must ONLY be called when no concurrent producer or consumer is accessing this ring.
    void reset_idle() noexcept {
        write_index.store(0, std::memory_order_relaxed);
        read_index.store(0, std::memory_order_relaxed);
    }

    std::uint64_t available_read() const noexcept {
        const std::uint64_t r = read_index.load(std::memory_order_acquire);
        const std::uint64_t w = write_index.load(std::memory_order_acquire);
        if (w < r) {
            return 0;
        }
        return std::min(w - r, capacity);
    }

    std::uint64_t available_write() const noexcept {
        const std::uint64_t avail = available_read();
        return (avail <= capacity) ? (capacity - avail) : 0;
    }

    // Single Producer ONLY.
    std::size_t write_frames(const float* src_interleaved, std::size_t frames) noexcept {
        if (frames == 0 || data == nullptr) {
            return 0;
        }
        const std::uint64_t w = write_index.load(std::memory_order_relaxed);
        const std::uint64_t r = read_index.load(std::memory_order_acquire);
        const std::uint64_t used = w - r;
        const std::uint64_t free_frames = (used <= capacity) ? (capacity - used) : 0;
        const std::size_t to_write =
            std::min<std::size_t>(frames, static_cast<std::size_t>(free_frames));
        if (to_write == 0) {
            return 0;
        }

        const std::size_t start = static_cast<std::size_t>(w & mask);
        const std::size_t first =
            std::min<std::size_t>(to_write, static_cast<std::size_t>(capacity) - start);
        const std::size_t second = to_write - first;

        std::memcpy(
            data.get() + start * kStereoChannels,
            src_interleaved,
            first * kStereoChannels * sizeof(float)
        );
        if (second > 0) {
            std::memcpy(
                data.get(),
                src_interleaved + first * kStereoChannels,
                second * kStereoChannels * sizeof(float)
            );
        }

        write_index.store(w + to_write, std::memory_order_release);
        return to_write;
    }

    // Single Consumer ONLY.
    std::size_t read_frames(float* dst_interleaved, std::size_t frames) noexcept {
        if (frames == 0 || data == nullptr) {
            return 0;
        }
        const std::uint64_t r = read_index.load(std::memory_order_relaxed);
        const std::uint64_t w = write_index.load(std::memory_order_acquire);
        const std::uint64_t avail = w - r;
        const std::size_t to_read =
            std::min<std::size_t>(frames, static_cast<std::size_t>(avail));
        if (to_read == 0) {
            return 0;
        }

        const std::size_t start = static_cast<std::size_t>(r & mask);
        const std::size_t first =
            std::min<std::size_t>(to_read, static_cast<std::size_t>(capacity) - start);
        const std::size_t second = to_read - first;

        std::memcpy(
            dst_interleaved,
            data.get() + start * kStereoChannels,
            first * kStereoChannels * sizeof(float)
        );
        if (second > 0) {
            std::memcpy(
                dst_interleaved + first * kStereoChannels,
                data.get(),
                second * kStereoChannels * sizeof(float)
            );
        }

        read_index.store(r + to_read, std::memory_order_release);
        return to_read;
    }

    // Single Consumer ONLY: O(1) discard without copying samples.
    std::size_t skip_frames(std::size_t frames) noexcept {
        if (frames == 0 || data == nullptr) {
            return 0;
        }
        const std::uint64_t r = read_index.load(std::memory_order_relaxed);
        const std::uint64_t w = write_index.load(std::memory_order_acquire);
        const std::uint64_t avail = w - r;
        const std::size_t to_skip =
            std::min<std::size_t>(frames, static_cast<std::size_t>(avail));
        if (to_skip > 0) {
            read_index.store(r + to_skip, std::memory_order_release);
        }
        return to_skip;
    }
};

static_assert(alignof(SpscRingBuffer) >= kCacheLineSize, "SpscRingBuffer must be 64-byte aligned");
static_assert(
    offsetof(SpscRingBuffer, read_index) - offsetof(SpscRingBuffer, write_index) >= kCacheLineSize,
    "SPSC write_index and read_index must occupy separate 64-byte cache lines"
);
static_assert(
    offsetof(SpscRingBuffer, capacity) - offsetof(SpscRingBuffer, read_index) >= kCacheLineSize,
    "SPSC read_index and capacity must occupy separate 64-byte cache lines"
);

// Standalone Python-exposed SPSC ring buffer for direct headless concurrency and alignment tests.
class PySpscRingBuffer {
public:
    explicit PySpscRingBuffer(std::uint64_t capacity_frames = 4096) : ring_(capacity_frames) {}

    std::size_t push(const AudioInputArray& audio) {
        if (audio.ndim() != 2 || audio.shape(1) != static_cast<std::size_t>(kStereoChannels)) {
            throw std::invalid_argument("push expects a 2D C-contiguous (frames, 2) float32 array.");
        }
        const float* ptr = audio.data();
        const std::size_t frames = audio.shape(0);
        nb::gil_scoped_release release;
        return ring_.write_frames(ptr, frames);
    }

    AudioOutputArray pop(std::size_t max_frames) {
        const std::size_t capped = std::min<std::size_t>(
            max_frames, static_cast<std::size_t>(ring_.capacity)
        );
        auto out = std::make_unique<float[]>(capped * kStereoChannels);
        std::size_t got = 0;
        {
            nb::gil_scoped_release release;
            got = ring_.read_frames(out.get(), capped);
        }
        if (got < capped) {
            auto trimmed = std::make_unique<float[]>(got * kStereoChannels);
            if (got > 0) {
                std::memcpy(trimmed.get(), out.get(), got * kStereoChannels * sizeof(float));
            }
            return wrap_stereo_output(std::move(trimmed), got);
        }
        return wrap_stereo_output(std::move(out), got);
    }

    std::uint64_t capacity() const noexcept { return ring_.capacity; }
    std::uint64_t available_read() const noexcept { return ring_.available_read(); }
    std::uint64_t available_write() const noexcept { return ring_.available_write(); }

    nb::dict layout_info() const {
        nb::dict info;
        info["alignment"] = static_cast<std::size_t>(alignof(SpscRingBuffer));
        info["size"] = static_cast<std::size_t>(sizeof(SpscRingBuffer));
        info["write_index_offset"] = static_cast<std::size_t>(offsetof(SpscRingBuffer, write_index));
        info["read_index_offset"] = static_cast<std::size_t>(offsetof(SpscRingBuffer, read_index));
        info["capacity_offset"] = static_cast<std::size_t>(offsetof(SpscRingBuffer, capacity));
        info["write_index_addr"] = reinterpret_cast<std::uintptr_t>(&ring_.write_index);
        info["read_index_addr"] = reinterpret_cast<std::uintptr_t>(&ring_.read_index);
        info["lock_free"] = kAllRtAtomicsLockFree;
        return info;
    }

private:
    SpscRingBuffer ring_;
};

// ---------------------------------------------------------------------------
// Per-Sample Linear Gain / Parameter Smoother (5-10 ms)
// ---------------------------------------------------------------------------

struct LinearSmoother {
    double current{0.0};
    double target{0.0};
    double step{0.0};
    int remaining{0};
    int ramp_samples{360};

    void configure(int samples, double initial_value) noexcept {
        ramp_samples = std::max(1, samples);
        current = initial_value;
        target = initial_value;
        step = 0.0;
        remaining = 0;
    }

    void snap(double value) noexcept {
        current = value;
        target = value;
        step = 0.0;
        remaining = 0;
    }

    void set_target(double new_target) noexcept {
        if (std::abs(new_target - target) <= 1e-12) {
            return;
        }
        target = new_target;
        remaining = ramp_samples;
        step = (target - current) / static_cast<double>(ramp_samples);
    }

    double next() noexcept {
        if (remaining > 0) {
            current += step;
            --remaining;
            if (remaining == 0) {
                current = target;
            }
        }
        return current;
    }
};

// ---------------------------------------------------------------------------
// Transposed Direct Form II Stereo Biquad DSP Primitives (Double Precision)
// ---------------------------------------------------------------------------

struct StereoBiquad {
    double b0{1.0};
    double b1{0.0};
    double b2{0.0};
    double a1{0.0};
    double a2{0.0};
    double z1[kStereoChannels]{0.0, 0.0};
    double z2[kStereoChannels]{0.0, 0.0};

    void reset_state() noexcept {
        z1[0] = z1[1] = 0.0;
        z2[0] = z2[1] = 0.0;
    }

    void set_identity() noexcept {
        b0 = 1.0;
        b1 = 0.0;
        b2 = 0.0;
        a1 = 0.0;
        a2 = 0.0;
    }

    void set_lowpass(double sample_rate_hz, double cutoff_hz, double q) noexcept {
        const double fc = std::clamp(cutoff_hz, 5.0, sample_rate_hz * 0.45);
        const double w0 = 2.0 * kPi * fc / sample_rate_hz;
        const double cos_w0 = std::cos(w0);
        const double sin_w0 = std::sin(w0);
        const double alpha = sin_w0 / (2.0 * q);
        const double inv_a0 = 1.0 / (1.0 + alpha);

        b0 = ((1.0 - cos_w0) * 0.5) * inv_a0;
        b1 = (1.0 - cos_w0) * inv_a0;
        b2 = b0;
        a1 = (-2.0 * cos_w0) * inv_a0;
        a2 = (1.0 - alpha) * inv_a0;
    }

    void set_highpass(double sample_rate_hz, double cutoff_hz, double q) noexcept {
        const double fc = std::clamp(cutoff_hz, 5.0, sample_rate_hz * 0.45);
        const double w0 = 2.0 * kPi * fc / sample_rate_hz;
        const double cos_w0 = std::cos(w0);
        const double sin_w0 = std::sin(w0);
        const double alpha = sin_w0 / (2.0 * q);
        const double inv_a0 = 1.0 / (1.0 + alpha);

        b0 = ((1.0 + cos_w0) * 0.5) * inv_a0;
        b1 = -(1.0 + cos_w0) * inv_a0;
        b2 = b0;
        a1 = (-2.0 * cos_w0) * inv_a0;
        a2 = (1.0 - alpha) * inv_a0;
    }

    void set_allpass(double sample_rate_hz, double cutoff_hz, double q) noexcept {
        const double fc = std::clamp(cutoff_hz, 5.0, sample_rate_hz * 0.45);
        const double w0 = 2.0 * kPi * fc / sample_rate_hz;
        const double cos_w0 = std::cos(w0);
        const double sin_w0 = std::sin(w0);
        const double alpha = sin_w0 / (2.0 * q);
        const double inv_a0 = 1.0 / (1.0 + alpha);

        b0 = (1.0 - alpha) * inv_a0;
        b1 = (-2.0 * cos_w0) * inv_a0;
        b2 = (1.0 + alpha) * inv_a0;
        a1 = b1;
        a2 = b0;
    }

    // Trig-free RBJ peaking EQ coefficient update using precomputed cos(w0) and alpha.
    // Always uses the continuous RBJ parametrization (including at gain_db == 0, where
    // b0=1, b1=a1, b2=a2 yields exact 0 dB unity without any TDF-II state discontinuity).
    void set_peaking_fast(double cos_w0, double alpha, double gain_db) noexcept {
        const double amp = (std::abs(gain_db) < 1e-12) ? 1.0 : std::pow(10.0, gain_db / 40.0);
        const double alpha_mul_a = alpha * amp;
        const double alpha_div_a = alpha / amp;
        const double inv_a0 = 1.0 / (1.0 + alpha_div_a);

        b0 = (1.0 + alpha_mul_a) * inv_a0;
        b1 = (-2.0 * cos_w0) * inv_a0;
        b2 = (1.0 - alpha_mul_a) * inv_a0;
        a1 = b1;
        a2 = (1.0 - alpha_div_a) * inv_a0;
    }

    inline double process(int ch, double x) noexcept {
        const double y = b0 * x + z1[ch];
        z1[ch] = b1 * x - a1 * y + z2[ch];
        z2[ch] = b2 * x - a2 * y;
        return y;
    }
};

// 4th-order Butterworth (24 dB/oct) High-Pass Filter for automatic 100 Hz vocal rumble removal.
struct VocalHighPass4 {
    StereoBiquad stage1;
    StereoBiquad stage2;
    double configured_hz{0.0};

    void reset_state() noexcept {
        stage1.reset_state();
        stage2.reset_state();
    }

    void update_if_changed(double sample_rate_hz, double cutoff_hz) noexcept {
        if (std::abs(cutoff_hz - configured_hz) < 1e-6) {
            return;
        }
        stage1.set_highpass(sample_rate_hz, cutoff_hz, kButterworth4Q1);
        stage2.set_highpass(sample_rate_hz, cutoff_hz, kButterworth4Q2);
        configured_hz = cutoff_hz;
    }

    inline void process_stereo(double in_l, double in_r, double& out_l, double& out_r) noexcept {
        out_l = stage2.process(0, stage1.process(0, in_l));
        out_r = stage2.process(1, stage1.process(1, in_r));
    }
};

// 4th-order Linkwitz-Riley (LR4, 24 dB/oct) 3-Band Full-Kill DJ Isolator with phase-matching
// AP2 all-pass alignment on the low band so Low + Mid + High sums to exact 0.000 dB flat unity!
struct Isolator3BandLR4 {
    StereoBiquad low_lpf1;
    StereoBiquad low_lpf2;
    StereoBiquad low_apf_high;  // Matches LR4(f_high) all-pass phase response

    StereoBiquad mh_hpf1;
    StereoBiquad mh_hpf2;

    StereoBiquad mid_lpf1;
    StereoBiquad mid_lpf2;

    StereoBiquad high_hpf1;
    StereoBiquad high_hpf2;

    double configured_low_hz{0.0};
    double configured_high_hz{0.0};

    void reset_state() noexcept {
        low_lpf1.reset_state();
        low_lpf2.reset_state();
        low_apf_high.reset_state();
        mh_hpf1.reset_state();
        mh_hpf2.reset_state();
        mid_lpf1.reset_state();
        mid_lpf2.reset_state();
        high_hpf1.reset_state();
        high_hpf2.reset_state();
    }

    void update_if_changed(double sample_rate_hz, double low_hz, double high_hz) noexcept {
        const double max_fc = sample_rate_hz * 0.45;
        const double clamped_high = std::clamp(high_hz, 40.0, max_fc);
        const double clamped_low = std::clamp(low_hz, 20.0, clamped_high - 10.0);

        if (std::abs(clamped_low - configured_low_hz) < 1e-6
            && std::abs(clamped_high - configured_high_hz) < 1e-6) {
            return;
        }

        low_lpf1.set_lowpass(sample_rate_hz, clamped_low, kInvSqrt2);
        low_lpf2.set_lowpass(sample_rate_hz, clamped_low, kInvSqrt2);
        low_apf_high.set_allpass(sample_rate_hz, clamped_high, kInvSqrt2);

        mh_hpf1.set_highpass(sample_rate_hz, clamped_low, kInvSqrt2);
        mh_hpf2.set_highpass(sample_rate_hz, clamped_low, kInvSqrt2);

        mid_lpf1.set_lowpass(sample_rate_hz, clamped_high, kInvSqrt2);
        mid_lpf2.set_lowpass(sample_rate_hz, clamped_high, kInvSqrt2);

        high_hpf1.set_highpass(sample_rate_hz, clamped_high, kInvSqrt2);
        high_hpf2.set_highpass(sample_rate_hz, clamped_high, kInvSqrt2);

        configured_low_hz = clamped_low;
        configured_high_hz = clamped_high;
    }

    inline void process_stereo(
        double in_l,
        double in_r,
        double g_low,
        double g_mid,
        double g_high,
        double& out_l,
        double& out_r
    ) noexcept {
        const double low_l = low_apf_high.process(0, low_lpf2.process(0, low_lpf1.process(0, in_l)));
        const double low_r = low_apf_high.process(1, low_lpf2.process(1, low_lpf1.process(1, in_r)));

        const double mh_l = mh_hpf2.process(0, mh_hpf1.process(0, in_l));
        const double mh_r = mh_hpf2.process(1, mh_hpf1.process(1, in_r));

        const double mid_l = mid_lpf2.process(0, mid_lpf1.process(0, mh_l));
        const double mid_r = mid_lpf2.process(1, mid_lpf1.process(1, mh_r));

        const double high_l = high_hpf2.process(0, high_hpf1.process(0, mh_l));
        const double high_r = high_hpf2.process(1, high_hpf1.process(1, mh_r));

        out_l = g_low * low_l + g_mid * mid_l + g_high * high_l;
        out_r = g_low * low_r + g_mid * mid_r + g_high * high_r;
    }
};

// Dynamic 2-Band Vocal Pocket Carve EQ (250-400 Hz boxiness + 1-3 kHz presence)
struct VocalPocketCarveEQ {
    StereoBiquad band_low;   // ~316 Hz, Q = 1.8 (250-400 Hz)
    StereoBiquad band_high;  // ~1732 Hz, Q = 0.87 (1-3 kHz)
    double cos_w0_low{1.0};
    double alpha_low{0.0};
    double cos_w0_high{1.0};
    double alpha_high{0.0};
    double last_applied_db{0.0};

    void configure(double sample_rate_hz) noexcept {
        const double w0_low = 2.0 * kPi * std::min(kPocketLowHz, sample_rate_hz * 0.45) / sample_rate_hz;
        cos_w0_low = std::cos(w0_low);
        alpha_low = std::sin(w0_low) / (2.0 * kPocketLowQ);

        const double w0_high = 2.0 * kPi * std::min(kPocketHighHz, sample_rate_hz * 0.45) / sample_rate_hz;
        cos_w0_high = std::cos(w0_high);
        alpha_high = std::sin(w0_high) / (2.0 * kPocketHighQ);

        band_low.set_peaking_fast(cos_w0_low, alpha_low, 0.0);
        band_high.set_peaking_fast(cos_w0_high, alpha_high, 0.0);
        last_applied_db = 0.0;
    }

    void reset_state() noexcept {
        band_low.reset_state();
        band_high.reset_state();
    }

    void update_gain_db(double gain_db) noexcept {
        if (std::abs(gain_db - last_applied_db) < 1e-4) {
            return;
        }
        band_low.set_peaking_fast(cos_w0_low, alpha_low, gain_db);
        band_high.set_peaking_fast(cos_w0_high, alpha_high, gain_db);
        last_applied_db = gain_db;
    }

    inline void process_stereo(double in_l, double in_r, double& out_l, double& out_r) noexcept {
        out_l = band_high.process(0, band_low.process(0, in_l));
        out_r = band_high.process(1, band_low.process(1, in_r));
    }
};

// ---------------------------------------------------------------------------
// Immutable Atomic Control Snapshot & Atomic Ring Source Descriptor
// ---------------------------------------------------------------------------

struct LaneControlParams {
    bool active{false};
    bool muted{false};
    bool solo{false};
    bool is_vocal_sidechain{false};
    double gain_linear{1.0};
    double low_gain_linear{1.0};
    double mid_gain_linear{1.0};
    double high_gain_linear{1.0};
    double low_crossover_hz{246.0};
    double high_crossover_hz{2500.0};
    bool hpf_enabled{false};
    double hpf_hz{100.0};
    double vocal_pocket_carve_db{0.0};
    std::uint64_t lane_generation{0};
};

struct MixControlSnapshot {
    std::array<LaneControlParams, kMaxLanes> lanes{};
    bool playing{false};
    bool mono_club_check{false};
    double master_gain_linear{1.0};
    double vocal_threshold_linear{0.015848931924611134};  // -36 dBFS
    double vocal_full_linear{0.06309573444801933};        // -24 dBFS
    std::uint64_t seek_generation{0};
    std::int64_t seek_target_frame{0};
    std::uint64_t snapshot_id{0};
};

struct RingSourceView {
    int ring_idx{0};
    std::int64_t start_timeline_frame{0};
    std::uint64_t source_generation{0};
    std::uint64_t seek_generation{0};
    bool is_offline_master{false};
};

template <typename T>
struct RetiredEntry {
    T* ptr;
    std::uint64_t retire_seq;
};

// ---------------------------------------------------------------------------
// Per-Lane Pre-Allocated Real-Time State
// ---------------------------------------------------------------------------

struct alignas(kCacheLineSize) LaneSlot {
    // 8 pre-allocated (kRingsPerLane) 64-byte aligned SPSC ring buffers so rapid atomic swaps
    // + 5-10 ms crossfades always have an idle ring available with zero audio-thread allocation.
    std::array<SpscRingBuffer, kRingsPerLane> rings;

    // Atomic buffer/ring source pointer published by control/feeder thread and loaded seq_cst by RT thread.
    alignas(kCacheLineSize) std::atomic<const RingSourceView*> active_source{nullptr};

    // Bitmask of ring indices currently referenced by the audio callback (primary + fadeout).
    alignas(kCacheLineSize) std::atomic<std::uint32_t> consumer_busy_mask{1u};

    // Atomic mirror of consumer's active source generation for non-blocking producer inspection.
    alignas(kCacheLineSize) std::atomic<std::uint64_t> consumer_source_gen_atomic{0};
    std::atomic<bool> consumer_is_offline_master{false};

    // Audio-thread-exclusive state (NEVER read/written by control/feeder threads while running).
    int consumer_primary_ring{0};
    int consumer_fadeout_ring{-1};
    std::uint64_t consumer_source_gen{0};
    std::uint64_t consumer_seek_gen{0};
    std::uint64_t consumer_lane_gen{0};
    int swap_crossfade_remaining{0};
    int swap_crossfade_total{360};
    std::int64_t pending_lead_in_frames{0};
    std::int64_t pending_skip_frames{0};
    bool dsp_initialized{false};
    bool consumer_active{false};
    bool consumer_is_vocal_sidechain{false};

    VocalHighPass4 hpf;
    Isolator3BandLR4 isolator;
    VocalPocketCarveEQ pocket_carve;
    LinearSmoother lane_gain_smoother;
    LinearSmoother hpf_mix_smoother;
    LinearSmoother low_gain_smoother;
    LinearSmoother mid_gain_smoother;
    LinearSmoother high_gain_smoother;
    LinearSmoother pocket_carve_db_smoother;

    // Producer/control-side state (protected by producer_mutex, NEVER touched by RT callback!).
    std::mutex producer_mutex;
    int producer_active_ring{0};
    std::uint64_t producer_source_gen{0};
    std::vector<RetiredEntry<RingSourceView>> retired_sources;
    std::array<bool, kRingsPerLane> ring_in_retired{};
};

// ---------------------------------------------------------------------------
// Reference-Counted PortAudio Lifecycle Guard (Control Thread Only)
// ---------------------------------------------------------------------------

#if defined(__linux__)
// Silence noisy ALSA stderr probing diagnostics (e.g. "cannot find card '0'" on WSLg / PipeWire)
// strictly during Pa_Initialize(), restoring ALSA's default handler immediately afterward.
class ScopedAlsaErrorSilencer {
public:
    using AlsaErrorHandlerFn = void (*)(const char*, int, const char*, int, const char*, ...);
    using SetHandlerFn = int (*)(AlsaErrorHandlerFn);

    ScopedAlsaErrorSilencer() noexcept {
        handle_ = dlopen("libasound.so.2", RTLD_LAZY | RTLD_LOCAL);
        if (handle_ != nullptr) {
            set_handler_ =
                reinterpret_cast<SetHandlerFn>(dlsym(handle_, "snd_lib_error_set_handler"));
            if (set_handler_ != nullptr) {
                set_handler_(&noop_handler);
            }
        }
    }

    ~ScopedAlsaErrorSilencer() noexcept {
        if (set_handler_ != nullptr) {
            set_handler_(nullptr);
        }
        if (handle_ != nullptr) {
            dlclose(handle_);
        }
    }

    ScopedAlsaErrorSilencer(const ScopedAlsaErrorSilencer&) = delete;
    ScopedAlsaErrorSilencer& operator=(const ScopedAlsaErrorSilencer&) = delete;

private:
    static void noop_handler(const char*, int, const char*, int, const char*, ...) noexcept {}

    void* handle_{nullptr};
    SetHandlerFn set_handler_{nullptr};
};
#endif

class PortAudioSession {
public:
    PortAudioSession() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ref_count_ == 0) {
#if defined(__linux__)
            ScopedAlsaErrorSilencer alsa_silencer;
#endif
            const PaError err = Pa_Initialize();
            if (err != paNoError) {
                throw std::runtime_error(
                    std::string("Pa_Initialize failed: ") + Pa_GetErrorText(err)
                );
            }
        }
        ++ref_count_;
    }

    ~PortAudioSession() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ref_count_ > 0) {
            --ref_count_;
            if (ref_count_ == 0) {
                Pa_Terminate();
            }
        }
    }

    PortAudioSession(const PortAudioSession&) = delete;
    PortAudioSession& operator=(const PortAudioSession&) = delete;

private:
    static inline std::mutex mutex_{};
    static inline int ref_count_{0};
};

int host_api_priority(PaHostApiTypeId type) noexcept {
#if defined(__APPLE__)
    switch (type) {
        case paCoreAudio: return 100;
        default: return 10;
    }
#elif defined(_WIN32)
    switch (type) {
        case paASIO: return 100;
        case paWASAPI: return 90;
        case paWDMKS: return 70;
        case paDirectSound: return 40;
        case paMME: return 20;
        default: return 10;
    }
#else
    switch (type) {
        case paJACK: return 90;
        case paALSA: return 80;
        case paOSS: return 30;
        default: return 10;
    }
#endif
}

struct HostApiRecord {
    int index{0};
    int type_id{0};
    std::string name;
    int device_count{0};
    int default_output_device{-1};
    bool is_default{false};
    int low_latency_priority{0};
};

struct AudioDeviceRecord {
    int index{0};
    std::string name;
    int host_api_index{0};
    std::string host_api_name;
    int host_api_type_id{0};
    int low_latency_priority{0};
    int max_input_channels{0};
    int max_output_channels{0};
    double default_low_output_latency{0.0};
    double default_high_output_latency{0.0};
    double default_sample_rate{0.0};
    bool is_default_output{false};
};

#if defined(__linux__)
// ---------------------------------------------------------------------------
// Dynamic Linux PulseAudio / PipeWire-Pulse Backend (LGPL-2.1 via dlopen)
// ---------------------------------------------------------------------------
// Provides native zero-GIL real-time audio playback on WSLg, PipeWire-pulse,
// and PulseAudio Linux desktops where conda-forge PortAudio only builds ALSA.

struct pa_simple;

enum pa_stream_direction_t : int {
    PA_STREAM_NODIRECTION = 0,
    PA_STREAM_PLAYBACK = 1,
};

enum pa_sample_format_t : int {
    PA_SAMPLE_FLOAT32LE = 5,
    PA_SAMPLE_FLOAT32BE = 6,
};

struct pa_sample_spec {
    pa_sample_format_t format;
    std::uint32_t rate;
    std::uint8_t channels;
};

struct pa_buffer_attr {
    std::uint32_t maxlength;
    std::uint32_t tlength;
    std::uint32_t prebuf;
    std::uint32_t minreq;
    std::uint32_t fragsize;
};

class PulseSimpleApi {
public:
    using NewFn = pa_simple* (*)(
        const char* server,
        const char* name,
        pa_stream_direction_t dir,
        const char* dev,
        const char* stream_name,
        const pa_sample_spec* ss,
        const void* map,
        const pa_buffer_attr* attr,
        int* error
    );
    using WriteFn = int (*)(pa_simple* s, const void* data, std::size_t bytes, int* error);
    using DrainFn = int (*)(pa_simple* s, int* error);
    using FlushFn = int (*)(pa_simple* s, int* error);
    using FreeFn = void (*)(pa_simple* s);
    using StrerrorFn = const char* (*)(int error);

    NewFn simple_new{nullptr};
    WriteFn simple_write{nullptr};
    DrainFn simple_drain{nullptr};
    FlushFn simple_flush{nullptr};
    FreeFn simple_free{nullptr};
    StrerrorFn strerror_fn{nullptr};

    static const PulseSimpleApi& get() noexcept {
        static const PulseSimpleApi instance;
        return instance;
    }

    bool loaded() const noexcept {
        return simple_new != nullptr
            && simple_write != nullptr
            && simple_flush != nullptr
            && simple_free != nullptr;
    }

    std::string error_string(int err) const {
        if (err == -1) {
            return "PulseAudio client library (libpulse-simple.so.0) not loaded";
        }
        if (err == -2) {
            return "No PulseAudio/PipeWire server socket detected";
        }
        if (strerror_fn != nullptr && err > 0) {
            const char* msg = strerror_fn(err);
            if (msg != nullptr && msg[0] != '\0') {
                return std::string(msg);
            }
        }
        return "PulseAudio error code " + std::to_string(err);
    }

private:
    PulseSimpleApi() noexcept {
        std::vector<std::string> candidates = {
            "libpulse-simple.so.0",
            "libpulse-simple.so",
        };
        if (const char* conda_prefix = std::getenv("CONDA_PREFIX");
            conda_prefix != nullptr && conda_prefix[0] != '\0') {
            candidates.push_back(std::string(conda_prefix) + "/lib/libpulse-simple.so.0");
        }
        for (const auto& path : candidates) {
            handle_ = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (handle_ != nullptr) {
                break;
            }
        }
        if (handle_ == nullptr) {
            return;
        }
        simple_new = reinterpret_cast<NewFn>(dlsym(handle_, "pa_simple_new"));
        simple_write = reinterpret_cast<WriteFn>(dlsym(handle_, "pa_simple_write"));
        simple_drain = reinterpret_cast<DrainFn>(dlsym(handle_, "pa_simple_drain"));
        simple_flush = reinterpret_cast<FlushFn>(dlsym(handle_, "pa_simple_flush"));
        simple_free = reinterpret_cast<FreeFn>(dlsym(handle_, "pa_simple_free"));

        pulse_handle_ = dlopen("libpulse.so.0", RTLD_LAZY | RTLD_LOCAL);
        if (pulse_handle_ == nullptr) {
            if (const char* conda_prefix = std::getenv("CONDA_PREFIX");
                conda_prefix != nullptr && conda_prefix[0] != '\0') {
                const std::string p = std::string(conda_prefix) + "/lib/libpulse.so.0";
                pulse_handle_ = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
        }
        if (pulse_handle_ != nullptr) {
            strerror_fn = reinterpret_cast<StrerrorFn>(dlsym(pulse_handle_, "pa_strerror"));
        }
    }

    void* handle_{nullptr};
    void* pulse_handle_{nullptr};
};

bool path_exists_stat(const std::string& p) noexcept {
    struct stat st{};
    return stat(p.c_str(), &st) == 0;
}

std::pair<bool, std::string> detect_pulse_server() {
    if (const char* env_srv = std::getenv("PULSE_SERVER");
        env_srv != nullptr && env_srv[0] != '\0') {
        return {true, ""};
    }
    if (const char* xdg = std::getenv("XDG_RUNTIME_DIR");
        xdg != nullptr && xdg[0] != '\0') {
        if (path_exists_stat(std::string(xdg) + "/pulse/native")) {
            return {true, ""};
        }
    }
    const std::string uid_sock =
        "/run/user/" + std::to_string(static_cast<unsigned long>(geteuid())) + "/pulse/native";
    if (path_exists_stat(uid_sock)) {
        return {true, ""};
    }
    if (path_exists_stat("/mnt/wslg/PulseServer")) {
        return {true, "unix:/mnt/wslg/PulseServer"};
    }
    return {false, ""};
}

pa_simple* open_pulse_playback_stream(
    int sample_rate_hz,
    std::uint32_t frames_per_buffer,
    double target_latency_s,
    const char* stream_name,
    int* out_err
) {
    const auto& api = PulseSimpleApi::get();
    if (!api.loaded()) {
        if (out_err != nullptr) {
            *out_err = -1;
        }
        return nullptr;
    }
    const auto [has_server, server_override] = detect_pulse_server();
    if (!has_server) {
        if (out_err != nullptr) {
            *out_err = -2;
        }
        return nullptr;
    }

    pa_sample_spec spec{};
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    spec.format = PA_SAMPLE_FLOAT32BE;
#else
    spec.format = PA_SAMPLE_FLOAT32LE;
#endif
    spec.rate = static_cast<std::uint32_t>(sample_rate_hz);
    spec.channels = static_cast<std::uint8_t>(kStereoChannels);

    const double clamped_lat = std::clamp(target_latency_s, 0.010, 0.250);
    const std::uint32_t target_frames = std::max<std::uint32_t>(
        frames_per_buffer * 2u,
        static_cast<std::uint32_t>(std::llround(clamped_lat * static_cast<double>(sample_rate_hz)))
    );
    const std::uint32_t bytes_per_frame =
        static_cast<std::uint32_t>(kStereoChannels) * static_cast<std::uint32_t>(sizeof(float));
    const std::uint32_t tlength = target_frames * bytes_per_frame;
    const std::uint32_t minreq = frames_per_buffer * bytes_per_frame;

    pa_buffer_attr attr{};
    attr.maxlength = 0xFFFFFFFFu;
    attr.tlength = tlength;
    attr.prebuf = 0xFFFFFFFFu;
    attr.minreq = minreq;
    attr.fragsize = 0xFFFFFFFFu;

    const char* srv_cstr = server_override.empty() ? nullptr : server_override.c_str();
    int local_err = 0;
    pa_simple* s = api.simple_new(
        srv_cstr,
        "Mashup Studio",
        PA_STREAM_PLAYBACK,
        nullptr,
        stream_name,
        &spec,
        nullptr,
        &attr,
        &local_err
    );
    if (out_err != nullptr) {
        *out_err = local_err;
    }
    return s;
}

bool probe_pulseaudio_available() {
    const auto& api = PulseSimpleApi::get();
    if (!api.loaded()) {
        return false;
    }
    int err = 0;
    pa_simple* s = open_pulse_playback_stream(48000, 256, 0.020, "Audio Output Probe", &err);
    if (s == nullptr) {
        return false;
    }
    api.simple_free(s);
    return true;
}
#endif

std::vector<nb::dict> list_host_apis_py() {
    std::vector<HostApiRecord> records;
    {
        nb::gil_scoped_release release;
        PortAudioSession session;
        const PaHostApiIndex count = Pa_GetHostApiCount();
        bool has_pa_output_device = false;
        if (count > 0) {
            const PaHostApiIndex default_api = Pa_GetDefaultHostApi();
            records.reserve(static_cast<std::size_t>(count) + 1);
            for (PaHostApiIndex idx = 0; idx < count; ++idx) {
                const PaHostApiInfo* info = Pa_GetHostApiInfo(idx);
                if (info == nullptr) {
                    continue;
                }
                if (info->defaultOutputDevice != paNoDevice) {
                    has_pa_output_device = true;
                }
                HostApiRecord rec;
                rec.index = static_cast<int>(idx);
                rec.type_id = static_cast<int>(info->type);
                rec.name = info->name ? info->name : "";
                rec.device_count = info->deviceCount;
                rec.default_output_device = static_cast<int>(info->defaultOutputDevice);
                rec.is_default = (idx == default_api);
                rec.low_latency_priority = host_api_priority(info->type);
                records.push_back(std::move(rec));
            }
        }
#if defined(__linux__)
        if (probe_pulseaudio_available()) {
            HostApiRecord pulse_rec;
            pulse_rec.index = (count > 0) ? static_cast<int>(count) : 0;
            pulse_rec.type_id = kPulseAudioHostApiTypeId;
            pulse_rec.name = "PulseAudio / PipeWire";
            pulse_rec.device_count = 1;
            pulse_rec.default_output_device = kPulseAudioDeviceIndex;
            pulse_rec.is_default = !has_pa_output_device;
            pulse_rec.low_latency_priority = kPulseAudioHostPriority;
            records.push_back(std::move(pulse_rec));
        }
#else
        (void)has_pa_output_device;
#endif
    }

    std::vector<nb::dict> result;
    result.reserve(records.size());
    for (const auto& rec : records) {
        nb::dict item;
        item["index"] = rec.index;
        item["type_id"] = rec.type_id;
        item["name"] = rec.name;
        item["device_count"] = rec.device_count;
        item["default_output_device"] = rec.default_output_device;
        item["is_default"] = rec.is_default;
        item["low_latency_priority"] = rec.low_latency_priority;
        result.push_back(std::move(item));
    }
    return result;
}

std::vector<nb::dict> list_audio_devices_py() {
    std::vector<AudioDeviceRecord> records;
    {
        nb::gil_scoped_release release;
        PortAudioSession session;
        const PaDeviceIndex count = Pa_GetDeviceCount();
        const PaHostApiIndex api_count = Pa_GetHostApiCount();
        bool has_pa_default_stereo_output = false;
        if (count > 0) {
            const PaDeviceIndex default_out = Pa_GetDefaultOutputDevice();
            records.reserve(static_cast<std::size_t>(count) + 1);
            for (PaDeviceIndex idx = 0; idx < count; ++idx) {
                const PaDeviceInfo* info = Pa_GetDeviceInfo(idx);
                if (info == nullptr) {
                    continue;
                }
                const PaHostApiInfo* api_info = Pa_GetHostApiInfo(info->hostApi);
                const bool is_def = (idx == default_out);
                if (is_def && info->maxOutputChannels >= kStereoChannels) {
                    has_pa_default_stereo_output = true;
                }
                AudioDeviceRecord rec;
                rec.index = static_cast<int>(idx);
                rec.name = info->name ? info->name : "";
                rec.host_api_index = static_cast<int>(info->hostApi);
                rec.host_api_name = (api_info && api_info->name) ? api_info->name : "";
                rec.host_api_type_id = api_info ? static_cast<int>(api_info->type) : 0;
                rec.low_latency_priority = api_info ? host_api_priority(api_info->type) : 0;
                rec.max_input_channels = info->maxInputChannels;
                rec.max_output_channels = info->maxOutputChannels;
                rec.default_low_output_latency = info->defaultLowOutputLatency;
                rec.default_high_output_latency = info->defaultHighOutputLatency;
                rec.default_sample_rate = info->defaultSampleRate;
                rec.is_default_output = is_def;
                records.push_back(std::move(rec));
            }
        }
#if defined(__linux__)
        if (probe_pulseaudio_available()) {
            AudioDeviceRecord pulse_dev;
            pulse_dev.index = kPulseAudioDeviceIndex;
            pulse_dev.name = "System Default Output";
            pulse_dev.host_api_index = (api_count > 0) ? static_cast<int>(api_count) : 0;
            pulse_dev.host_api_name = "PulseAudio / PipeWire";
            pulse_dev.host_api_type_id = kPulseAudioHostApiTypeId;
            pulse_dev.low_latency_priority = kPulseAudioHostPriority;
            pulse_dev.max_input_channels = 0;
            pulse_dev.max_output_channels = kStereoChannels;
            pulse_dev.default_low_output_latency = 0.020;
            pulse_dev.default_high_output_latency = 0.060;
            pulse_dev.default_sample_rate = 48000.0;
            pulse_dev.is_default_output = !has_pa_default_stereo_output;
            records.push_back(std::move(pulse_dev));
        }
#else
        (void)api_count;
        (void)has_pa_default_stereo_output;
#endif
    }

    std::vector<nb::dict> result;
    result.reserve(records.size());
    for (const auto& rec : records) {
        nb::dict item;
        item["index"] = rec.index;
        item["name"] = rec.name;
        item["host_api_index"] = rec.host_api_index;
        item["host_api_name"] = rec.host_api_name;
        item["host_api_type_id"] = rec.host_api_type_id;
        item["low_latency_priority"] = rec.low_latency_priority;
        item["max_input_channels"] = rec.max_input_channels;
        item["max_output_channels"] = rec.max_output_channels;
        item["default_low_output_latency"] = rec.default_low_output_latency;
        item["default_high_output_latency"] = rec.default_high_output_latency;
        item["default_sample_rate"] = rec.default_sample_rate;
        item["is_default_output"] = rec.is_default_output;
        result.push_back(std::move(item));
    }
    return result;
}

// ---------------------------------------------------------------------------
// Real-Time Mixing Engine
// ---------------------------------------------------------------------------

class RealtimeMixerEngine {
public:
    RealtimeMixerEngine(
        int sample_rate_hz = 48000,
        std::uint64_t ring_buffer_frames = 4096,
        double smoothing_ms = 7.5,
        int max_lanes = 32
    )
        : sample_rate_hz_(sample_rate_hz),
          ring_buffer_frames_(ring_buffer_frames),
          smoothing_ms_(smoothing_ms),
          max_lanes_(max_lanes),
          capture_ring_(65536) {
        if (sample_rate_hz != 44100 && sample_rate_hz != 48000) {
            throw std::invalid_argument(
                "sample_rate_hz must be 44100 or 48000, got " + std::to_string(sample_rate_hz) + "."
            );
        }
        if (!is_power_of_two(ring_buffer_frames) || ring_buffer_frames < kMinRingFrames
            || ring_buffer_frames > kMaxRingFrames) {
            throw std::invalid_argument(
                "ring_buffer_frames must be a power of two in [64, 4194304], got "
                + std::to_string(ring_buffer_frames) + "."
            );
        }
        require_finite(smoothing_ms, "smoothing_ms");
        if (smoothing_ms < 5.0 || smoothing_ms > 10.0) {
            throw std::invalid_argument(
                "smoothing_ms must be in [5.0, 10.0], got " + std::to_string(smoothing_ms) + "."
            );
        }
        if (max_lanes < 1 || max_lanes > kMaxLanes) {
            throw std::invalid_argument(
                "max_lanes must be in [1, " + std::to_string(kMaxLanes) + "], got "
                + std::to_string(max_lanes) + "."
            );
        }

        smooth_samples_ = std::max(
            1, static_cast<int>(std::llround(smoothing_ms * static_cast<double>(sample_rate_hz) / 1000.0))
        );

        // Vocal envelope follower constants: 5 ms attack, 80 ms release
        vocal_attack_coeff_ = 1.0 - std::exp(-1.0 / (0.005 * static_cast<double>(sample_rate_hz)));
        vocal_release_coeff_ = 1.0 - std::exp(-1.0 / (0.080 * static_cast<double>(sample_rate_hz)));

        // Pre-allocate all lane ring buffers and initialize DSP states BEFORE any stream runs.
        lanes_ = std::make_unique<LaneSlot[]>(static_cast<std::size_t>(max_lanes_));
        try {
            for (int i = 0; i < max_lanes_; ++i) {
                LaneSlot& slot = lanes_[i];
                for (int r = 0; r < kRingsPerLane; ++r) {
                    slot.rings[r].init(ring_buffer_frames_);
                    slot.ring_in_retired[r] = false;
                }
                slot.swap_crossfade_total = smooth_samples_;
                slot.lane_gain_smoother.configure(smooth_samples_, 0.0);
                slot.hpf_mix_smoother.configure(smooth_samples_, 0.0);
                slot.low_gain_smoother.configure(smooth_samples_, 1.0);
                slot.mid_gain_smoother.configure(smooth_samples_, 1.0);
                slot.high_gain_smoother.configure(smooth_samples_, 1.0);
                slot.pocket_carve_db_smoother.configure(smooth_samples_, 0.0);
                slot.pocket_carve.configure(static_cast<double>(sample_rate_hz_));
                slot.isolator.update_if_changed(static_cast<double>(sample_rate_hz_), 246.0, 2500.0);
                slot.hpf.update_if_changed(static_cast<double>(sample_rate_hz_), 100.0);

                auto* initial_src = new RingSourceView{0, 0, 0, 0, false};
                slot.active_source.store(initial_src, std::memory_order_release);
                slot.consumer_busy_mask.store(1u, std::memory_order_release);
            }

            master_gain_smoother_.configure(smooth_samples_, 0.0);
            mono_blend_smoother_.configure(smooth_samples_, 0.0);

            auto* initial_snap = new MixControlSnapshot();
            initial_snap->snapshot_id = 1;
            staged_snapshot_ = *initial_snap;
            control_snapshot_.store(initial_snap, std::memory_order_release);
        } catch (...) {
            for (int i = 0; i < max_lanes_; ++i) {
                const RingSourceView* cur_src =
                    lanes_[i].active_source.exchange(nullptr, std::memory_order_acq_rel);
                delete cur_src;
            }
            const MixControlSnapshot* cur_snap =
                control_snapshot_.exchange(nullptr, std::memory_order_acq_rel);
            delete cur_snap;
            throw;
        }
    }

    ~RealtimeMixerEngine() {
        try {
            stop_headless_stream_nogil();
        } catch (...) {
        }
        try {
            stop_stream_nogil();
        } catch (...) {
        }

        // Stream is stopped; no audio callback can execute anymore. Free active & retired memory.
        for (int i = 0; i < max_lanes_; ++i) {
            LaneSlot& slot = lanes_[i];
            const RingSourceView* cur_src = slot.active_source.exchange(nullptr, std::memory_order_acq_rel);
            delete cur_src;
            for (auto& entry : slot.retired_sources) {
                delete entry.ptr;
            }
            slot.retired_sources.clear();
        }

        const MixControlSnapshot* cur_snap =
            control_snapshot_.exchange(nullptr, std::memory_order_acq_rel);
        delete cur_snap;
        for (auto& entry : retired_snapshots_) {
            delete entry.ptr;
        }
        retired_snapshots_.clear();
    }

    RealtimeMixerEngine(const RealtimeMixerEngine&) = delete;
    RealtimeMixerEngine& operator=(const RealtimeMixerEngine&) = delete;

    // -----------------------------------------------------------------------
    // Control-Plane Configuration (Control Thread Only; Publishes Atomically)
    // -----------------------------------------------------------------------

    void configure_lane(
        int lane_index,
        bool active,
        double gain_db,
        bool muted,
        bool solo,
        bool is_vocal_sidechain,
        double low_gain_db,
        double mid_gain_db,
        double high_gain_db,
        bool low_kill,
        bool mid_kill,
        bool high_kill,
        double low_crossover_hz,
        double high_crossover_hz,
        bool hpf_enabled,
        double hpf_hz,
        double vocal_pocket_carve_db,
        bool reset_dsp = false
    ) {
        validate_lane_index(lane_index);
        require_finite(gain_db, "gain_db");
        require_finite(low_gain_db, "low_gain_db");
        require_finite(mid_gain_db, "mid_gain_db");
        require_finite(high_gain_db, "high_gain_db");
        require_finite(low_crossover_hz, "low_crossover_hz");
        require_finite(high_crossover_hz, "high_crossover_hz");
        require_finite(hpf_hz, "hpf_hz");
        require_finite(vocal_pocket_carve_db, "vocal_pocket_carve_db");

        if (gain_db < -96.0 || gain_db > 12.0) {
            throw std::invalid_argument("gain_db must be in [-96.0, 12.0].");
        }
        if (low_gain_db < -96.0 || low_gain_db > 12.0 || mid_gain_db < -96.0 || mid_gain_db > 12.0
            || high_gain_db < -96.0 || high_gain_db > 12.0) {
            throw std::invalid_argument("Isolator band gains must be in [-96.0, 12.0] dB.");
        }
        if (!(20.0 <= low_crossover_hz && low_crossover_hz < high_crossover_hz && high_crossover_hz <= 20000.0)) {
            throw std::invalid_argument("Isolator crossovers must satisfy 20 <= low < high <= 20000.");
        }
        if (hpf_hz < 20.0 || hpf_hz > 1000.0) {
            throw std::invalid_argument("hpf_hz must be in [20.0, 1000.0].");
        }
        if (vocal_pocket_carve_db < -12.0 || vocal_pocket_carve_db > 0.0) {
            throw std::invalid_argument("vocal_pocket_carve_db must be in [-12.0, 0.0].");
        }

        std::lock_guard<std::mutex> lock(control_mutex_);
        LaneControlParams& lp = staged_snapshot_.lanes[static_cast<std::size_t>(lane_index)];
        const bool newly_activated = (!lp.active && active) || reset_dsp;
        lp.active = active;
        lp.muted = muted;
        lp.solo = solo;
        lp.is_vocal_sidechain = is_vocal_sidechain;
        lp.gain_linear = db_to_linear(gain_db, false);
        lp.low_gain_linear = db_to_linear(low_gain_db, low_kill);
        lp.mid_gain_linear = db_to_linear(mid_gain_db, mid_kill);
        lp.high_gain_linear = db_to_linear(high_gain_db, high_kill);
        lp.low_crossover_hz = low_crossover_hz;
        lp.high_crossover_hz = high_crossover_hz;
        lp.hpf_enabled = hpf_enabled;
        lp.hpf_hz = hpf_hz;
        lp.vocal_pocket_carve_db = vocal_pocket_carve_db;
        if (newly_activated) {
            lp.lane_generation += 1;
        }
        publish_snapshot_locked();
    }

    void set_playing(bool playing) {
        std::lock_guard<std::mutex> lock(control_mutex_);
        staged_snapshot_.playing = playing;
        publish_snapshot_locked();
    }

    void set_mono_club_check(bool enabled) {
        std::lock_guard<std::mutex> lock(control_mutex_);
        staged_snapshot_.mono_club_check = enabled;
        publish_snapshot_locked();
    }

    void set_master_gain_db(double gain_db) {
        require_finite(gain_db, "master_gain_db");
        if (gain_db < -96.0 || gain_db > 12.0) {
            throw std::invalid_argument("master_gain_db must be in [-96.0, 12.0].");
        }
        std::lock_guard<std::mutex> lock(control_mutex_);
        staged_snapshot_.master_gain_linear = db_to_linear(gain_db, false);
        publish_snapshot_locked();
    }

    void set_vocal_pocket_thresholds_db(double threshold_db, double full_db) {
        require_finite(threshold_db, "threshold_db");
        require_finite(full_db, "full_db");
        if (!(threshold_db < full_db && threshold_db >= -80.0 && full_db <= 0.0)) {
            throw std::invalid_argument(
                "Thresholds must satisfy -80.0 <= threshold_db < full_db <= 0.0."
            );
        }
        std::lock_guard<std::mutex> lock(control_mutex_);
        staged_snapshot_.vocal_threshold_linear = std::pow(10.0, threshold_db / 20.0);
        staged_snapshot_.vocal_full_linear = std::pow(10.0, full_db / 20.0);
        publish_snapshot_locked();
    }

    void seek(std::int64_t timeline_frame) {
        if (timeline_frame < 0) {
            throw std::invalid_argument("timeline_frame must be >= 0.");
        }
        std::lock_guard<std::mutex> lock(control_mutex_);
        staged_snapshot_.seek_generation += 1;
        staged_snapshot_.seek_target_frame = timeline_frame;
        latest_seek_gen_.store(staged_snapshot_.seek_generation, std::memory_order_release);
        publish_snapshot_locked();
    }

    std::uint64_t seek_generation() const noexcept {
        return latest_seek_gen_.load(std::memory_order_acquire);
    }

    // -----------------------------------------------------------------------
    // Producer-Side Ring Buffer Push & Atomic Ring Source Pointer Swap
    // -----------------------------------------------------------------------

    std::size_t push_lane_frames(int lane_index, const AudioInputArray& audio) {
        validate_lane_index(lane_index);
        if (audio.ndim() != 2 || audio.shape(1) != static_cast<std::size_t>(kStereoChannels)) {
            throw std::invalid_argument(
                "push_lane_frames expects a 2D C-contiguous (frames, 2) float32 array."
            );
        }
        const float* ptr = audio.data();
        const std::size_t frames = audio.shape(0);
        nb::gil_scoped_release release;
        validate_finite_stereo(ptr, frames);
        LaneSlot& slot = lanes_[lane_index];
        std::lock_guard<std::mutex> lock(slot.producer_mutex);
        return slot.rings[static_cast<std::size_t>(slot.producer_active_ring)].write_frames(ptr, frames);
    }

    // Atomically swap a lane's active SPSC ring buffer pointer to a freshly pre-filled standby ring
    // (used when background offline renders complete or on seek), guaranteeing sample-exact alignment
    // and a 5-10 ms click-free crossfade on the audio thread with zero locks or allocations.
    // Returns (swapped, frames_prefilled, new_source_generation).
    std::tuple<bool, std::size_t, std::uint64_t> swap_lane_ring_source(
        int lane_index,
        const AudioInputArray& prefill_audio,
        std::int64_t start_timeline_frame,
        bool is_offline_master = true,
        std::optional<std::uint64_t> expected_seek_generation = std::nullopt
    ) {
        validate_lane_index(lane_index);
        if (prefill_audio.ndim() != 2
            || prefill_audio.shape(1) != static_cast<std::size_t>(kStereoChannels)) {
            throw std::invalid_argument(
                "swap_lane_ring_source expects a 2D C-contiguous (frames, 2) float32 array."
            );
        }
        if (start_timeline_frame < 0) {
            throw std::invalid_argument("start_timeline_frame must be >= 0.");
        }

        const float* ptr = prefill_audio.data();
        const std::size_t frames = prefill_audio.shape(0);

        nb::gil_scoped_release release;
        validate_finite_stereo(ptr, frames);
        LaneSlot& slot = lanes_[lane_index];
        std::lock_guard<std::mutex> lock(slot.producer_mutex);

        const std::uint64_t current_seek_gen = latest_seek_gen_.load(std::memory_order_acquire);
        if (expected_seek_generation.has_value()
            && *expected_seek_generation != current_seek_gen) {
            return std::make_tuple(false, static_cast<std::size_t>(0), slot.producer_source_gen);
        }
        const std::uint64_t tag_seek_gen = expected_seek_generation.value_or(current_seek_gen);

        reclaim_lane_sources_locked(slot);

        const std::uint32_t consumer_mask =
            slot.consumer_busy_mask.load(std::memory_order_acquire);

        int free_ring = -1;
        for (int r = 0; r < kRingsPerLane; ++r) {
            if (r == slot.producer_active_ring) {
                continue;
            }
            if ((consumer_mask & (1u << r)) != 0u) {
                continue;
            }
            if (slot.ring_in_retired[static_cast<std::size_t>(r)]) {
                continue;
            }
            free_ring = r;
            break;
        }

        if (free_ring < 0) {
            return std::make_tuple(false, static_cast<std::size_t>(0), slot.producer_source_gen);
        }

        SpscRingBuffer& target_ring = slot.rings[static_cast<std::size_t>(free_ring)];
        target_ring.reset_idle();
        const std::size_t written = target_ring.write_frames(ptr, frames);

        const std::uint64_t next_gen = slot.producer_source_gen + 1;
        auto* next_view = new RingSourceView{
            free_ring,
            start_timeline_frame,
            next_gen,
            tag_seek_gen,
            is_offline_master,
        };

        // Atomic pointer swap with seq_cst paired against callback_seq_ for RCU reclamation.
        const RingSourceView* old_view =
            slot.active_source.exchange(next_view, std::memory_order_seq_cst);
        const std::uint64_t obs_seq = callback_seq_.load(std::memory_order_seq_cst);

        slot.producer_active_ring = free_ring;
        slot.producer_source_gen = next_gen;
        ring_swap_count_.fetch_add(1, std::memory_order_relaxed);

        if (old_view != nullptr) {
            slot.ring_in_retired[static_cast<std::size_t>(old_view->ring_idx)] = true;
            slot.retired_sources.push_back(
                RetiredEntry<RingSourceView>{const_cast<RingSourceView*>(old_view), obs_seq}
            );
            reclaim_lane_sources_locked(slot);
        }

        return std::make_tuple(true, written, next_gen);
    }

    std::uint64_t lane_available_read(int lane_index) const {
        validate_lane_index(lane_index);
        LaneSlot& slot = lanes_[lane_index];
        std::lock_guard<std::mutex> lock(slot.producer_mutex);
        return slot.rings[static_cast<std::size_t>(slot.producer_active_ring)].available_read();
    }

    std::uint64_t lane_available_write(int lane_index) const {
        validate_lane_index(lane_index);
        LaneSlot& slot = lanes_[lane_index];
        std::lock_guard<std::mutex> lock(slot.producer_mutex);
        return slot.rings[static_cast<std::size_t>(slot.producer_active_ring)].available_write();
    }

    nb::dict lane_source_info(int lane_index) const {
        validate_lane_index(lane_index);
        LaneSlot& slot = lanes_[lane_index];
        int prod_ring = 0;
        std::uint64_t prod_gen = 0;
        std::uint64_t avail_r = 0;
        std::uint64_t avail_w = 0;
        {
            std::lock_guard<std::mutex> lock(slot.producer_mutex);
            prod_ring = slot.producer_active_ring;
            prod_gen = slot.producer_source_gen;
            avail_r = slot.rings[static_cast<std::size_t>(prod_ring)].available_read();
            avail_w = slot.rings[static_cast<std::size_t>(prod_ring)].available_write();
        }
        nb::dict info;
        info["producer_active_ring"] = prod_ring;
        info["producer_source_generation"] = prod_gen;
        info["consumer_source_generation"] =
            slot.consumer_source_gen_atomic.load(std::memory_order_acquire);
        info["consumer_is_offline_master"] =
            slot.consumer_is_offline_master.load(std::memory_order_acquire);
        info["available_read"] = avail_r;
        info["available_write"] = avail_w;
        info["consumer_busy_mask"] = slot.consumer_busy_mask.load(std::memory_order_acquire);
        return info;
    }

    // -----------------------------------------------------------------------
    // PortAudio Hardware Output Stream Lifecycle
    // -----------------------------------------------------------------------

    void start_stream(
        std::optional<int> device_index = std::nullopt,
        std::uint32_t frames_per_buffer = 256,
        std::optional<double> suggested_latency = std::nullopt
    ) {
        if (frames_per_buffer < 16 || frames_per_buffer > kMaxCallbackFrames) {
            throw std::invalid_argument(
                "frames_per_buffer must be in [16, " + std::to_string(kMaxCallbackFrames) + "]."
            );
        }
        if (suggested_latency.has_value()) {
            require_finite(*suggested_latency, "suggested_latency");
            if (*suggested_latency <= 0.0 || *suggested_latency > 2.0) {
                throw std::invalid_argument("suggested_latency must be in (0.0, 2.0] seconds.");
            }
        }

        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(stream_mutex_);
        if (pa_stream_ != nullptr
            || pulse_running_.load(std::memory_order_acquire)
            || headless_running_.load(std::memory_order_acquire)) {
            throw std::runtime_error("An audio or headless stream is already active.");
        }
#if defined(__linux__)
        if (pulse_thread_.joinable()) {
            pulse_stop_requested_.store(true, std::memory_order_release);
            pulse_thread_.join();
        }

        const bool explicit_pulse =
            device_index.has_value() && (*device_index == kPulseAudioDeviceIndex);
        if (explicit_pulse) {
            start_pulse_stream_locked(frames_per_buffer, suggested_latency);
            return;
        }
#endif

        auto session = std::make_unique<PortAudioSession>();
#if defined(__linux__)
        // Align default output selection with list_audio_devices_py() host priority:
        // prefer PulseAudio/PipeWire (priority 85) unless a higher-priority PortAudio host API
        // (i.e. JACK, priority 90) provides a default stereo output.
        if (!device_index.has_value()
            && highest_portaudio_stereo_host_priority() <= kPulseAudioHostPriority
            && probe_pulseaudio_available()) {
            session.reset();
            start_pulse_stream_locked(frames_per_buffer, suggested_latency);
            return;
        }
#endif
        const PaDeviceIndex chosen_device = select_output_device(device_index);
        const PaDeviceInfo* dev_info = Pa_GetDeviceInfo(chosen_device);
        if (dev_info == nullptr || dev_info->maxOutputChannels < kStereoChannels) {
            throw std::runtime_error("Selected PortAudio output device does not support stereo output.");
        }

        PaStreamParameters out_params{};
        out_params.device = chosen_device;
        out_params.channelCount = kStereoChannels;
        out_params.sampleFormat = paFloat32;
        out_params.suggestedLatency =
            suggested_latency.value_or(dev_info->defaultLowOutputLatency);
        out_params.hostApiSpecificStreamInfo = nullptr;

        PaStream* raw_stream = nullptr;
        PaError err = paInternalError;
        bool stream_started = false;

#if MASHUP_RT_HAS_WIN_WASAPI
        const PaHostApiInfo* api_info = Pa_GetHostApiInfo(dev_info->hostApi);
        PaWasapiStreamInfo wasapi_info{};
        if (api_info != nullptr && api_info->type == paWASAPI) {
            // Attempt WASAPI Exclusive mode first to bypass 15-40 ms OS mixer latency,
            // falling back cleanly to shared mode if either Pa_OpenStream or Pa_StartStream fails.
            wasapi_info.size = static_cast<unsigned long>(sizeof(PaWasapiStreamInfo));
            wasapi_info.hostApiType = paWASAPI;
            wasapi_info.version = 1UL;
            wasapi_info.flags = static_cast<unsigned long>(paWinWasapiExclusive);
            out_params.hostApiSpecificStreamInfo = &wasapi_info;
            err = Pa_OpenStream(
                &raw_stream,
                nullptr,
                &out_params,
                static_cast<double>(sample_rate_hz_),
                static_cast<unsigned long>(frames_per_buffer),
                paNoFlag,
                &RealtimeMixerEngine::pa_stream_callback,
                this
            );
            if (err == paNoError && raw_stream != nullptr) {
                err = Pa_StartStream(raw_stream);
                if (err == paNoError) {
                    stream_started = true;
                } else {
                    Pa_CloseStream(raw_stream);
                    raw_stream = nullptr;
                    out_params.hostApiSpecificStreamInfo = nullptr;
                }
            } else {
                if (raw_stream != nullptr) {
                    Pa_CloseStream(raw_stream);
                    raw_stream = nullptr;
                }
                out_params.hostApiSpecificStreamInfo = nullptr;
            }
        }
#endif

        if (!stream_started) {
            out_params.hostApiSpecificStreamInfo = nullptr;
            err = Pa_OpenStream(
                &raw_stream,
                nullptr,
                &out_params,
                static_cast<double>(sample_rate_hz_),
                static_cast<unsigned long>(frames_per_buffer),
                paNoFlag,
                &RealtimeMixerEngine::pa_stream_callback,
                this
            );
            if (err != paNoError || raw_stream == nullptr) {
                if (raw_stream != nullptr) {
                    Pa_CloseStream(raw_stream);
                    raw_stream = nullptr;
                }
#if defined(__linux__)
                if (!device_index.has_value() && probe_pulseaudio_available()) {
                    session.reset();
                    start_pulse_stream_locked(frames_per_buffer, suggested_latency);
                    return;
                }
#endif
                throw std::runtime_error(
                    std::string("Pa_OpenStream failed: ") + Pa_GetErrorText(err)
                );
            }

            err = Pa_StartStream(raw_stream);
            if (err != paNoError) {
                Pa_CloseStream(raw_stream);
                raw_stream = nullptr;
#if defined(__linux__)
                if (!device_index.has_value() && probe_pulseaudio_available()) {
                    session.reset();
                    start_pulse_stream_locked(frames_per_buffer, suggested_latency);
                    return;
                }
#endif
                throw std::runtime_error(
                    std::string("Pa_StartStream failed: ") + Pa_GetErrorText(err)
                );
            }
        }

        pa_session_ = std::move(session);
        pa_stream_ = raw_stream;
    }

    void stop_stream() {
        nb::gil_scoped_release release;
        stop_stream_nogil();
    }

    bool is_stream_active() const {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(stream_mutex_);
        return (pa_stream_ != nullptr && Pa_IsStreamActive(pa_stream_) == 1)
            || pulse_running_.load(std::memory_order_acquire);
    }

    // -----------------------------------------------------------------------
    // Headless Callback Execution (Invokes the EXACT PortAudio Callback Path!)
    // -----------------------------------------------------------------------

    AudioOutputArray render_callback_block(std::size_t frames) {
        if (frames > (1ULL << 24)) {
            throw std::invalid_argument("render_callback_block frames exceeds maximum limit.");
        }

        auto out = std::make_unique<float[]>(frames * kStereoChannels);
        {
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(stream_mutex_);
            if (pa_stream_ != nullptr
                || pulse_running_.load(std::memory_order_acquire)
                || headless_running_.load(std::memory_order_acquire)) {
                throw std::runtime_error(
                    "Cannot call render_callback_block while an audio or headless stream is active."
                );
            }
            if (frames == 0) {
                // Still return empty stereo array after verifying no stream conflict
            } else {
                std::size_t done = 0;
                while (done < frames) {
                    const std::uint32_t chunk = static_cast<std::uint32_t>(
                        std::min<std::size_t>(kMaxCallbackFrames, frames - done)
                    );
                    pa_stream_callback(
                        nullptr,
                        out.get() + done * kStereoChannels,
                        chunk,
                        nullptr,
                        0,
                        this
                    );
                    done += chunk;
                }
            }
        }
        reclaim_all();
        return wrap_stereo_output(std::move(out), frames);
    }

    // Launches a pure C++ thread (NEVER attaches to Python, NEVER touches GIL) that drives
    // the exact pa_stream_callback function for headless concurrency and zero-GIL verification.
    void start_headless_stream(
        std::uint32_t frames_per_buffer = 256,
        bool realtime_pacing = false,
        bool capture_output = true
    ) {
        if (frames_per_buffer < 16 || frames_per_buffer > kMaxCallbackFrames) {
            throw std::invalid_argument(
                "frames_per_buffer must be in [16, " + std::to_string(kMaxCallbackFrames) + "]."
            );
        }

        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(stream_mutex_);
        if (pa_stream_ != nullptr
            || pulse_running_.load(std::memory_order_acquire)
            || headless_running_.load(std::memory_order_acquire)) {
            throw std::runtime_error("An audio or headless stream is already active.");
        }

        {
            std::lock_guard<std::mutex> cap_lock(capture_read_mutex_);
            capture_ring_.reset_idle();
        }
        headless_stop_requested_.store(false, std::memory_order_release);
        headless_running_.store(true, std::memory_order_release);

        try {
            headless_thread_ = std::thread([this, frames_per_buffer, realtime_pacing, capture_output]() {
                std::vector<float> block_buf(
                    static_cast<std::size_t>(frames_per_buffer) * kStereoChannels, 0.0f
                );
                const auto period = std::chrono::nanoseconds(
                    static_cast<std::int64_t>(
                        (static_cast<double>(frames_per_buffer) * 1e9)
                        / static_cast<double>(sample_rate_hz_)
                    )
                );
                auto next_wakeup = std::chrono::steady_clock::now();

                while (!headless_stop_requested_.load(std::memory_order_acquire)) {
                    pa_stream_callback(
                        nullptr,
                        block_buf.data(),
                        frames_per_buffer,
                        nullptr,
                        0,
                        this
                    );
                    if (capture_output) {
                        capture_ring_.write_frames(block_buf.data(), frames_per_buffer);
                    }
                    if (realtime_pacing) {
                        next_wakeup += period;
                        const auto now = std::chrono::steady_clock::now();
                        if (next_wakeup < now) {
                            next_wakeup = now;
                        } else {
                            std::this_thread::sleep_until(next_wakeup);
                        }
                    } else {
                        std::this_thread::yield();
                    }
                }
                headless_running_.store(false, std::memory_order_release);
            });
        } catch (...) {
            headless_running_.store(false, std::memory_order_release);
            throw;
        }
    }

    void stop_headless_stream() {
        nb::gil_scoped_release release;
        stop_headless_stream_nogil();
    }

    bool is_headless_running() const noexcept {
        return headless_running_.load(std::memory_order_acquire);
    }

    AudioOutputArray read_headless_capture(std::size_t max_frames) {
        const std::size_t capped = std::min<std::size_t>(
            max_frames, static_cast<std::size_t>(capture_ring_.capacity)
        );
        auto out = std::make_unique<float[]>(capped * kStereoChannels);
        std::size_t got = 0;
        {
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> cap_lock(capture_read_mutex_);
            got = capture_ring_.read_frames(out.get(), capped);
        }
        if (got < capped) {
            auto trimmed = std::make_unique<float[]>(got * kStereoChannels);
            if (got > 0) {
                std::memcpy(trimmed.get(), out.get(), got * kStereoChannels * sizeof(float));
            }
            return wrap_stereo_output(std::move(trimmed), got);
        }
        return wrap_stereo_output(std::move(out), got);
    }

    // -----------------------------------------------------------------------
    // Telemetry & Introspection
    // -----------------------------------------------------------------------

    int sample_rate_hz() const noexcept { return sample_rate_hz_; }
    std::uint64_t ring_buffer_frames() const noexcept { return ring_buffer_frames_; }
    double smoothing_ms() const noexcept { return smoothing_ms_; }
    int smooth_samples() const noexcept { return smooth_samples_; }
    int max_lanes() const noexcept { return max_lanes_; }

    nb::dict telemetry() const {
        std::int64_t effective_playhead = 0;
        std::uint64_t seek_gen = 0;
        {
            std::lock_guard<std::mutex> lock(control_mutex_);
            seek_gen = staged_snapshot_.seek_generation;
            const std::uint64_t applied_gen = applied_seek_gen_.load(std::memory_order_acquire);
            if (applied_gen < seek_gen) {
                effective_playhead = staged_snapshot_.seek_target_frame;
            } else {
                effective_playhead = playhead_frame_.load(std::memory_order_acquire);
            }
        }

        nb::dict d;
        d["playhead_frame"] = effective_playhead;
        d["seek_generation"] = seek_gen;
        d["callback_count"] = callback_count_.load(std::memory_order_acquire);
        d["underrun_count"] = underrun_count_.load(std::memory_order_acquire);
        d["xrun_count"] = xrun_count_.load(std::memory_order_acquire);
        d["ftz_daz_active"] = last_ftz_daz_active_.load(std::memory_order_acquire);
        d["vocal_presence"] = vocal_presence_meter_.load(std::memory_order_acquire);
        d["ring_swap_count"] = ring_swap_count_.load(std::memory_order_acquire);
        d["completed_ring_swaps"] = completed_ring_swaps_.load(std::memory_order_acquire);
        d["snapshot_swap_count"] = snapshot_swap_count_.load(std::memory_order_acquire);
        d["reclaimed_count"] = reclaimed_count_.load(std::memory_order_acquire);
        d["smooth_samples"] = smooth_samples_;
        return d;
    }

    nb::dict ring_layout_info() const {
        nb::dict info;
        info["alignment"] = static_cast<std::size_t>(alignof(SpscRingBuffer));
        info["lane_alignment"] = static_cast<std::size_t>(alignof(LaneSlot));
        info["write_index_offset"] = static_cast<std::size_t>(offsetof(SpscRingBuffer, write_index));
        info["read_index_offset"] = static_cast<std::size_t>(offsetof(SpscRingBuffer, read_index));
        info["capacity_offset"] = static_cast<std::size_t>(offsetof(SpscRingBuffer, capacity));
        info["write_index_addr"] =
            reinterpret_cast<std::uintptr_t>(&lanes_[0].rings[0].write_index);
        info["read_index_addr"] =
            reinterpret_cast<std::uintptr_t>(&lanes_[0].rings[0].read_index);
        info["lock_free"] = kAllRtAtomicsLockFree;
        return info;
    }

private:
#if defined(__linux__)
    void start_pulse_stream_locked(
        std::uint32_t frames_per_buffer,
        std::optional<double> suggested_latency
    ) {
        const auto& api = PulseSimpleApi::get();
        if (!api.loaded()) {
            throw std::runtime_error(
                "PulseAudio client library (libpulse-simple.so.0) is unavailable on this host."
            );
        }
        int pa_err = 0;
        pa_simple* stream = open_pulse_playback_stream(
            sample_rate_hz_,
            frames_per_buffer,
            suggested_latency.value_or(0.020),
            "Master Output",
            &pa_err
        );
        if (stream == nullptr) {
            throw std::runtime_error(
                "Failed to open PulseAudio output stream: " + api.error_string(pa_err)
            );
        }

        pulse_stop_requested_.store(false, std::memory_order_release);
        pulse_running_.store(true, std::memory_order_release);
        try {
            pulse_thread_ = std::thread([this, stream, frames_per_buffer]() {
                const auto& pa_api = PulseSimpleApi::get();
                std::vector<float> block_buf(
                    static_cast<std::size_t>(frames_per_buffer) * kStereoChannels, 0.0f
                );
                const std::size_t block_bytes = block_buf.size() * sizeof(float);
                int write_err = 0;
                while (!pulse_stop_requested_.load(std::memory_order_acquire)) {
                    pa_stream_callback(
                        nullptr,
                        block_buf.data(),
                        frames_per_buffer,
                        nullptr,
                        0,
                        this
                    );
                    if (pa_api.simple_write(stream, block_buf.data(), block_bytes, &write_err) < 0) {
                        break;
                    }
                }
                int flush_err = 0;
                pa_api.simple_flush(stream, &flush_err);
                pa_api.simple_free(stream);
                pulse_running_.store(false, std::memory_order_release);
            });
        } catch (...) {
            pulse_running_.store(false, std::memory_order_release);
            api.simple_free(stream);
            throw;
        }
    }
#endif

    void stop_stream_nogil() {
        {
            std::lock_guard<std::mutex> lock(stream_mutex_);
            if (pa_stream_ != nullptr) {
                Pa_StopStream(pa_stream_);
                Pa_CloseStream(pa_stream_);
                pa_stream_ = nullptr;
                pa_session_.reset();
            }
#if defined(__linux__)
            if (pulse_thread_.joinable()) {
                pulse_stop_requested_.store(true, std::memory_order_release);
                pulse_thread_.join();
            }
            pulse_running_.store(false, std::memory_order_release);
#endif
        }
        reclaim_all();
    }

    void stop_headless_stream_nogil() {
        {
            std::lock_guard<std::mutex> lock(stream_mutex_);
            if (!headless_thread_.joinable()) {
                return;
            }
            headless_stop_requested_.store(true, std::memory_order_release);
            headless_thread_.join();
        }
        reclaim_all();
    }

    void validate_lane_index(int lane_index) const {
        if (lane_index < 0 || lane_index >= max_lanes_) {
            throw std::out_of_range(
                "lane_index must be in [0, " + std::to_string(max_lanes_ - 1) + "], got "
                + std::to_string(lane_index) + "."
            );
        }
    }

#if defined(__linux__)
    int highest_portaudio_stereo_host_priority() const noexcept {
        int best_priority = -1;
        const PaHostApiIndex api_count = Pa_GetHostApiCount();
        for (PaHostApiIndex api_idx = 0; api_idx < api_count; ++api_idx) {
            const PaHostApiInfo* api_info = Pa_GetHostApiInfo(api_idx);
            if (api_info == nullptr || api_info->defaultOutputDevice == paNoDevice) {
                continue;
            }
            const PaDeviceInfo* dev_info = Pa_GetDeviceInfo(api_info->defaultOutputDevice);
            if (dev_info == nullptr || dev_info->maxOutputChannels < kStereoChannels) {
                continue;
            }
            best_priority = std::max(best_priority, host_api_priority(api_info->type));
        }
        return best_priority;
    }
#endif

    PaDeviceIndex select_output_device(std::optional<int> explicit_device) const {
        const PaDeviceIndex dev_count = Pa_GetDeviceCount();
        if (dev_count <= 0) {
            throw std::runtime_error("No PortAudio audio devices available on this host.");
        }
        if (explicit_device.has_value()) {
            const int idx = *explicit_device;
            if (idx < 0 || idx >= dev_count) {
                throw std::invalid_argument(
                    "Invalid PortAudio device_index " + std::to_string(idx) + "."
                );
            }
            return static_cast<PaDeviceIndex>(idx);
        }

        // Prefer highest-priority low-latency host API's default output device (ASIO/WASAPI/CoreAudio/JACK/ALSA).
        PaDeviceIndex best_device = paNoDevice;
        int best_priority = -1;
        const PaHostApiIndex api_count = Pa_GetHostApiCount();
        for (PaHostApiIndex api_idx = 0; api_idx < api_count; ++api_idx) {
            const PaHostApiInfo* api_info = Pa_GetHostApiInfo(api_idx);
            if (api_info == nullptr || api_info->defaultOutputDevice == paNoDevice) {
                continue;
            }
            const PaDeviceInfo* dev_info = Pa_GetDeviceInfo(api_info->defaultOutputDevice);
            if (dev_info == nullptr || dev_info->maxOutputChannels < kStereoChannels) {
                continue;
            }
            const int prio = host_api_priority(api_info->type);
            if (prio > best_priority) {
                best_priority = prio;
                best_device = api_info->defaultOutputDevice;
            }
        }

        if (best_device != paNoDevice) {
            return best_device;
        }
        const PaDeviceIndex fallback = Pa_GetDefaultOutputDevice();
        if (fallback == paNoDevice) {
            throw std::runtime_error("No PortAudio stereo output device found.");
        }
        return fallback;
    }

    void publish_snapshot_locked() {
        staged_snapshot_.snapshot_id += 1;
        auto* next = new MixControlSnapshot(staged_snapshot_);
        const MixControlSnapshot* old =
            control_snapshot_.exchange(next, std::memory_order_seq_cst);
        const std::uint64_t obs_seq = callback_seq_.load(std::memory_order_seq_cst);
        snapshot_swap_count_.fetch_add(1, std::memory_order_relaxed);
        if (old != nullptr) {
            retired_snapshots_.push_back(
                RetiredEntry<MixControlSnapshot>{const_cast<MixControlSnapshot*>(old), obs_seq}
            );
            reclaim_snapshots_locked();
        }
    }

    static bool is_retired_safe(std::uint64_t retire_seq, std::uint64_t current_seq) noexcept {
        // If retire_seq was even, no callback was executing when the new pointer became visible.
        // If retire_seq was odd, a callback was active and is guaranteed finished once current_seq > retire_seq.
        return ((retire_seq & 1ULL) == 0ULL) || (current_seq > retire_seq);
    }

    void reclaim_snapshots_locked() {
        const std::uint64_t cur_seq = callback_seq_.load(std::memory_order_acquire);
        std::size_t write_pos = 0;
        for (std::size_t i = 0; i < retired_snapshots_.size(); ++i) {
            if (is_retired_safe(retired_snapshots_[i].retire_seq, cur_seq)) {
                delete retired_snapshots_[i].ptr;
                reclaimed_count_.fetch_add(1, std::memory_order_relaxed);
            } else {
                retired_snapshots_[write_pos++] = retired_snapshots_[i];
            }
        }
        retired_snapshots_.resize(write_pos);
    }

    void reclaim_lane_sources_locked(LaneSlot& slot) {
        const std::uint64_t cur_seq = callback_seq_.load(std::memory_order_acquire);
        std::size_t write_pos = 0;
        for (std::size_t i = 0; i < slot.retired_sources.size(); ++i) {
            if (is_retired_safe(slot.retired_sources[i].retire_seq, cur_seq)) {
                delete slot.retired_sources[i].ptr;
                reclaimed_count_.fetch_add(1, std::memory_order_relaxed);
            } else {
                slot.retired_sources[write_pos++] = slot.retired_sources[i];
            }
        }
        slot.retired_sources.resize(write_pos);

        // Recompute which ring indices are still referenced by any pending retired view.
        slot.ring_in_retired.fill(false);
        for (const auto& entry : slot.retired_sources) {
            slot.ring_in_retired[static_cast<std::size_t>(entry.ptr->ring_idx)] = true;
        }
    }

    void reclaim_all() {
        {
            std::lock_guard<std::mutex> lock(control_mutex_);
            reclaim_snapshots_locked();
        }
        for (int i = 0; i < max_lanes_; ++i) {
            LaneSlot& slot = lanes_[i];
            std::lock_guard<std::mutex> lock(slot.producer_mutex);
            reclaim_lane_sources_locked(slot);
        }
    }

    // -----------------------------------------------------------------------
    // REAL-TIME AUDIO CALLBACK (WAIT-FREE, LOCK-FREE, ZERO ALLOC, ZERO GIL, ZERO I/O)
    // -----------------------------------------------------------------------

    static int pa_stream_callback(
        const void* /*inputBuffer*/,
        void* outputBuffer,
        unsigned long framesPerBuffer,
        const PaStreamCallbackTimeInfo* /*timeInfo*/,
        PaStreamCallbackFlags statusFlags,
        void* userData
    ) noexcept {
        auto* self = static_cast<RealtimeMixerEngine*>(userData);
        auto* out = static_cast<float*>(outputBuffer);
        if (self == nullptr || out == nullptr || framesPerBuffer == 0) {
            return paContinue;
        }

        // Hardware FTZ/DAZ denormal flushing active for the entire callback duration.
        ScopedDenormalFlush ftz_daz_guard;
        self->last_ftz_daz_active_.store(ftz_daz_guard.is_active(), std::memory_order_relaxed);

        if ((statusFlags & (paOutputUnderflow | paOutputOverflow)) != 0UL) {
            self->xrun_count_.fetch_add(1, std::memory_order_relaxed);
        }

        // Enter RCU quiescent-state read section (makes callback_seq_ odd).
        self->callback_seq_.fetch_add(1, std::memory_order_seq_cst);

        // Process in chunks <= kMaxCallbackFrames so scratch buffers never overflow or allocate.
        unsigned long offset = 0;
        while (offset < framesPerBuffer) {
            const std::uint32_t n = static_cast<std::uint32_t>(
                std::min<unsigned long>(kMaxCallbackFrames, framesPerBuffer - offset)
            );
            self->render_slice_rt(out + offset * kStereoChannels, n);
            offset += n;
        }

        self->callback_count_.fetch_add(1, std::memory_order_relaxed);

        // Exit RCU quiescent-state read section (makes callback_seq_ even).
        self->callback_seq_.fetch_add(1, std::memory_order_seq_cst);
        return paContinue;
    }

    void pull_lane_samples_rt(
        LaneSlot& slot,
        const RingSourceView* src,
        std::uint32_t frames,
        bool consume_audio,
        bool is_new_lane,
        bool deactivating = false
    ) noexcept {
        const bool suppress_underrun = deactivating;
        bool stale_for_current_seek = false;

        // While deactivating (7.5 ms fade-out tail), NEVER adopt a newly published
        // active_source on this slot (e.g. from a recycled slot's prefill swap before
        // lane_generation increments): drain only the already-adopted ring(s).
        if (!deactivating && src != nullptr && src->source_generation > 0) {
            if (src->seek_generation > audio_seek_generation_) {
                // Source belongs to a newer seek snapshot not yet adopted by render_slice_rt;
                // defer adopting it until the next callback picks up that seek snapshot.
                if (is_new_lane) {
                    slot.consumer_fadeout_ring = -1;
                    slot.swap_crossfade_remaining = 0;
                    slot.pending_lead_in_frames = 0;
                    slot.pending_skip_frames = 0;
                    slot.consumer_busy_mask.store(
                        (1u << slot.consumer_primary_ring), std::memory_order_release
                    );
                    stale_for_current_seek = true;
                }
            } else if (src->seek_generation < audio_seek_generation_) {
                // Source is stale from an earlier seek epoch; output silence until the feeder
                // publishes a ring aligned to audio_seek_generation_.
                stale_for_current_seek = true;
            } else if (is_new_lane || src->source_generation != slot.consumer_source_gen) {
                const bool same_seek_epoch = (slot.consumer_seek_gen == audio_seek_generation_);
                const bool can_crossfade =
                    (!is_new_lane && same_seek_epoch && slot.dsp_initialized
                     && slot.consumer_primary_ring >= 0
                     && slot.consumer_primary_ring != src->ring_idx
                     && master_gain_smoother_.current > 1e-6);
                if (can_crossfade) {
                    slot.consumer_fadeout_ring = slot.consumer_primary_ring;
                    slot.swap_crossfade_remaining = slot.swap_crossfade_total;
                } else {
                    slot.consumer_fadeout_ring = -1;
                    slot.swap_crossfade_remaining = 0;
                }
                slot.consumer_primary_ring = src->ring_idx;
                slot.consumer_source_gen = src->source_generation;
                slot.consumer_seek_gen = audio_seek_generation_;
                slot.consumer_source_gen_atomic.store(
                    src->source_generation, std::memory_order_release
                );
                slot.consumer_is_offline_master.store(
                    src->is_offline_master, std::memory_order_release
                );

                // Publish busy ring mask before reading so producer never resets either active ring.
                std::uint32_t mask = (1u << slot.consumer_primary_ring);
                if (slot.consumer_fadeout_ring >= 0) {
                    mask |= (1u << slot.consumer_fadeout_ring);
                }
                slot.consumer_busy_mask.store(mask, std::memory_order_release);

                // Sample-exact alignment on explicit ring swaps, preserving skip debt across
                // callbacks whenever delta exceeds the frames currently buffered in the ring.
                const std::int64_t delta = audio_playhead_ - src->start_timeline_frame;
                if (delta > 0) {
                    slot.pending_skip_frames = delta;
                    slot.pending_lead_in_frames = 0;
                } else {
                    slot.pending_skip_frames = 0;
                    slot.pending_lead_in_frames = -delta;
                }

                if (slot.swap_crossfade_remaining == 0 && !is_new_lane) {
                    completed_ring_swaps_.fetch_add(1, std::memory_order_relaxed);
                }
            }
        } else if (!deactivating && src != nullptr && is_new_lane) {
            slot.consumer_primary_ring = src->ring_idx;
            slot.consumer_fadeout_ring = -1;
            slot.swap_crossfade_remaining = 0;
            slot.consumer_source_gen = src->source_generation;
            slot.consumer_seek_gen = audio_seek_generation_;
            slot.pending_lead_in_frames = 0;
            slot.pending_skip_frames = 0;
            slot.consumer_busy_mask.store(
                (1u << slot.consumer_primary_ring), std::memory_order_release
            );
        }

        if (!consume_audio || stale_for_current_seek
            || slot.consumer_primary_ring < 0
            || slot.consumer_primary_ring >= kRingsPerLane) {
            std::memset(
                scratch_lane_in_.data(),
                0,
                static_cast<std::size_t>(frames) * kStereoChannels * sizeof(float)
            );
            return;
        }

        SpscRingBuffer& primary = slot.rings[static_cast<std::size_t>(slot.consumer_primary_ring)];

        // Drain any remaining skip debt before reading so ring cursor stays sample-exact with
        // audio_playhead_ even if delta originally exceeded the prefilled frame count.
        bool skip_underrun = false;
        std::uint32_t primary_offset = 0;
        if (slot.pending_skip_frames > 0) {
            const std::size_t skipped = primary.skip_frames(
                static_cast<std::size_t>(slot.pending_skip_frames)
            );
            slot.pending_skip_frames -= static_cast<std::int64_t>(skipped);
            if (slot.pending_skip_frames > 0) {
                // Ring is empty and still behind audio_playhead_; output silence for primary
                // and carry forward the slice duration so the next push aligns sample-exactly.
                if (!suppress_underrun) {
                    slot.pending_skip_frames += static_cast<std::int64_t>(frames);
                    underrun_count_.fetch_add(1, std::memory_order_relaxed);
                }
                std::memset(
                    scratch_lane_in_.data(),
                    0,
                    static_cast<std::size_t>(frames) * kStereoChannels * sizeof(float)
                );
                skip_underrun = true;
            }
        }

        if (!skip_underrun) {
            // Read primary ring (respecting any lead-in frames before start_timeline_frame).
            if (slot.pending_lead_in_frames > 0) {
                const std::uint32_t zeros = static_cast<std::uint32_t>(
                    std::min<std::int64_t>(
                        slot.pending_lead_in_frames, static_cast<std::int64_t>(frames)
                    )
                );
                std::memset(
                    scratch_lane_in_.data(),
                    0,
                    static_cast<std::size_t>(zeros) * kStereoChannels * sizeof(float)
                );
                slot.pending_lead_in_frames -= static_cast<std::int64_t>(zeros);
                primary_offset = zeros;
            }

            const std::uint32_t need = frames - primary_offset;
            if (need > 0) {
                const std::size_t got = primary.read_frames(
                    scratch_lane_in_.data()
                        + static_cast<std::size_t>(primary_offset) * kStereoChannels,
                    need
                );
                if (got < need) {
                    std::memset(
                        scratch_lane_in_.data()
                            + (static_cast<std::size_t>(primary_offset) + got) * kStereoChannels,
                        0,
                        (static_cast<std::size_t>(need) - got) * kStereoChannels * sizeof(float)
                    );
                    if (!suppress_underrun) {
                        slot.pending_skip_frames += static_cast<std::int64_t>(need - got);
                        underrun_count_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }

        // If an atomic ring-buffer swap crossfade (5-10 ms) is active, blend old ring -> new ring.
        // Delay swap_crossfade_remaining countdown until pending_lead_in_frames == 0 so swaps
        // whose start_timeline_frame is in the future keep playing old_ring smoothly during
        // lead-in and crossfade cleanly at the exact start_timeline_frame boundary.
        if (slot.swap_crossfade_remaining > 0 && slot.consumer_fadeout_ring >= 0) {
            const std::uint32_t lead_in_frames = skip_underrun ? 0u : primary_offset;
            const std::uint32_t active_after_lead = frames - lead_in_frames;
            const std::uint32_t xf_count = std::min<std::uint32_t>(
                active_after_lead, static_cast<std::uint32_t>(slot.swap_crossfade_remaining)
            );
            const std::uint32_t old_read_count = lead_in_frames + xf_count;
            if (old_read_count > 0) {
                SpscRingBuffer& old_ring =
                    slot.rings[static_cast<std::size_t>(slot.consumer_fadeout_ring)];
                const std::size_t old_got =
                    old_ring.read_frames(scratch_lane_old_.data(), old_read_count);
                if (old_got < old_read_count) {
                    std::memset(
                        scratch_lane_old_.data() + old_got * kStereoChannels,
                        0,
                        (static_cast<std::size_t>(old_read_count) - old_got)
                            * kStereoChannels * sizeof(float)
                    );
                }

                if (lead_in_frames > 0) {
                    std::memcpy(
                        scratch_lane_in_.data(),
                        scratch_lane_old_.data(),
                        static_cast<std::size_t>(lead_in_frames)
                            * kStereoChannels * sizeof(float)
                    );
                }

                const double inv_total =
                    1.0 / static_cast<double>(std::max(1, slot.swap_crossfade_total));
                for (std::uint32_t j = 0; j < xf_count; ++j) {
                    const std::uint32_t i = lead_in_frames + j;
                    const int done_before = slot.swap_crossfade_total - slot.swap_crossfade_remaining;
                    const double alpha = static_cast<double>(done_before + 1) * inv_total;
                    const double old_w = 1.0 - alpha;
                    const std::size_t idx = static_cast<std::size_t>(i) * kStereoChannels;
                    scratch_lane_in_[idx] = static_cast<float>(
                        alpha * static_cast<double>(scratch_lane_in_[idx])
                        + old_w * static_cast<double>(scratch_lane_old_[idx])
                    );
                    scratch_lane_in_[idx + 1] = static_cast<float>(
                        alpha * static_cast<double>(scratch_lane_in_[idx + 1])
                        + old_w * static_cast<double>(scratch_lane_old_[idx + 1])
                    );
                    --slot.swap_crossfade_remaining;
                }
            }

            if (slot.swap_crossfade_remaining == 0) {
                slot.consumer_fadeout_ring = -1;
                slot.consumer_busy_mask.store(
                    (1u << slot.consumer_primary_ring), std::memory_order_release
                );
                completed_ring_swaps_.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    void process_lane_dsp_rt(
        LaneSlot& slot,
        const LaneControlParams& lp,
        bool any_solo,
        bool playing,
        std::uint32_t frames,
        bool accumulate_vocal_sidechain,
        bool apply_vocal_pocket_carve,
        bool deactivating = false
    ) noexcept {
        const RingSourceView* src = slot.active_source.load(std::memory_order_seq_cst);
        bool is_new_lane = false;

        if (deactivating) {
            if (lp.lane_generation != slot.consumer_lane_gen) {
                // Slot was explicitly cleared/reassigned (reset_dsp=True with active=False):
                // drop immediately so a recycled deferred slot never leaks stale audio.
                slot.hpf.reset_state();
                slot.isolator.reset_state();
                slot.pocket_carve.reset_state();
                slot.lane_gain_smoother.snap(0.0);
                slot.consumer_active = false;
                slot.dsp_initialized = false;
                slot.consumer_lane_gen = lp.lane_generation;
                slot.consumer_fadeout_ring = -1;
                slot.swap_crossfade_remaining = 0;
                slot.pending_lead_in_frames = 0;
                slot.pending_skip_frames = 0;
                slot.consumer_busy_mask.store(
                    (1u << slot.consumer_primary_ring), std::memory_order_release
                );
                return;
            }
            slot.lane_gain_smoother.set_target(0.0);
            if (slot.lane_gain_smoother.current <= 1e-7
                && slot.lane_gain_smoother.remaining == 0) {
                slot.consumer_active = false;
                slot.dsp_initialized = false;
                slot.consumer_fadeout_ring = -1;
                slot.swap_crossfade_remaining = 0;
                slot.pending_lead_in_frames = 0;
                slot.pending_skip_frames = 0;
                slot.consumer_busy_mask.store(
                    (1u << slot.consumer_primary_ring), std::memory_order_release
                );
                return;
            }
        } else {
            // Initialize or reset lane DSP state when lane_generation advances.
            is_new_lane = (!slot.dsp_initialized || lp.lane_generation != slot.consumer_lane_gen);
            if (is_new_lane && src != nullptr && src->source_generation > 0
                && src->seek_generation != audio_seek_generation_) {
                // A seek raced with new-lane activation so active_source does not yet match
                // audio_seek_generation_. Reset stale filter/crossfade state and output silence
                // without committing consumer_lane_gen or burning the 5-10 ms fade-in ramp;
                // the lane will cleanly initialize and fade in once its seek-aligned ring lands.
                slot.hpf.reset_state();
                slot.isolator.reset_state();
                slot.pocket_carve.reset_state();
                slot.lane_gain_smoother.snap(0.0);
                slot.consumer_fadeout_ring = -1;
                slot.swap_crossfade_remaining = 0;
                slot.pending_lead_in_frames = 0;
                slot.pending_skip_frames = 0;
                slot.consumer_active = false;
                slot.consumer_busy_mask.store(
                    (1u << slot.consumer_primary_ring), std::memory_order_release
                );
                return;
            }

            const double target_lane_gain =
                (!lp.muted && (!any_solo || lp.solo)) ? lp.gain_linear : 0.0;
            const double target_hpf_mix = lp.hpf_enabled ? 1.0 : 0.0;

            if (is_new_lane) {
                slot.hpf.reset_state();
                slot.isolator.reset_state();
                slot.pocket_carve.reset_state();
                slot.hpf.update_if_changed(static_cast<double>(sample_rate_hz_), lp.hpf_hz);
                slot.isolator.update_if_changed(
                    static_cast<double>(sample_rate_hz_), lp.low_crossover_hz, lp.high_crossover_hz
                );
                slot.hpf_mix_smoother.snap(target_hpf_mix);
                slot.low_gain_smoother.snap(lp.low_gain_linear);
                slot.mid_gain_smoother.snap(lp.mid_gain_linear);
                slot.high_gain_smoother.snap(lp.high_gain_linear);
                slot.pocket_carve_db_smoother.snap(lp.vocal_pocket_carve_db);
                if (!audio_has_rendered_ || !playing) {
                    slot.lane_gain_smoother.snap(target_lane_gain);
                } else {
                    // Click-free fade-in when adding a lane mid-playback.
                    slot.lane_gain_smoother.snap(0.0);
                    slot.lane_gain_smoother.set_target(target_lane_gain);
                }
                slot.consumer_lane_gen = lp.lane_generation;
                slot.dsp_initialized = true;
            } else {
                if (lp.is_vocal_sidechain != slot.consumer_is_vocal_sidechain) {
                    slot.pocket_carve.reset_state();
                }
                slot.hpf.update_if_changed(static_cast<double>(sample_rate_hz_), lp.hpf_hz);
                slot.isolator.update_if_changed(
                    static_cast<double>(sample_rate_hz_), lp.low_crossover_hz, lp.high_crossover_hz
                );
                slot.hpf_mix_smoother.set_target(target_hpf_mix);
                slot.low_gain_smoother.set_target(lp.low_gain_linear);
                slot.mid_gain_smoother.set_target(lp.mid_gain_linear);
                slot.high_gain_smoother.set_target(lp.high_gain_linear);
                slot.pocket_carve_db_smoother.set_target(lp.vocal_pocket_carve_db);
                slot.lane_gain_smoother.set_target(target_lane_gain);
            }
            slot.consumer_active = true;
            slot.consumer_is_vocal_sidechain = lp.is_vocal_sidechain;
        }

        pull_lane_samples_rt(slot, src, frames, playing, is_new_lane, deactivating);

        for (std::uint32_t i = 0; i < frames; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i) * kStereoChannels;
            double x_l = static_cast<double>(scratch_lane_in_[idx]);
            double x_r = static_cast<double>(scratch_lane_in_[idx + 1]);

            // Stage 1: Automatic 100 Hz Vocal High-Pass Filter (4th-order Butterworth)
            // Always clock filter state so toggling HPF mid-stream has zero transient click.
            double hpf_l = 0.0;
            double hpf_r = 0.0;
            slot.hpf.process_stereo(x_l, x_r, hpf_l, hpf_r);
            const double hpf_mix = slot.hpf_mix_smoother.next();
            if (hpf_mix > 0.0) {
                x_l = x_l + hpf_mix * (hpf_l - x_l);
                x_r = x_r + hpf_mix * (hpf_r - x_r);
            }

            // Stage 2: 3-Band Full-Kill DJ Isolator (LR4 @ 246 Hz / 2.5 kHz) with smoothed gains
            const double g_low = slot.low_gain_smoother.next();
            const double g_mid = slot.mid_gain_smoother.next();
            const double g_high = slot.high_gain_smoother.next();
            double iso_l = 0.0;
            double iso_r = 0.0;
            slot.isolator.process_stereo(x_l, x_r, g_low, g_mid, g_high, iso_l, iso_r);

            // Stage 3: Dynamic Vocal Pocket Carve EQ (250-400 Hz & 1-3 kHz keyed to vocal presence)
            // Smooth depth over 5-10 ms and keep biquads clocked so toggling pocket carve
            // mid-stream has zero step click and zero stale filter state.
            const bool carving_ramping = (slot.pocket_carve_db_smoother.remaining > 0);
            const double carve_depth_db = slot.pocket_carve_db_smoother.next();
            double y_l = iso_l;
            double y_r = iso_r;
            if (apply_vocal_pocket_carve) {
                if (carving_ramping || (i % kPocketUpdateStride) == 0) {
                    const double effective_db =
                        carve_depth_db * static_cast<double>(scratch_vocal_presence_[i]);
                    slot.pocket_carve.update_gain_db(effective_db);
                }
                slot.pocket_carve.process_stereo(iso_l, iso_r, y_l, y_r);
            }

            // Stage 4: Per-sample smoothed lane gain (5-10 ms ramp)
            const double g_lane = slot.lane_gain_smoother.next();
            y_l *= g_lane;
            y_r *= g_lane;

            scratch_mix_l_[i] += y_l;
            scratch_mix_r_[i] += y_r;

            if (accumulate_vocal_sidechain) {
                scratch_vocal_l_[i] += y_l;
                scratch_vocal_r_[i] += y_r;
            }
        }

        if (deactivating
            && slot.lane_gain_smoother.remaining == 0
            && slot.lane_gain_smoother.current <= 1e-7) {
            slot.consumer_active = false;
            slot.dsp_initialized = false;
            slot.consumer_fadeout_ring = -1;
            slot.swap_crossfade_remaining = 0;
            slot.pending_lead_in_frames = 0;
            slot.pending_skip_frames = 0;
            slot.consumer_busy_mask.store(
                (1u << slot.consumer_primary_ring), std::memory_order_release
            );
        }
    }

    void render_slice_rt(float* out_interleaved, std::uint32_t frames) noexcept {
        const MixControlSnapshot* snap = control_snapshot_.load(std::memory_order_seq_cst);
        if (snap == nullptr) {
            std::memset(
                out_interleaved,
                0,
                static_cast<std::size_t>(frames) * kStereoChannels * sizeof(float)
            );
            return;
        }

        // Apply any pending seek before reading rings (even when paused, so all IIR states
        // and crossfades reset cleanly without ever touching RT state from control threads).
        if (snap->seek_generation != audio_seek_generation_) {
            audio_playhead_ = snap->seek_target_frame;
            audio_seek_generation_ = snap->seek_generation;
            vocal_env_state_ = 0.0;
            vocal_presence_meter_.store(0.0f, std::memory_order_relaxed);
            for (int i = 0; i < max_lanes_; ++i) {
                LaneSlot& slot = lanes_[i];
                slot.hpf.reset_state();
                slot.isolator.reset_state();
                slot.pocket_carve.reset_state();
                slot.consumer_fadeout_ring = -1;
                slot.swap_crossfade_remaining = 0;
                slot.pending_lead_in_frames = 0;
                slot.pending_skip_frames = 0;
                if (!snap->lanes[static_cast<std::size_t>(i)].active) {
                    slot.consumer_active = false;
                    slot.dsp_initialized = false;
                    slot.lane_gain_smoother.snap(0.0);
                }
                slot.consumer_busy_mask.store(
                    (1u << slot.consumer_primary_ring), std::memory_order_release
                );
            }
            if (!snap->playing) {
                master_gain_smoother_.snap(0.0);
                mono_blend_smoother_.snap(snap->mono_club_check ? 1.0 : 0.0);
            }
            playhead_frame_.store(audio_playhead_, std::memory_order_release);
            applied_seek_gen_.store(audio_seek_generation_, std::memory_order_release);
        }

        const bool playing = snap->playing;
        const double target_master_gain = playing ? snap->master_gain_linear : 0.0;
        const double target_mono_blend = snap->mono_club_check ? 1.0 : 0.0;

        if (!audio_has_rendered_) {
            master_gain_smoother_.snap(target_master_gain);
            mono_blend_smoother_.snap(target_mono_blend);
        } else {
            master_gain_smoother_.set_target(target_master_gain);
            mono_blend_smoother_.set_target(target_mono_blend);
        }

        // Continue pulling samples during the 5-10 ms pause fade-out tail so pause is click-free.
        const bool consume_audio =
            playing || master_gain_smoother_.current > 0.0 || master_gain_smoother_.remaining > 0;

        if (!consume_audio) {
            // Fully paused: output silence, drop any deactivated lane tails immediately,
            // and freeze active lane IIR states & playhead so resume is clean.
            for (int i = 0; i < max_lanes_; ++i) {
                LaneSlot& slot = lanes_[i];
                if (!snap->lanes[static_cast<std::size_t>(i)].active && slot.consumer_active) {
                    slot.consumer_active = false;
                    slot.dsp_initialized = false;
                    slot.lane_gain_smoother.snap(0.0);
                    slot.consumer_fadeout_ring = -1;
                    slot.swap_crossfade_remaining = 0;
                    slot.pending_lead_in_frames = 0;
                    slot.pending_skip_frames = 0;
                    slot.consumer_busy_mask.store(
                        (1u << slot.consumer_primary_ring), std::memory_order_release
                    );
                }
            }
            std::memset(
                out_interleaved,
                0,
                static_cast<std::size_t>(frames) * kStereoChannels * sizeof(float)
            );
            audio_has_rendered_ = true;
            return;
        }

        // Zero master mix and vocal sidechain scratch buffers.
        std::memset(scratch_mix_l_.data(), 0, static_cast<std::size_t>(frames) * sizeof(double));
        std::memset(scratch_mix_r_.data(), 0, static_cast<std::size_t>(frames) * sizeof(double));
        std::memset(scratch_vocal_l_.data(), 0, static_cast<std::size_t>(frames) * sizeof(double));
        std::memset(scratch_vocal_r_.data(), 0, static_cast<std::size_t>(frames) * sizeof(double));

        bool any_solo = false;
        for (int i = 0; i < max_lanes_; ++i) {
            const LaneControlParams& lp = snap->lanes[static_cast<std::size_t>(i)];
            if (lp.active && lp.solo) {
                any_solo = true;
                break;
            }
        }

        // Pass 1: Process all vocal sidechain lanes first (including smooth deactivation tails)
        // so their post-fader energy drives the real-time vocal presence envelope.
        for (int i = 0; i < max_lanes_; ++i) {
            const LaneControlParams& lp = snap->lanes[static_cast<std::size_t>(i)];
            LaneSlot& slot = lanes_[i];
            const bool active_vocal = lp.active && lp.is_vocal_sidechain;
            const bool deactivating_vocal =
                !lp.active && slot.consumer_active && slot.consumer_is_vocal_sidechain;
            if (!active_vocal && !deactivating_vocal) {
                continue;
            }
            process_lane_dsp_rt(
                slot,
                lp,
                any_solo,
                consume_audio,
                frames,
                /*accumulate_vocal_sidechain=*/true,
                /*apply_vocal_pocket_carve=*/false,
                /*deactivating=*/deactivating_vocal
            );
        }

        // Compute per-sample vocal presence [0.0, 1.0] from summed vocal sidechain bus.
        const double thr = snap->vocal_threshold_linear;
        const double full = snap->vocal_full_linear;
        const double inv_span = 1.0 / std::max(1e-9, full - thr);
        float last_presence = 0.0f;

        for (std::uint32_t i = 0; i < frames; ++i) {
            const double vl = scratch_vocal_l_[i];
            const double vr = scratch_vocal_r_[i];
            const double inst_level = std::sqrt(0.5 * (vl * vl + vr * vr));
            const double coeff =
                (inst_level > vocal_env_state_) ? vocal_attack_coeff_ : vocal_release_coeff_;
            vocal_env_state_ += coeff * (inst_level - vocal_env_state_);

            double presence = (vocal_env_state_ - thr) * inv_span;
            presence = std::clamp(presence, 0.0, 1.0);
            scratch_vocal_presence_[i] = static_cast<float>(presence);
            last_presence = static_cast<float>(presence);
        }
        vocal_presence_meter_.store(last_presence, std::memory_order_relaxed);

        // Pass 2: Process all non-vocal lanes (including smooth deactivation tails, applying
        // Vocal Pocket Carve keyed to vocal presence).
        for (int i = 0; i < max_lanes_; ++i) {
            const LaneControlParams& lp = snap->lanes[static_cast<std::size_t>(i)];
            LaneSlot& slot = lanes_[i];
            const bool active_non_vocal = lp.active && !lp.is_vocal_sidechain;
            const bool deactivating_non_vocal =
                !lp.active && slot.consumer_active && !slot.consumer_is_vocal_sidechain;
            if (!active_non_vocal && !deactivating_non_vocal) {
                continue;
            }
            process_lane_dsp_rt(
                slot,
                lp,
                any_solo,
                consume_audio,
                frames,
                /*accumulate_vocal_sidechain=*/false,
                /*apply_vocal_pocket_carve=*/true,
                /*deactivating=*/deactivating_non_vocal
            );
        }

        // Master bus stage: Mono Club Check (smoothly blended) + smoothed master gain.
        for (std::uint32_t i = 0; i < frames; ++i) {
            double l = scratch_mix_l_[i];
            double r = scratch_mix_r_[i];

            const double mono_blend = mono_blend_smoother_.next();
            if (mono_blend > 0.0) {
                const double mono = 0.5 * (l + r);
                l = l + mono_blend * (mono - l);
                r = r + mono_blend * (mono - r);
            }

            const double g_master = master_gain_smoother_.next();
            const std::size_t idx = static_cast<std::size_t>(i) * kStereoChannels;
            out_interleaved[idx] = static_cast<float>(l * g_master);
            out_interleaved[idx + 1] = static_cast<float>(r * g_master);
        }

        audio_has_rendered_ = true;
        if (consume_audio) {
            audio_playhead_ += static_cast<std::int64_t>(frames);
            playhead_frame_.store(audio_playhead_, std::memory_order_release);
        }
    }

    // Configuration (immutable after construction)
    int sample_rate_hz_{48000};
    std::uint64_t ring_buffer_frames_{4096};
    double smoothing_ms_{7.5};
    int smooth_samples_{360};
    int max_lanes_{32};
    double vocal_attack_coeff_{0.0};
    double vocal_release_coeff_{0.0};

    // Pre-allocated lane pool
    std::unique_ptr<LaneSlot[]> lanes_;

    // Atomic control snapshot & RCU epoch sequence
    alignas(kCacheLineSize) std::atomic<const MixControlSnapshot*> control_snapshot_{nullptr};
    alignas(kCacheLineSize) std::atomic<std::uint64_t> callback_seq_{0};

    // Atomic telemetry (written by RT thread, read by UI/Python)
    alignas(kCacheLineSize) std::atomic<std::int64_t> playhead_frame_{0};
    std::atomic<std::uint64_t> latest_seek_gen_{0};
    std::atomic<std::uint64_t> applied_seek_gen_{0};
    std::atomic<std::uint64_t> callback_count_{0};
    std::atomic<std::uint64_t> underrun_count_{0};
    std::atomic<std::uint64_t> xrun_count_{0};
    std::atomic<bool> last_ftz_daz_active_{false};
    std::atomic<float> vocal_presence_meter_{0.0f};
    std::atomic<std::uint64_t> ring_swap_count_{0};
    std::atomic<std::uint64_t> completed_ring_swaps_{0};
    std::atomic<std::uint64_t> snapshot_swap_count_{0};
    std::atomic<std::uint64_t> reclaimed_count_{0};

    // Audio-thread-exclusive state & pre-allocated scratch buffers (ZERO heap allocation in RT!)
    std::int64_t audio_playhead_{0};
    std::uint64_t audio_seek_generation_{0};
    bool audio_has_rendered_{false};
    double vocal_env_state_{0.0};
    LinearSmoother master_gain_smoother_;
    LinearSmoother mono_blend_smoother_;

    std::array<float, kMaxCallbackFrames * kStereoChannels> scratch_lane_in_{};
    std::array<float, kMaxCallbackFrames * kStereoChannels> scratch_lane_old_{};
    std::array<double, kMaxCallbackFrames> scratch_mix_l_{};
    std::array<double, kMaxCallbackFrames> scratch_mix_r_{};
    std::array<double, kMaxCallbackFrames> scratch_vocal_l_{};
    std::array<double, kMaxCallbackFrames> scratch_vocal_r_{};
    std::array<float, kMaxCallbackFrames> scratch_vocal_presence_{};

    // Control-plane state (NEVER touched by RT audio callback!)
    mutable std::mutex control_mutex_;
    MixControlSnapshot staged_snapshot_;
    std::vector<RetiredEntry<MixControlSnapshot>> retired_snapshots_;

    mutable std::mutex stream_mutex_;
    std::unique_ptr<PortAudioSession> pa_session_;
    PaStream* pa_stream_{nullptr};
    std::atomic<bool> pulse_running_{false};
#if defined(__linux__)
    std::atomic<bool> pulse_stop_requested_{false};
    std::thread pulse_thread_;
#endif

    // Native C++ headless driver thread & pre-allocated capture ring
    mutable std::mutex capture_read_mutex_;
    SpscRingBuffer capture_ring_;
    std::atomic<bool> headless_running_{false};
    std::atomic<bool> headless_stop_requested_{false};
    std::thread headless_thread_;
};

constexpr long cxx_standard_version() noexcept {
#if defined(_MSVC_LANG)
    return static_cast<long>(_MSVC_LANG);
#else
    return static_cast<long>(__cplusplus);
#endif
}

}  // namespace

NB_MODULE(_rt_audio, m) {
    m.doc() =
        "Compiled C++17 nanobind + PortAudio lock-free real-time audio mixer for Mashup Studio.";

    m.attr("CXX_STANDARD") = cxx_standard_version();
    m.attr("CACHE_LINE_SIZE") = kCacheLineSize;
    m.attr("MAX_LANES") = kMaxLanes;
    m.attr("MAX_CALLBACK_FRAMES") = kMaxCallbackFrames;
    m.attr("PORTAUDIO_VERSION") = Pa_GetVersion();
    m.attr("PORTAUDIO_VERSION_TEXT") = std::string(Pa_GetVersionText());
    m.attr("PULSEAUDIO_DEVICE_INDEX") = kPulseAudioDeviceIndex;

#if defined(__OPTIMIZE__) || defined(MASHUP_RT_AUDIO_MSVC_OPTIMIZED)
    m.attr("BUILD_OPTIMIZED") = true;
#else
    m.attr("BUILD_OPTIMIZED") = false;
#endif

#if defined(MASHUP_RT_AUDIO_OPT_FLAG)
    m.attr("OPTIMIZATION_FLAG") = std::string(MASHUP_RT_AUDIO_OPT_FLAG);
#else
    m.attr("OPTIMIZATION_FLAG") = std::string("unknown");
#endif

    m.def(
        "probe_denormal_flush",
        &probe_denormal_flush,
        nb::arg("subnormal_value") = 1e-40f,
        "Verify hardware FTZ/DAZ denormal flushing (float32) inside ScopedDenormalFlush."
    );
    m.def(
        "probe_denormal_flush_double",
        &probe_denormal_flush_double,
        nb::arg("subnormal_value") = 1e-315,
        "Verify hardware FTZ/DAZ denormal flushing (float64) inside ScopedDenormalFlush."
    );
    m.def("list_host_apis", &list_host_apis_py, "Enumerate available PortAudio host APIs.");
    m.def("list_audio_devices", &list_audio_devices_py, "Enumerate available PortAudio devices.");

    nb::class_<PySpscRingBuffer>(m, "SpscRingBuffer")
        .def(nb::init<std::uint64_t>(), nb::arg("capacity_frames") = 4096)
        .def("push", &PySpscRingBuffer::push, nb::arg("audio"))
        .def("pop", &PySpscRingBuffer::pop, nb::arg("max_frames"))
        .def_prop_ro("capacity", &PySpscRingBuffer::capacity)
        .def_prop_ro("available_read", &PySpscRingBuffer::available_read)
        .def_prop_ro("available_write", &PySpscRingBuffer::available_write)
        .def("layout_info", &PySpscRingBuffer::layout_info);

    nb::class_<RealtimeMixerEngine>(m, "RealtimeMixerEngine")
        .def(
            nb::init<int, std::uint64_t, double, int>(),
            nb::arg("sample_rate_hz") = 48000,
            nb::arg("ring_buffer_frames") = 4096,
            nb::arg("smoothing_ms") = 7.5,
            nb::arg("max_lanes") = 32
        )
        .def(
            "configure_lane",
            &RealtimeMixerEngine::configure_lane,
            nb::arg("lane_index"),
            nb::arg("active"),
            nb::arg("gain_db") = 0.0,
            nb::arg("muted") = false,
            nb::arg("solo") = false,
            nb::arg("is_vocal_sidechain") = false,
            nb::arg("low_gain_db") = 0.0,
            nb::arg("mid_gain_db") = 0.0,
            nb::arg("high_gain_db") = 0.0,
            nb::arg("low_kill") = false,
            nb::arg("mid_kill") = false,
            nb::arg("high_kill") = false,
            nb::arg("low_crossover_hz") = 246.0,
            nb::arg("high_crossover_hz") = 2500.0,
            nb::arg("hpf_enabled") = false,
            nb::arg("hpf_hz") = 100.0,
            nb::arg("vocal_pocket_carve_db") = 0.0,
            nb::arg("reset_dsp") = false
        )
        .def("set_playing", &RealtimeMixerEngine::set_playing, nb::arg("playing"))
        .def("set_mono_club_check", &RealtimeMixerEngine::set_mono_club_check, nb::arg("enabled"))
        .def("set_master_gain_db", &RealtimeMixerEngine::set_master_gain_db, nb::arg("gain_db"))
        .def(
            "set_vocal_pocket_thresholds_db",
            &RealtimeMixerEngine::set_vocal_pocket_thresholds_db,
            nb::arg("threshold_db"),
            nb::arg("full_db")
        )
        .def("seek", &RealtimeMixerEngine::seek, nb::arg("timeline_frame"))
        .def_prop_ro("seek_generation", &RealtimeMixerEngine::seek_generation)
        .def(
            "push_lane_frames",
            &RealtimeMixerEngine::push_lane_frames,
            nb::arg("lane_index"),
            nb::arg("audio")
        )
        .def(
            "swap_lane_ring_source",
            &RealtimeMixerEngine::swap_lane_ring_source,
            nb::arg("lane_index"),
            nb::arg("prefill_audio"),
            nb::arg("start_timeline_frame"),
            nb::arg("is_offline_master") = true,
            nb::arg("expected_seek_generation") = nb::none()
        )
        .def(
            "lane_available_read",
            &RealtimeMixerEngine::lane_available_read,
            nb::arg("lane_index")
        )
        .def(
            "lane_available_write",
            &RealtimeMixerEngine::lane_available_write,
            nb::arg("lane_index")
        )
        .def(
            "lane_source_info",
            &RealtimeMixerEngine::lane_source_info,
            nb::arg("lane_index")
        )
        .def(
            "start_stream",
            &RealtimeMixerEngine::start_stream,
            nb::arg("device_index") = nb::none(),
            nb::arg("frames_per_buffer") = 256,
            nb::arg("suggested_latency") = nb::none()
        )
        .def("stop_stream", &RealtimeMixerEngine::stop_stream)
        .def_prop_ro("is_stream_active", &RealtimeMixerEngine::is_stream_active)
        .def(
            "render_callback_block",
            &RealtimeMixerEngine::render_callback_block,
            nb::arg("frames")
        )
        .def(
            "start_headless_stream",
            &RealtimeMixerEngine::start_headless_stream,
            nb::arg("frames_per_buffer") = 256,
            nb::arg("realtime_pacing") = false,
            nb::arg("capture_output") = true
        )
        .def("stop_headless_stream", &RealtimeMixerEngine::stop_headless_stream)
        .def_prop_ro("is_headless_running", &RealtimeMixerEngine::is_headless_running)
        .def(
            "read_headless_capture",
            &RealtimeMixerEngine::read_headless_capture,
            nb::arg("max_frames")
        )
        .def_prop_ro("sample_rate_hz", &RealtimeMixerEngine::sample_rate_hz)
        .def_prop_ro("ring_buffer_frames", &RealtimeMixerEngine::ring_buffer_frames)
        .def_prop_ro("smoothing_ms", &RealtimeMixerEngine::smoothing_ms)
        .def_prop_ro("smooth_samples", &RealtimeMixerEngine::smooth_samples)
        .def_prop_ro("max_lanes", &RealtimeMixerEngine::max_lanes)
        .def("telemetry", &RealtimeMixerEngine::telemetry)
        .def("ring_layout_info", &RealtimeMixerEngine::ring_layout_info);
}

}  // namespace mashup_rt
