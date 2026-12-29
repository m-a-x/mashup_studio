# Local Patches to Vendored Third-Party Libraries

This directory holds permissive MIT-licensed header-only C++11 DSP libraries vendored for
Licensing Track B offline builds (no network `FetchContent` during compilation):

- `signalsmith-stretch/` — Signalsmith Stretch v1.3.2 (MIT License,
  <https://github.com/Signalsmith-Audio/signalsmith-stretch>)
- `signalsmith-linear/` — Signalsmith Linear (MIT License,
  <https://github.com/Signalsmith-Audio/linear>)

Both libraries also include minimal forwarding headers under their `include/` subdirectories so
CMake can expose `#include "signalsmith-stretch/signalsmith-stretch.h"` and
`#include "signalsmith-linear/stft.h"` cleanly as `SYSTEM` include directories.

All source modifications to upstream headers are marked inline with `// [mashup_studio fix]` and
documented below so future upstream upgrades can audit or drop patches cleanly once fixed
upstream.

---

## `third_party/signalsmith-stretch/signalsmith-stretch.h`

### Patch 1: Split `outputSeek()` pre-roll cancellation across `stashedOutput` and `stft.output`

- **Location:** `SignalsmithStretch::outputSeek()` (lines 200–220; inline comment at lines
  206–216).
- **Upstream behavior:** After generating `outputLatency()` samples of pre-roll via `process()`,
  upstream negates and reverses `preRollOutput` and adds all `preRollOutput.length` samples
  directly to `stft.output` via `stft.addOutput(c, preRollOutput.length, preRollOutput[c])`.
- **Root cause:** When `_splitComputation` is enabled and `outputLatency()` is not an integer
  multiple of `stft.defaultInterval()` (for example `presetCheaper(ch, 48000, true)`, where
  `blockSamples = 4800`, `intervalSamples = 1920`, `outputLatency = 4320`, and
  `4320 % 1920 = 480`), `blockProcess.samplesSinceLast` ends below `stft.defaultInterval()`. The
  next `stashedRemaining = stft.defaultInterval() - blockProcess.samplesSinceLast` (1440) output
  samples are read directly from `stashedOutput` before the next hop copies `stft.output` into
  `stashedOutput`. Adding the entire pre-roll cancellation into `stft.output` skips cancelling
  those initial `stashedRemaining` samples and shifts the cancellation window late, producing a
  sample-0 discontinuity and a ghost pre-roll artifact at sample `stashedRemaining`.
- **Fix:** Compute `stashedRemaining` when `_splitComputation` is active and
  `blockProcess.samplesSinceLast < stft.defaultInterval()`. When `stashedRemaining > 0`, add the
  first `stashedLen = min(stashedRemaining, preRollOutput.length)` cancellation samples into
  `stashedOutput` (via `stashedOutput.swap(stft.output)`), restore `stft.output`, and add any
  remaining `preRollOutput.length - stashedLen` samples into `stft.output`.
- **Regression test:**
  `tests/test_stretch_dsp.py::test_live_preview_split_computation_sample_zero_and_continuity`.

### Patch 2: Advance `silenceCounter` by `std::min<int>(inputSamples, outputSamples)`

- **Location:** `SignalsmithStretch::process()` (lines 290–293).
- **Upstream behavior:** In the low-energy silence detector (`totalEnergy < noiseFloor`),
  upstream increments `silenceCounter` solely by `inputSamples` while waiting to reach
  `2 * stft.blockSamples()` before entering the silence bypass fast-path.
- **Root cause:** During time-compression speedups above 2× (`inputSamples > 2 * outputSamples`),
  `silenceCounter` reaches `2 * stft.blockSamples()` before `stft.output` has drained its pending
  `outputLatency()` samples. Entering the silence bypass early zeroes/copies the output directly
  and resets `blockProcess`, silently dropping sparse impulses still buffered in `stft.output`.
- **Fix:** Increment `silenceCounter += std::min<int>(inputSamples, outputSamples);` so the
  silence bypass only activates once both input and output progress have drained past
  `2 * stft.blockSamples()`.
- **Regression test:**
  `tests/test_stretch_dsp.py::test_high_speed_sparse_impulses_not_dropped_by_silence_bypass`.

### Patch 3: Drain `stashedOutput` and call `reset()` in `flush()` when `_splitComputation` is enabled

- **Location:** `SignalsmithStretch::flush()` (lines 462–498; inline comment at lines 463–468).
- **Upstream behavior:** After processing `outputBlock` zero-padded frames, upstream reads the
  final `tailSamples` directly from `stft.output` and then calls `stft.reset(0.1f)` plus a partial
  clear of `_channelBands`, without updating `stashedInput`, `stashedOutput`, or `blockProcess`.
- **Root cause:** When `_splitComputation` is active and `blockProcess.samplesSinceLast <
  stft.defaultInterval()` (for example after any non-interval-aligned stream length), `stashedOutput`
  still holds the next `stashedRemaining = stft.defaultInterval() - blockProcess.samplesSinceLast`
  output samples while `stft.output` is still mid-synthesis for the next hop. Reading directly from
  `stft.output` skips those `stashedRemaining` samples and reads an incomplete future block (causing
  >100% tail error on steady tones), and failing to reset `stashedOutput` and `blockProcess` leaks
  full-amplitude stale audio into subsequent `process()` calls.
- **Fix:** When `_splitComputation` is active and `blockProcess.samplesSinceLast <
  stft.defaultInterval()`, either drain `stashedRemaining` samples via `process(zeros, 0, ...)`
  (finishing the in-progress hop into `stft.output` before reading the remaining tail) when
  `tailSamples > stashedRemaining`, or swap `stashedOutput` into `stft.output` when
  `tailSamples <= stashedRemaining`. Finish `flush()` by calling `reset()` so `stashedInput`,
  `stashedOutput`, `blockProcess`, `prevInputOffset`, `silenceCounter`, and `didSeek` are all
  cleanly reset.
- **Regression test:**
  `tests/test_stretch_dsp.py::test_stateful_flush_split_computation_unaligned_and_post_flush_silence`.
